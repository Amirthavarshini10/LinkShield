
import logging
from urllib.parse import urlparse

import cv2
import numpy as np

from detection.url_scanner import scan_url
from detection.phishing_detector import detect_phishing


logger = logging.getLogger(__name__)

MAX_IMAGE_BYTES = 5 * 1024 * 1024
MAX_IMAGE_DIMENSION = 6000
MAX_DECODED_LENGTH = 20000


def _invalid_result(message):
    return {
        "valid": False,
        "scan_type": "qr",
        "risk_score": 0,
        "risk_level": "Unknown",
        "domain": "",
        "decoded_content": "",
        "qr_content_type": "Unknown",
        "qr_verification_status": "Not analyzed",
        "qr_is_unverified_text": False,
        "reasons": [message]
    }


def _looks_like_url(value):
    """Accept only explicit HTTP or HTTPS URLs."""

    try:
        parsed = urlparse(value.strip())

        return (
            parsed.scheme.lower() in ("http", "https")
            and bool(parsed.netloc)
            and not any(char.isspace() for char in value)
        )

    except (ValueError, TypeError):
        return False


def _decode_qr(image):
    """
    Attempt QR decoding using the original image and
    several safe image preprocessing techniques.
    """

    detector = cv2.QRCodeDetector()

    height, width = image.shape[:2]

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    attempts = [image, gray]

    # Increase the size of small images.
    if max(height, width) < 1200:
        scale = min(
            3,
            max(2, 1200 // max(height, width))
        )

        enlarged = cv2.resize(
            gray,
            None,
            fx=scale,
            fy=scale,
            interpolation=cv2.INTER_CUBIC
        )

        attempts.append(enlarged)

    # Improve local contrast.
    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    enhanced = clahe.apply(gray)
    attempts.append(enhanced)

    # Adaptive thresholding for uneven lighting.
    adaptive = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        5
    )

    attempts.append(adaptive)

    # Otsu thresholding for low-contrast images.
    _, otsu = cv2.threshold(
        gray,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    attempts.append(otsu)

    # Attempt decoding on each processed image.
    for candidate in attempts:

        try:
            decoded, points, _ = detector.detectAndDecode(
                candidate
            )

            if decoded and decoded.strip():
                return decoded.strip()

        except cv2.error:
            logger.debug(
                "QR decoding attempt failed.",
                exc_info=True
            )

    # Try multi-code detection where supported.
    try:
        if hasattr(detector, "detectAndDecodeMulti"):

            success, decoded_info, points, _ = (
                detector.detectAndDecodeMulti(image)
            )

            if success and decoded_info:
                for decoded in decoded_info:
                    if decoded and decoded.strip():
                        return decoded.strip()

    except cv2.error:
        logger.debug(
            "Multi-QR decoding attempt failed.",
            exc_info=True
        )

    return None


def _merge_url_and_phishing_results(url_result, phishing_result):
    """
    Combine URL Scanner and Phishing Detector findings.

    The higher score is retained instead of adding scores,
    preventing duplicate scoring of the same URL.
    """

    result = dict(url_result)

    url_score = int(url_result.get("risk_score", 0) or 0)
    phishing_score = int(
        phishing_result.get("risk_score", 0) or 0
    )

    # Keep the higher detector score.
    if phishing_score > url_score:
        result["risk_score"] = phishing_score
        result["risk_level"] = phishing_result.get(
            "risk_level",
            url_result.get("risk_level", "Unknown")
        )
    else:
        result["risk_score"] = url_score
        result["risk_level"] = url_result.get(
            "risk_level",
            "Unknown"
        )

    # Preserve findings from both detectors.
    combined_reasons = []

    for reason in (
        url_result.get("reasons", [])
        + phishing_result.get("reasons", [])
    ):
        if reason and reason not in combined_reasons:
            combined_reasons.append(reason)

    result["reasons"] = combined_reasons

    return result


def detect_qr_code(image_bytes):
    """
    Decode a QR code from image bytes.

    URL payloads are analyzed using both the URL Scanner
    and Phishing Detector.

    Decoded URLs are never opened or requested.
    Plain-text payloads are marked as unverified content.
    """

    if not isinstance(image_bytes, bytes) or not image_bytes:
        return _invalid_result(
            "Please upload a valid QR code image."
        )

    if len(image_bytes) > MAX_IMAGE_BYTES:
        return _invalid_result(
            "Image exceeds the maximum allowed size of 5 MB."
        )

    try:
        image_array = np.frombuffer(
            image_bytes,
            dtype=np.uint8
        )

        image = cv2.imdecode(
            image_array,
            cv2.IMREAD_COLOR
        )

        if image is None:
            return _invalid_result(
                "The uploaded file is not a supported image."
            )

        height, width = image.shape[:2]

        if (
            width <= 0
            or height <= 0
            or width > MAX_IMAGE_DIMENSION
            or height > MAX_IMAGE_DIMENSION
        ):
            return _invalid_result(
                "Image dimensions are invalid or exceed 6000 pixels."
            )

        decoded_text = _decode_qr(image)

        if not decoded_text:
            return _invalid_result(
                "No readable QR code was detected in this image. "
                "Try uploading a clearer, high-contrast QR image."
            )

        if len(decoded_text) > MAX_DECODED_LENGTH:
            return _invalid_result(
                "Decoded QR content exceeds the allowed length."
            )

        # --------------------------------------------------
        # URL QR CODE ANALYSIS
        # --------------------------------------------------

        if _looks_like_url(decoded_text):

            # Run the existing URL Scanner.
            url_result = scan_url(decoded_text)

            # Run the existing Phishing Detector.
            try:
                phishing_result = detect_phishing(decoded_text)

                if not isinstance(phishing_result, dict):
                    raise TypeError(
                        "Phishing Detector returned an invalid result."
                    )

            except Exception:
                logger.exception(
                    "Phishing analysis failed for QR URL."
                )

                # Preserve URL Scanner results if the
                # additional phishing check encounters an error.
                phishing_result = {
                    "risk_score": 0,
                    "risk_level": "Unknown",
                    "reasons": []
                }

            # Merge findings without adding duplicate scores.
            result = _merge_url_and_phishing_results(
                url_result,
                phishing_result
            )

            result["scan_type"] = "qr"
            result["decoded_content"] = decoded_text
            result["qr_content_type"] = "URL"
            result["qr_verification_status"] = "URL analyzed"
            result["qr_is_unverified_text"] = False

            result.setdefault("reasons", [])

            result["reasons"].insert(
                0,
                "QR code successfully decoded. Its URL was analyzed "
                "without opening or visiting the website."
            )

            return result

        # --------------------------------------------------
        # PLAIN TEXT QR CODE
        # --------------------------------------------------

        return {
            "valid": True,
            "scan_type": "qr",
            "risk_score": 0,
            "risk_level": "Unverified Content",
            "domain": "",
            "decoded_content": decoded_text,
            "qr_content_type": "Text",
            "qr_verification_status": "Unverified",
            "qr_is_unverified_text": True,

            "recommendation": (
                "This QR code contains plain text, not a web URL. "
                "Its safety has not been verified. Review the content "
                "carefully and never share passwords, OTPs, PINs "
                "or confidential information."
            ),

            "reasons": [
                "QR code successfully decoded.",
                "The QR code contains text rather than an HTTP or HTTPS URL.",
                "Text content has not been verified as safe.",
                "A URL risk score cannot determine whether this text is trustworthy."
            ]
        }

    except Exception:
        logger.exception(
            "QR code analysis failed."
        )

        return _invalid_result(
            "An unexpected error occurred while analyzing the QR image."
        )
