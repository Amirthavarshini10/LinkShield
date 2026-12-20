
import logging

from detection.url_scanner import scan_url
from detection.phishing_detector import detect_phishing
from detection.job_scam_detector import detect_job_scam
from detection.shopping_scam_detector import detect_shopping_scam
from detection.message_scam_detector import detect_message_scam

from intelligence.domain_intelligence import analyze_domain
from ml.predict import predict_message


logger = logging.getLogger(__name__)


def _get_risk_level(score):
    """Convert a risk score into the existing risk categories."""

    if score >= 60:
        return "High"
    elif score >= 30:
        return "Medium"

    return "Low"


def _merge_reasons(*reason_lists):
    """Merge findings without duplicating identical messages."""

    merged = []
    seen = set()

    neutral_messages = {
        "no major suspicious url patterns were detected.",
        "no major phishing indicators detected.",
    }

    for reasons in reason_lists:
        for reason in reasons or []:
            if not isinstance(reason, str):
                continue

            normalized = reason.strip().lower()

            if not normalized or normalized in seen:
                continue

            seen.add(normalized)

            if normalized in neutral_messages:
                continue

            merged.append(reason)

    if not merged:
        merged.append(
            "No major suspicious URL patterns were detected."
        )

    return merged


def analyze_content(scan_type, content):
    """
    Run the appropriate detection module.

    URL scans use both URL scanning and phishing detection.
    Domain Intelligence provides additional technical information.
    Message scans additionally use the experimental ML model.

    Existing non-URL detector scores remain unchanged.
    URL scores use the higher of the URL scanner and phishing
    detector scores to avoid double-counting overlapping findings.
    """

    detectors = {
        "url": scan_url,
        "phishing": detect_phishing,
        "job": detect_job_scam,
        "shopping": detect_shopping_scam,
        "message": detect_message_scam
    }

    if scan_type not in detectors:
        return {
            "valid": False,
            "scan_type": scan_type,
            "risk_score": 0,
            "risk_level": "Unknown",
            "reasons": ["Unsupported scan type."]
        }

    if not isinstance(content, str) or not content.strip():
        return {
            "valid": False,
            "scan_type": scan_type,
            "risk_score": 0,
            "risk_level": "Unknown",
            "reasons": ["Please enter content to analyze."]
        }

    # Run the original rule-based detector.
    result = detectors[scan_type](content)

    result["scan_type"] = scan_type

    if not result.get("valid", True):
        return result

    result.setdefault("reasons", [])

    # URL scans additionally run phishing detection.
    if scan_type == "url":

        result["domain"] = result.get("domain", "")
        result["domain_intelligence"] = None

        try:
            phishing_result = detect_phishing(content)

            if phishing_result.get("valid", True):

                url_score = int(result.get("risk_score", 0))
                phishing_score = int(
                    phishing_result.get("risk_score", 0)
                )

                # Use the higher score to avoid double-counting
                # overlapping URL and phishing indicators.
                combined_score = max(
                    url_score,
                    phishing_score
                )

                result["risk_score"] = combined_score
                result["risk_level"] = _get_risk_level(
                    combined_score
                )

                result["reasons"] = _merge_reasons(
                    result.get("reasons", []),
                    phishing_result.get("reasons", [])
                )

        except Exception:
            logger.exception(
                "Phishing detection failed for URL: %s",
                content
            )

        # Add technical domain intelligence.
        # It does not independently change the risk score.
        try:
            domain_result = analyze_domain(content)

            result["domain_intelligence"] = domain_result

            if domain_result.get("indicators"):
                result["reasons"].append(
                    "Domain Intelligence: "
                    + " ".join(domain_result["indicators"])
                )

        except Exception:
            logger.exception(
                "Domain intelligence failed for URL: %s",
                content
            )

            result["domain_intelligence"] = {
                "domain": result.get("domain", ""),
                "dns": {
                    "resolved": False,
                    "ips": [],
                    "error": "Domain inspection could not be completed."
                },
                "ssl": {
                    "available": False,
                    "valid": False,
                    "issuer": None,
                    "expires_at": None,
                    "days_remaining": None,
                    "error": "Domain inspection could not be completed."
                },
                "rdap": {
                    "available": False,
                    "registered": None,
                    "registration_date": None,
                    "domain_age_days": None,
                    "rdap_server": None,
                    "error": "Domain inspection could not be completed."
                },
                "indicators": [],
                "errors": [
                    "Domain inspection could not be completed."
                ]
            }

    # Add ML prediction only for message scans.
    if scan_type == "message":

        result["ml_status"] = "unavailable"
        result["ml_prediction"] = None
        result["ml_scam_probability"] = None
        result["ml_legitimate_probability"] = None

        try:
            ml_result = predict_message(content)

            result["ml_status"] = "available"
            result["ml_prediction"] = ml_result["prediction"]

            result["ml_scam_probability"] = (
                ml_result["scam_probability"]
            )

            result["ml_legitimate_probability"] = (
                ml_result["legitimate_probability"]
            )

            result["reasons"].append(
                "Experimental ML model prediction: "
                f"{ml_result['prediction']} "
                f"({ml_result['scam_probability']}% scam probability)."
            )

        except Exception:
            logger.exception(
                "ML prediction failed. Using rule-based detection."
            )

            result["reasons"].append(
                "ML prediction was unavailable. "
                "Rule-based detection was used."
            )

    # Preserve existing domain handling.
    if scan_type == "url":
        result["domain"] = result.get("domain", "")

    elif scan_type == "phishing":
        result["domain"] = ""

    else:
        result["domain"] = ""

    return result
