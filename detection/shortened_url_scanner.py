
import ipaddress
import logging
import socket
from urllib.parse import urljoin, urlparse

import requests

from detection.url_scanner import scan_url, SHORTENED_DOMAINS


logger = logging.getLogger(__name__)

MAX_REDIRECTS = 8
REQUEST_TIMEOUT = (5, 8)

REDIRECT_CODES = {301, 302, 303, 307, 308}

USER_AGENT = "LinkShield-Security-Scanner/1.0"


def _error_result(url, message, redirect_chain=None):
    return {
        "valid": False,
        "scan_type": "shortened_url",
        "original_url": url,
        "destination_url": "",
        "redirect_chain": redirect_chain or [],
        "expansion_status": "Failed",
        "domain": "",
        "risk_score": 0,
        "risk_level": "Unknown",
        "reasons": [message],
        "recommendation": (
            "The destination could not be safely verified. "
            "Do not open the link unless you can verify its source."
        )
    }


def _normalize_url(url):
    """Normalize and validate an HTTP or HTTPS URL."""

    if not isinstance(url, str) or not url.strip():
        raise ValueError("Please provide a valid URL.")

    url = url.strip()

    if len(url) > 2048:
        raise ValueError("URL exceeds the maximum allowed length.")

    if not url.lower().startswith(("http://", "https://")):
        url = "https://" + url

    parsed = urlparse(url)

    if parsed.scheme.lower() not in {"http", "https"}:
        raise ValueError("Only HTTP and HTTPS URLs are supported.")

    if not parsed.hostname:
        raise ValueError("URL does not contain a valid hostname.")

    if parsed.username or parsed.password:
        raise ValueError("URLs containing embedded credentials are blocked.")

    try:
        port = parsed.port
    except ValueError:
        raise ValueError("URL contains an invalid port.")

    if port is not None and port not in {80, 443}:
        raise ValueError("Connections to custom ports are not allowed.")

    return url


def _is_shortened_url(url):
    """Check whether a URL belongs to a known shortening service."""

    try:
        hostname = urlparse(url).hostname

        if not hostname:
            return False

        hostname = hostname.lower().rstrip(".")

        return hostname in SHORTENED_DOMAINS

    except (ValueError, TypeError):
        return False


def _validate_public_destination(url):
    """
    Reject local, private, reserved and non-public destinations.

    DNS is checked before every outbound request and redirect.
    """

    parsed = urlparse(url)
    hostname = parsed.hostname

    if not hostname:
        raise ValueError("Redirect destination has no hostname.")

    hostname = hostname.lower().rstrip(".")

    if (
        hostname == "localhost"
        or hostname.endswith(".localhost")
        or hostname.endswith(".local")
        or hostname.endswith(".internal")
    ):
        raise ValueError("Local network destinations are blocked.")

    try:
        ip = ipaddress.ip_address(hostname)

        if not ip.is_global:
            raise ValueError(
                "Private or non-public IP destinations are blocked."
            )

        return

    except ValueError as error:
        # Re-raise our own security error.
        if "blocked" in str(error):
            raise

    port = parsed.port or (
        443 if parsed.scheme.lower() == "https" else 80
    )

    try:
        addresses = socket.getaddrinfo(
            hostname,
            port,
            type=socket.SOCK_STREAM
        )

    except socket.gaierror:
        raise ValueError(
            "Unable to resolve the destination hostname."
        )

    if not addresses:
        raise ValueError(
            "Destination hostname did not resolve to an IP address."
        )

    for address in addresses:
        ip_text = address[4][0]

        try:
            resolved_ip = ipaddress.ip_address(ip_text)
        except ValueError:
            raise ValueError(
                "Destination returned an invalid IP address."
            )

        if not resolved_ip.is_global:
            raise ValueError(
                "Private or non-public redirect destinations are blocked."
            )


def analyze_shortened_url(original_url):
    """
    Expand a shortened URL using manually inspected redirects.

    Redirects are limited, private/local destinations are rejected,
    and the final URL is analyzed using the existing URL scanner.

    The destination website's content is not downloaded or inspected.
    """

    try:
        original_url = _normalize_url(original_url)

    except ValueError as error:
        return _error_result(
            str(original_url or ""),
            str(error)
        )

    if not _is_shortened_url(original_url):
        return _error_result(
            original_url,
            "The supplied URL does not belong to a supported shortening service."
        )

    redirect_chain = [original_url]
    current_url = original_url

    session = requests.Session()

    # Do not inherit proxy settings from environment variables.
    session.trust_env = False

    session.headers.update({
        "User-Agent": USER_AGENT,
        "Accept": "*/*"
    })

    try:

        for redirect_number in range(MAX_REDIRECTS + 1):

            current_url = _normalize_url(current_url)

            _validate_public_destination(current_url)

            response = session.get(
                current_url,
                allow_redirects=False,
                stream=True,
                timeout=REQUEST_TIMEOUT,
                verify=True
            )

            try:

                if response.status_code in REDIRECT_CODES:

                    location = response.headers.get("Location")

                    if not location:
                        return _error_result(
                            original_url,
                            "Redirect response did not contain a destination.",
                            redirect_chain
                        )

                    if redirect_number >= MAX_REDIRECTS:
                        return _error_result(
                            original_url,
                            "Maximum redirect limit exceeded.",
                            redirect_chain
                        )

                    next_url = urljoin(current_url, location)

                    try:
                        next_url = _normalize_url(next_url)
                    except ValueError as error:
                        return _error_result(
                            original_url,
                            f"Unsafe redirect destination: {error}",
                            redirect_chain
                        )

                    redirect_chain.append(next_url)
                    current_url = next_url

                    continue

                # A non-redirect response means expansion has stopped.
                destination_url = current_url

            finally:
                response.close()

            break

        else:
            return _error_result(
                original_url,
                "Unable to determine the final redirect destination.",
                redirect_chain
            )

    except requests.exceptions.SSLError:
        return _error_result(
            original_url,
            "Secure connection verification failed.",
            redirect_chain
        )

    except requests.exceptions.Timeout:
        return _error_result(
            original_url,
            "The destination did not respond within the allowed time.",
            redirect_chain
        )

    except requests.exceptions.RequestException:
        logger.exception("Shortened URL request failed.")

        return _error_result(
            original_url,
            "Unable to contact the shortening service.",
            redirect_chain
        )

    except ValueError as error:
        return _error_result(
            original_url,
            str(error),
            redirect_chain
        )

    finally:
        session.close()

    # Analyze the final destination with the existing URL scanner.
    destination_result = scan_url(destination_url)

    if not destination_result.get("valid", False):
        return _error_result(
            original_url,
            "The final redirect destination could not be analyzed.",
            redirect_chain
        )

    original_result = scan_url(original_url)

    # Preserve the destination's risk score while retaining the
    # original shortener indicator when it contributes more risk.
    risk_score = max(
        int(destination_result.get("risk_score", 0)),
        int(original_result.get("risk_score", 0))
    )

    if risk_score >= 60:
        risk_level = "High"
    elif risk_score >= 30:
        risk_level = "Medium"
    else:
        risk_level = "Low"

    reasons = [
        "The shortened URL was expanded using controlled redirect inspection.",
        f"Redirects inspected: {len(redirect_chain) - 1}.",
        "The final destination was analyzed using LinkShield URL rules."
    ]

    if len(redirect_chain) == 1:
        reasons.append(
            "The shortening service did not return an HTTP redirect."
        )

    for reason in original_result.get("reasons", []):
        if reason not in reasons:
            reasons.append(reason)

    for reason in destination_result.get("reasons", []):
        if reason not in reasons:
            reasons.append(reason)

    if risk_level == "High":
        recommendation = (
            "The final destination contains multiple suspicious indicators. "
            "Avoid opening the link or submitting personal information."
        )
    elif risk_level == "Medium":
        recommendation = (
            "The destination contains suspicious indicators. "
            "Verify the website through an independent trusted source."
        )
    else:
        recommendation = (
            "No major suspicious URL patterns were detected. "
            "This does not guarantee that the destination is safe."
        )

    return {
        "valid": True,
        "scan_type": "shortened_url",
        "original_url": original_url,
        "destination_url": destination_url,
        "redirect_chain": redirect_chain,
        "expansion_status": "Completed",
        "domain": destination_result.get("domain", ""),
        "risk_score": risk_score,
        "risk_level": risk_level,
        "reasons": reasons,
        "recommendation": recommendation
    }
