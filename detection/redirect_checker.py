
import ipaddress
import socket
import requests

from urllib.parse import urlparse, urljoin


MAX_URL_LENGTH = 2048
MAX_REDIRECTS = 10
REQUEST_TIMEOUT = (4, 8)


def validate_public_url(url):
    """
    Validate an HTTP/HTTPS URL and reject private or internal
    network destinations to reduce SSRF risks.
    """

    try:
        parsed = urlparse(url)

        if parsed.scheme not in ("http", "https"):
            return False, "Only HTTP and HTTPS URLs are allowed."

        if not parsed.hostname:
            return False, "Invalid URL hostname."

        if parsed.username or parsed.password:
            return False, "URLs containing login credentials are not allowed."

        hostname = parsed.hostname.rstrip(".").lower()

        if not hostname:
            return False, "Invalid URL hostname."

        try:
            port = parsed.port
        except ValueError:
            return False, "Invalid URL port."

        if port is None:
            port = 443 if parsed.scheme == "https" else 80

        if not 1 <= port <= 65535:
            return False, "Invalid URL port."

        # Reject local hostnames.
        if (
            hostname == "localhost"
            or hostname.endswith(".localhost")
            or hostname.endswith(".local")
        ):
            return False, "Local network destinations are not allowed."

        # Check whether the hostname is already an IP address.
        try:
            ip_addresses = [ipaddress.ip_address(hostname)]
        except ValueError:
            # Resolve domain names before making a request.
            try:
                address_info = socket.getaddrinfo(
                    hostname,
                    port,
                    type=socket.SOCK_STREAM
                )

                ip_addresses = list({
                    ipaddress.ip_address(item[4][0])
                    for item in address_info
                })

            except (socket.gaierror, OSError, ValueError):
                return False, "Unable to resolve the destination hostname."

        if not ip_addresses:
            return False, "No valid destination IP address found."

        # Reject the hostname if ANY resolved address is not public.
        for ip_address in ip_addresses:
            if not ip_address.is_global:
                return False, (
                    "Private, reserved, or internal network destinations "
                    "are not allowed."
                )

        return True, ""

    except (ValueError, TypeError):
        return False, "Invalid URL."


def invalid_result(url, reason, redirect_chain=None):
    """Return a consistent result when URL validation fails."""

    return {
        "valid": False,
        "original_url": url,
        "final_url": "",
        "redirect_count": 0,
        "redirect_chain": redirect_chain or [url],
        "reasons": [reason]
    }


def check_redirect(url):
    """Safely inspect HTTP/HTTPS redirects with destination validation."""

    if not isinstance(url, str) or not url.strip():
        return invalid_result("", "Please enter a URL.")

    url = url.strip()

    if len(url) > MAX_URL_LENGTH:
        return invalid_result(url[:MAX_URL_LENGTH], "URL is too long.")

    if "://" not in url:
        url = "https://" + url

    original_url = url
    current_url = url

    redirect_chain = [current_url]
    reasons = []
    redirect_count = 0

    # Validate the initial URL.
    is_safe, error_message = validate_public_url(current_url)

    if not is_safe:
        return invalid_result(
            original_url,
            error_message,
            redirect_chain
        )

    try:
        # Do not automatically follow redirects.
        # Each destination must be checked separately.
        with requests.Session() as session:

            # Avoid automatically using environment proxy settings.
            session.trust_env = False

            while True:

                is_safe, error_message = validate_public_url(current_url)

                if not is_safe:
                    return invalid_result(
                        original_url,
                        error_message,
                        redirect_chain
                    )

                response = session.get(
                    current_url,
                    allow_redirects=False,
                    timeout=REQUEST_TIMEOUT,
                    stream=True,
                    headers={
                        "User-Agent": "LinkShield-URL-Checker/1.0"
                    }
                )

                try:
                    status_code = response.status_code
                    location = response.headers.get("Location")

                    # No redirect: this is the final destination.
                    if status_code not in (301, 302, 303, 307, 308):
                        final_url = current_url

                        if redirect_count > 0:
                            reasons.append(
                                f"URL redirected {redirect_count} time(s)."
                            )

                        if redirect_count > 5:
                            reasons.append(
                                "URL passed through multiple redirects."
                            )

                        original_domain = urlparse(
                            original_url
                        ).hostname

                        final_domain = urlparse(
                            final_url
                        ).hostname

                        if original_domain != final_domain:
                            reasons.append(
                                "Final destination uses a different domain."
                            )

                        return {
                            "valid": True,
                            "original_url": original_url,
                            "final_url": final_url,
                            "redirect_count": redirect_count,
                            "redirect_chain": redirect_chain,
                            "reasons": reasons or [
                                "No redirects detected."
                            ]
                        }

                    if not location:
                        return invalid_result(
                            original_url,
                            "Redirect response did not provide a destination.",
                            redirect_chain
                        )

                    if redirect_count >= MAX_REDIRECTS:
                        return invalid_result(
                            original_url,
                            "Maximum redirect limit exceeded.",
                            redirect_chain
                        )

                    next_url = urljoin(current_url, location)

                    if len(next_url) > MAX_URL_LENGTH:
                        return invalid_result(
                            original_url,
                            "Redirect destination URL is too long.",
                            redirect_chain
                        )

                    # Validate the redirect destination before requesting it.
                    is_safe, error_message = validate_public_url(next_url)

                    if not is_safe:
                        return invalid_result(
                            original_url,
                            "Unsafe redirect blocked: " + error_message,
                            redirect_chain + [next_url]
                        )

                    if next_url in redirect_chain:
                        return invalid_result(
                            original_url,
                            "Redirect loop detected.",
                            redirect_chain + [next_url]
                        )

                    redirect_chain.append(next_url)
                    redirect_count += 1
                    current_url = next_url

                finally:
                    response.close()

    except requests.RequestException as error:
        return {
            "valid": False,
            "original_url": original_url,
            "final_url": "",
            "redirect_count": redirect_count,
            "redirect_chain": redirect_chain,
            "reasons": [
                f"Unable to check redirects: {type(error).__name__}."
            ]
        }
