
import ipaddress
import re
from urllib.parse import urlparse


SUSPICIOUS_KEYWORDS = [
    "login",
    "verify",
    "verification",
    "account",
    "update",
    "secure",
    "banking",
    "password",
    "confirm",
    "signin",
    "wallet",
    "free",
    "prize",
    "claim",
    "urgent"
]


SHORTENED_DOMAINS = {
    "bit.ly",
    "tinyurl.com",
    "t.co",
    "is.gd",
    "cutt.ly",
    "rb.gy",
    "shorturl.at",
    "ow.ly"
}


def _invalid_result(url, reason, domain=""):
    """Return a consistent invalid URL result."""

    return {
        "valid": False,
        "url": url,
        "domain": domain,
        "risk_score": 0,
        "risk_level": "Unknown",
        "reasons": [reason]
    }


def _normalize_hostname(hostname):
    """
    Normalize a hostname using IDNA encoding.

    Returns a normalized hostname or raises ValueError.
    """

    hostname = hostname.strip().rstrip(".")

    if not hostname:
        raise ValueError("Hostname is empty.")

    # Handle IPv4 and IPv6 addresses.
    try:
        return str(ipaddress.ip_address(hostname))
    except ValueError:
        pass

    try:
        normalized = hostname.encode("idna").decode("ascii").lower()
    except UnicodeError as error:
        raise ValueError("Invalid international domain name.") from error

    if len(normalized) > 253:
        raise ValueError("Domain name is too long.")

    labels = normalized.split(".")

    if len(labels) < 2:
        raise ValueError("The URL does not contain a valid domain.")

    for label in labels:
        if not label or len(label) > 63:
            raise ValueError("Invalid domain label.")

        if not re.fullmatch(
            r"[a-z0-9](?:[a-z0-9-]*[a-z0-9])?",
            label
        ):
            raise ValueError("Invalid characters in domain name.")

    return normalized


def _is_ip_address(hostname):
    """Check whether a hostname is an IPv4 or IPv6 address."""

    try:
        ipaddress.ip_address(hostname)
        return True
    except ValueError:
        return False


def _contains_suspicious_keyword(value, keyword):
    """Match a keyword without matching unrelated substrings."""

    pattern = (
        r"(?<![a-z0-9])"
        + re.escape(keyword)
        + r"(?![a-z0-9])"
    )

    return bool(re.search(pattern, value))


def scan_url(url):
    """
    Analyze URL structure and return suspicious indicators.

    This is rule-based analysis, not a guarantee that a URL is safe.
    """

    reasons = []
    score = 0

    # Validate input.
    if not isinstance(url, str) or not url.strip():
        return _invalid_result(
            "",
            "Please enter a valid URL."
        )

    url = url.strip()

    if len(url) > 2048:
        return _invalid_result(
            url[:2048],
            "URL is too long to analyze."
        )

    # Reject control characters and whitespace.
    if any(character.isspace() or ord(character) < 32 for character in url):
        return _invalid_result(
            url,
            "URL contains invalid whitespace or control characters."
        )

    # Reject explicitly unsupported schemes instead of treating them
    # as part of a hostname.
    scheme_match = re.match(
        r"^([a-zA-Z][a-zA-Z0-9+.-]*)://",
        url
    )

    if scheme_match:
        supplied_scheme = scheme_match.group(1).lower()

        if supplied_scheme not in ("http", "https"):
            return _invalid_result(
                url,
                "Unsupported URL scheme."
            )
    else:
        url = "https://" + url

    try:
        parsed = urlparse(url)

        if parsed.scheme.lower() not in ("http", "https"):
            return _invalid_result(
                url,
                "Unsupported URL scheme."
            )

        hostname = parsed.hostname

        if not hostname:
            return _invalid_result(
                url,
                "The URL does not contain a hostname."
            )

        # Validate the port if one was supplied.
        try:
            parsed.port
        except ValueError:
            return _invalid_result(
                url,
                "URL contains an invalid port number."
            )

        hostname = _normalize_hostname(hostname)
        domain = hostname

        # Detect credentials or an @ symbol in the authority section.
        # An @ symbol in the URL path or query is not treated as
        # destination-obfuscation evidence.
        if "@" in parsed.netloc:
            score += 25
            reasons.append(
                "URL contains embedded credentials or an @ symbol "
                "that may obscure its destination."
            )

        # Check whether the hostname is an IP address.
        if _is_ip_address(hostname):
            score += 25
            reasons.append(
                "Website uses an IP address instead of a domain name."
            )

        # Check shortened URL services.
        if any(
            hostname == short_domain
            or hostname.endswith("." + short_domain)
            for short_domain in SHORTENED_DOMAINS
        ):
            score += 20
            reasons.append(
                "URL uses a public link-shortening service."
            )

        # Check suspicious keywords in the URL.
        searchable_url = (
            hostname
            + " "
            + parsed.path
            + " "
            + parsed.query
        ).lower()

        matched_keywords = [
            keyword
            for keyword in SUSPICIOUS_KEYWORDS
            if _contains_suspicious_keyword(
                searchable_url,
                keyword
            )
        ]

        if matched_keywords:
            score += min(25, len(matched_keywords) * 5)

            reasons.append(
                "Suspicious keywords found: "
                + ", ".join(matched_keywords)
            )

        # Check excessive subdomains.
        if not _is_ip_address(hostname):
            if len(hostname.split(".")) > 3:
                score += 15
                reasons.append(
                    "URL contains an unusually large number of subdomains."
                )

            # Check excessive hyphens.
            if hostname.count("-") >= 3:
                score += 10
                reasons.append(
                    "Domain contains multiple hyphens."
                )

        # Check unusually long URLs.
        if len(url) > 100:
            score += 10
            reasons.append(
                "URL is unusually long."
            )

        # Check HTTP instead of HTTPS.
        if parsed.scheme.lower() == "http":
            score += 10
            reasons.append(
                "Website does not use HTTPS."
            )

        # Keep the existing risk score range and thresholds.
        score = min(score, 100)

        if score >= 60:
            risk_level = "High"
        elif score >= 30:
            risk_level = "Medium"
        else:
            risk_level = "Low"

        if not reasons:
            reasons.append(
                "No major suspicious URL patterns were detected."
            )

        return {
            "valid": True,
            "url": url,
            "domain": domain,
            "risk_score": score,
            "risk_level": risk_level,
            "reasons": reasons
        }

    except (ValueError, TypeError) as error:
        return _invalid_result(
            url,
            f"Unable to analyze URL: {error}"
        )
