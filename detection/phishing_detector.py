
import re
import ipaddress
from urllib.parse import urlparse

import tldextract


SUSPICIOUS_BRANDS = [
    "paypal",
    "google",
    "microsoft",
    "apple",
    "amazon",
    "facebook",
    "instagram",
    "netflix",
    "whatsapp",
    "linkedin",
    "telegram",
    "sbi",
    "hdfc",
    "icici"
]


# Known official domain suffixes.
# These help avoid flagging legitimate official brand domains.
OFFICIAL_BRAND_DOMAINS = {
    "paypal": ["paypal.com"],
    "google": ["google.com"],
    "microsoft": ["microsoft.com"],
    "apple": ["apple.com"],
    "amazon": ["amazon.com"],
    "facebook": ["facebook.com"],
    "instagram": ["instagram.com"],
    "netflix": ["netflix.com"],
    "whatsapp": ["whatsapp.com"],
    "linkedin": ["linkedin.com"],
    "telegram": ["telegram.org"],
    "sbi": ["sbi.co.in"],
    "hdfc": ["hdfcbank.com"],
    "icici": ["icicibank.com"]
}


PHISHING_TERMS = [
    "verify your account",
    "confirm your identity",
    "account suspended",
    "unusual activity",
    "update your password",
    "login immediately",
    "account blocked",
    "security alert",
    "reset your password",
    "verify now"
]


SUSPICIOUS_WORDS = [
    "login",
    "signin",
    "verify",
    "secure",
    "account",
    "password",
    "banking",
    "confirm",
    "update",
    "wallet"
]


# Use the bundled Public Suffix List.
# This avoids downloading a suffix list during execution.
_DOMAIN_EXTRACTOR = tldextract.TLDExtract(
    suffix_list_urls=()
)


def _invalid_result(reason):
    """Return a consistent invalid analysis result."""

    return {
        "risk_score": 0,
        "risk_level": "Unknown",
        "reasons": [reason]
    }


def _normalize_hostname(hostname):
    """Normalize and validate a hostname."""

    hostname = hostname.strip().rstrip(".")

    if not hostname:
        raise ValueError("Hostname is empty.")

    # Support IPv4 and IPv6 addresses.
    try:
        return str(ipaddress.ip_address(hostname))
    except ValueError:
        pass

    try:
        hostname = hostname.encode("idna").decode("ascii").lower()
    except UnicodeError as error:
        raise ValueError("Invalid international domain name.") from error

    if len(hostname) > 253:
        raise ValueError("Domain name is too long.")

    labels = hostname.split(".")

    if len(labels) < 2:
        raise ValueError("Invalid domain name.")

    for label in labels:
        if not label or len(label) > 63:
            raise ValueError("Invalid domain label.")

        if not re.fullmatch(
            r"[a-z0-9](?:[a-z0-9-]*[a-z0-9])?",
            label
        ):
            raise ValueError("Invalid domain characters.")

    return hostname


def _is_official_brand_domain(brand, hostname):
    """Check whether the hostname matches a known official domain."""

    official_domains = OFFICIAL_BRAND_DOMAINS.get(brand, [])

    return any(
        hostname == official_domain
        or hostname.endswith("." + official_domain)
        for official_domain in official_domains
    )


def _contains_brand_impersonation(brand, hostname, registered_domain):
    """
    Detect brand names used in misleading hostname positions.

    Examples:
        paypal.example.com
        paypal.com.example.org
        secure-paypal-login.com
    """

    if _is_official_brand_domain(brand, hostname):
        return False

    hostname_labels = hostname.split(".")

    extracted = _DOMAIN_EXTRACTOR(hostname)

    registered_label = extracted.domain.lower()

    if not registered_label:
        return False

    # Brand in subdomain labels.
    subdomain_labels = hostname_labels[:-2]

    if any(
        label == brand
        or label.startswith(brand + "-")
        or label.endswith("-" + brand)
        for label in subdomain_labels
    ):
        return True

    # Brand included in a misleading registered domain.
    if brand in registered_label:
        return True

    return False


def _normalize_search_text(value):
    """Normalize separators for phrase matching."""

    value = value.lower()

    value = re.sub(r"[-_]+", " ", value)
    value = re.sub(r"\s+", " ", value)

    return value.strip()


def detect_phishing(url):
    """Detect possible phishing indicators in a URL."""

    if not isinstance(url, str) or not url.strip():
        return _invalid_result("Please enter a URL.")

    url = url.strip()

    if len(url) > 2048:
        return _invalid_result("URL is too long to analyze.")

    if any(
        character.isspace() or ord(character) < 32
        for character in url
    ):
        return _invalid_result(
            "URL contains invalid whitespace or control characters."
        )

    # Reject unsupported schemes instead of interpreting them
    # as part of a hostname.
    scheme_match = re.match(
        r"^([a-zA-Z][a-zA-Z0-9+.-]*)://",
        url
    )

    if scheme_match:
        supplied_scheme = scheme_match.group(1).lower()

        if supplied_scheme not in ("http", "https"):
            return _invalid_result("Unsupported URL scheme.")
    else:
        url = "https://" + url

    try:
        parsed = urlparse(url)

        if parsed.scheme.lower() not in ("http", "https"):
            return _invalid_result("Unsupported URL scheme.")

        hostname = parsed.hostname

        if not hostname:
            return _invalid_result("URL does not contain a hostname.")

        try:
            parsed.port
        except ValueError:
            return _invalid_result("URL contains an invalid port number.")

        hostname = _normalize_hostname(hostname)

        score = 0
        reasons = []

        # Identify registered domain using the Public Suffix List.
        try:
            ipaddress.ip_address(hostname)
            is_ip = True
            registered_domain = hostname
        except ValueError:
            is_ip = False

            extracted = _DOMAIN_EXTRACTOR(hostname)

            registered_domain = (
                extracted.top_domain_under_public_suffix
            )

            if not registered_domain:
                return _invalid_result(
                    "Unable to identify the registered domain."
                )

        # 1. Detect possible brand impersonation.
        if not is_ip:
            detected_brands = []

            for brand in SUSPICIOUS_BRANDS:
                if _contains_brand_impersonation(
                    brand,
                    hostname,
                    registered_domain
                ):
                    detected_brands.append(brand)

            if detected_brands:
                score += min(50, len(detected_brands) * 25)

                for brand in detected_brands:
                    reasons.append(
                        f"Possible impersonation of the {brand} brand."
                    )

        # Analyze hostname, path and query separately.
        searchable_url = (
            hostname + " " + parsed.path + " " + parsed.query
        )

        searchable_url = _normalize_search_text(searchable_url)

        # 2. Detect phishing-related phrases.
        matched_terms = []

        for term in PHISHING_TERMS:
            normalized_term = _normalize_search_text(term)

            pattern = (
                r"(?<![a-z0-9])"
                + re.escape(normalized_term)
                + r"(?![a-z0-9])"
            )

            if re.search(pattern, searchable_url):
                matched_terms.append(term)

        if matched_terms:
            score += min(30, len(matched_terms) * 10)

            for term in matched_terms:
                reasons.append(
                    f"Phishing-related phrase detected: {term}."
                )

        # 3. Detect suspicious individual words.
        matched_words = []

        for word in SUSPICIOUS_WORDS:
            pattern = (
                r"(?<![a-z0-9])"
                + re.escape(word)
                + r"(?![a-z0-9])"
            )

            if re.search(pattern, searchable_url):
                matched_words.append(word)

        if matched_words:
            score += min(20, len(matched_words) * 5)

            reasons.append(
                "Suspicious words found: "
                + ", ".join(matched_words)
            )

        # 4. Detect multiple subdomains.
        if not is_ip:
            labels = hostname.split(".")

            if len(labels) > 3:
                score += 15

                reasons.append(
                    "URL contains multiple subdomains."
                )

        # 5. Detect embedded credentials.
        if parsed.username or parsed.password:
            score += 20

            reasons.append(
                "URL contains embedded user information."
            )

        # 6. Detect unusually long hostnames.
        if len(hostname) > 50:
            score += 10

            reasons.append(
                "Domain name is unusually long."
            )

        # Preserve existing score range.
        score = min(score, 100)

        if score >= 60:
            level = "High"
        elif score >= 30:
            level = "Medium"
        else:
            level = "Low"

        if not reasons:
            reasons.append(
                "No major phishing indicators detected."
            )

        return {
            "risk_score": score,
            "risk_level": level,
            "reasons": reasons
        }

    except (ValueError, TypeError):
        return _invalid_result(
            "Unable to analyze this URL."
        )
