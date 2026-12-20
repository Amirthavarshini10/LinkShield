
import ipaddress
import logging
import socket
import ssl
from datetime import datetime, timezone
from urllib.parse import urlparse

import certifi
import requests
import tldextract


logger = logging.getLogger(__name__)

RDAP_BOOTSTRAP_URL = "https://data.iana.org/rdap/dns.json"

REQUEST_TIMEOUT = 10
DNS_TIMEOUT = 5
SSL_TIMEOUT = 5


# Use the bundled Public Suffix List.
# This avoids downloading suffix data during every scan.
_DOMAIN_EXTRACTOR = tldextract.TLDExtract(
    suffix_list_urls=()
)


def _normalize_domain(value):
    """Extract and normalize a hostname from a URL or domain."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError("A valid domain or URL is required.")

    value = value.strip()

    if "://" not in value:
        value = "https://" + value

    parsed = urlparse(value)

    if parsed.scheme not in ("http", "https"):
        raise ValueError("Only HTTP and HTTPS URLs are supported.")

    if parsed.username or parsed.password:
        raise ValueError("URLs containing embedded credentials are not allowed.")

    hostname = parsed.hostname

    if not hostname:
        raise ValueError("The URL does not contain a valid hostname.")

    hostname = hostname.rstrip(".").encode("idna").decode("ascii").lower()

    if len(hostname) > 253:
        raise ValueError("Hostname is too long.")

    if any(not label or len(label) > 63 for label in hostname.split(".")):
        raise ValueError("Invalid hostname format.")

    return hostname


def _is_public_ip(address):
    """Return True only for globally routable IP addresses."""
    try:
        ip = ipaddress.ip_address(address)
        return ip.is_global
    except ValueError:
        return False


def _resolve_domain(domain):
    """
    Resolve a hostname and reject it if any returned address
    is not globally routable.
    """
    try:
        results = socket.getaddrinfo(
            domain,
            None,
            type=socket.SOCK_STREAM
        )

        addresses = sorted({
            item[4][0]
            for item in results
        })

        if not addresses:
            return {
                "success": False,
                "ips": [],
                "error": "No IP addresses were returned."
            }

        unsafe_addresses = [
            address
            for address in addresses
            if not _is_public_ip(address)
        ]

        if unsafe_addresses:
            return {
                "success": False,
                "ips": addresses,
                "error": "The domain resolved to a non-public IP address."
            }

        return {
            "success": True,
            "ips": addresses,
            "error": None
        }

    except socket.gaierror:
        logger.exception("DNS resolution failed for %s", domain)

        return {
            "success": False,
            "ips": [],
            "error": "DNS resolution failed."
        }

    except Exception:
        logger.exception("Unexpected DNS error for %s", domain)

        return {
            "success": False,
            "ips": [],
            "error": "Unexpected DNS inspection error."
        }


def _check_ssl(domain, validated_ips):
    """
    Inspect the SSL certificate by connecting directly to a
    previously validated IP address.

    The original hostname is retained for SNI and certificate
    hostname verification.
    """
    if not validated_ips:
        return {
            "available": False,
            "valid": False,
            "issuer": None,
            "expires_at": None,
            "days_remaining": None,
            "error": "SSL inspection skipped because DNS validation failed."
        }

    context = ssl.create_default_context(cafile=certifi.where())

    last_error = "SSL connection failed."

    for address in validated_ips:
        raw_socket = None
        secure_socket = None

        try:
            family = (
                socket.AF_INET6
                if ":" in address
                else socket.AF_INET
            )

            raw_socket = socket.socket(
                family,
                socket.SOCK_STREAM
            )
            raw_socket.settimeout(SSL_TIMEOUT)

            # Connect directly to the validated IP.
            raw_socket.connect((address, 443))

            secure_socket = context.wrap_socket(
                raw_socket,
                server_hostname=domain
            )

            certificate = secure_socket.getpeercert()

            issuer_parts = []

            for group in certificate.get("issuer", []):
                for key, value in group:
                    if key in ("organizationName", "commonName"):
                        issuer_parts.append(f"{key}={value}")

            expiry_string = certificate.get("notAfter")

            if not expiry_string:
                raise ValueError("Certificate expiry date is unavailable.")

            expiry_date = datetime.strptime(
                expiry_string,
                "%b %d %H:%M:%S %Y %Z"
            ).replace(tzinfo=timezone.utc)

            now = datetime.now(timezone.utc)

            return {
                "available": True,
                "valid": True,
                "issuer": ", ".join(issuer_parts) or "Unknown",
                "expires_at": expiry_date.isoformat(),
                "days_remaining": (expiry_date - now).days,
                "error": None
            }

        except ssl.SSLCertVerificationError:
            logger.warning(
                "SSL certificate verification failed for %s",
                domain
            )

            return {
                "available": True,
                "valid": False,
                "issuer": None,
                "expires_at": None,
                "days_remaining": None,
                "error": "SSL certificate verification failed."
            }

        except Exception as exc:
            logger.warning(
                "SSL inspection failed for %s at %s: %s",
                domain,
                address,
                exc
            )
            last_error = "SSL inspection could not be completed."

        finally:
            if secure_socket:
                secure_socket.close()
            elif raw_socket:
                raw_socket.close()

    return {
        "available": False,
        "valid": False,
        "issuer": None,
        "expires_at": None,
        "days_remaining": None,
        "error": last_error
    }


def _parse_rdap_date(events):
    """Extract the registration date from RDAP event records."""
    if not isinstance(events, list):
        return None

    for event in events:
        if not isinstance(event, dict):
            continue

        action = str(event.get("eventAction", "")).lower()

        if action in ("registration", "registered"):
            return event.get("eventDate")

    return None


def _get_rdap_server(domain):
    """Find the authoritative RDAP server using IANA bootstrap data."""
    try:
        response = requests.get(
            RDAP_BOOTSTRAP_URL,
            timeout=REQUEST_TIMEOUT,
            verify=certifi.where(),
            headers={"Accept": "application/json"}
        )
        response.raise_for_status()

        bootstrap = response.json()

        for entry in bootstrap.get("services", []):
            if not isinstance(entry, list) or len(entry) != 2:
                continue

            tlds, servers = entry

            if not isinstance(tlds, list) or not isinstance(servers, list):
                continue

            labels = domain.lower().split(".")

            for index in range(len(labels)):
                candidate = ".".join(labels[index:])

                if candidate in tlds and servers:
                    server = servers[0].rstrip("/")

                    if server.startswith("https://"):
                        return server

        return None

    except Exception:
        logger.exception("Unable to retrieve IANA RDAP bootstrap data.")
        return None


def _get_registrable_domain(domain):
    """
    Convert a hostname into its registrable domain.

    Examples:
        www.microsoft.com -> microsoft.com
        mail.google.com -> google.com
        www.python.org -> python.org
        www.example.co.uk -> example.co.uk
    """
    extracted = _DOMAIN_EXTRACTOR(domain)

    registrable_domain = extracted.top_domain_under_public_suffix

    if not registrable_domain:
        raise ValueError(
            "Could not identify the registrable domain."
        )

    return registrable_domain


def check_domain_registration(domain):
    """Retrieve registration information for the registrable domain."""

    result = {
        "available": False,
        "registered": None,
        "registration_date": None,
        "domain_age_days": None,
        "rdap_server": None,
        "error": None
    }

    try:
        # Extract the actual registered domain.
        registrable_domain = _get_registrable_domain(domain)

        logger.info(
            "RDAP lookup: hostname=%s, registrable_domain=%s",
            domain,
            registrable_domain
        )

        # Find the authoritative RDAP server.
        server = _get_rdap_server(registrable_domain)

        if not server:
            result["error"] = (
                "No RDAP server was found for this domain extension."
            )
            return result

        result["rdap_server"] = server

        # Query the registrable domain, not its subdomain.
        response = requests.get(
            f"{server}/domain/{registrable_domain}",
            timeout=REQUEST_TIMEOUT,
            verify=certifi.where(),
            headers={
                "Accept": "application/rdap+json, application/json",
                "User-Agent": "LinkShield Domain Intelligence"
            }
        )

        # A 404 means the RDAP server did not find a registration.
        if response.status_code == 404:
            result["available"] = True
            result["registered"] = False
            return result

        # Handle other unsuccessful HTTP responses explicitly.
        if response.status_code >= 400:
            result["error"] = (
                f"RDAP server returned HTTP {response.status_code}."
            )

            logger.warning(
                "RDAP HTTP error for %s: %s",
                registrable_domain,
                response.status_code
            )

            return result

        data = response.json()

        if not isinstance(data, dict):
            result["error"] = (
                "RDAP server returned an unexpected response."
            )
            return result

        registration_date = _parse_rdap_date(
            data.get("events", [])
        )

        result["available"] = True
        result["registered"] = True
        result["registration_date"] = registration_date

        if registration_date:
            registered_at = datetime.fromisoformat(
                registration_date.replace("Z", "+00:00")
            )

            if registered_at.tzinfo is None:
                registered_at = registered_at.replace(
                    tzinfo=timezone.utc
                )

            age = datetime.now(timezone.utc) - registered_at

            result["domain_age_days"] = max(0, age.days)

        return result

    except requests.RequestException:
        logger.exception(
            "RDAP network request failed for %s",
            domain
        )

        result["error"] = (
            "RDAP registration lookup failed."
        )
        return result

    except (ValueError, TypeError, KeyError):
        logger.exception(
            "Unable to process RDAP information for %s",
            domain
        )

        result["error"] = (
            "RDAP information could not be interpreted."
        )
        return result

    except Exception:
        logger.exception(
            "Unexpected RDAP error for %s",
            domain
        )

        result["error"] = (
            "Unexpected registration inspection error."
        )
        return result


def analyze_domain(value):
    """
    Perform DNS, IP, SSL and domain registration inspection.

    This function provides technical information only.
    It does not independently declare a website safe or malicious.
    """
    result = {
        "domain": "",
        "dns": {
            "resolved": False,
            "ips": [],
            "error": None
        },
        "ssl": {
            "available": False,
            "valid": False,
            "issuer": None,
            "expires_at": None,
            "days_remaining": None,
            "error": None
        },
        "rdap": {
            "available": False,
            "registered": None,
            "registration_date": None,
            "domain_age_days": None,
            "rdap_server": None,
            "error": None
        },
        "indicators": [],
        "errors": []
    }

    try:
        domain = _normalize_domain(value)
        result["domain"] = domain

        # IP literals are not domain-registration lookups.
        try:
            ipaddress.ip_address(domain)

            result["dns"]["ips"] = [domain]
            result["dns"]["resolved"] = True

            if not _is_public_ip(domain):
                result["errors"].append(
                    "The supplied IP address is not globally routable."
                )
                return result

            result["errors"].append(
                "Domain registration inspection is not applicable to an IP address."
            )
            return result

        except ValueError:
            pass

        dns_result = _resolve_domain(domain)

        result["dns"] = {
            "resolved": dns_result["success"],
            "ips": dns_result["ips"],
            "error": dns_result["error"]
        }

        if not dns_result["success"]:
            result["errors"].append(dns_result["error"])

            if "non-public IP" in dns_result["error"]:
                result["indicators"].append(
                    "Domain resolved to a non-public IP address."
                )

            return result

        result["ssl"] = _check_ssl(
            domain,
            dns_result["ips"]
        )

        if result["ssl"]["error"]:
            result["errors"].append(result["ssl"]["error"])

        if result["ssl"]["available"] and not result["ssl"]["valid"]:
            result["indicators"].append(
                "SSL certificate verification failed."
            )

        if (
            result["ssl"]["days_remaining"] is not None
            and result["ssl"]["days_remaining"] < 30
        ):
            result["indicators"].append(
                "SSL certificate expires within 30 days."
            )

        result["rdap"] = check_domain_registration(domain)

        if result["rdap"]["error"]:
            result["errors"].append(result["rdap"]["error"])

        age = result["rdap"]["domain_age_days"]

        if age is not None and age < 30:
            result["indicators"].append(
                "Domain registration is less than 30 days old."
            )

        return result

    except ValueError as exc:
        result["errors"].append(str(exc))
        return result

    except Exception:
        logger.exception("Domain intelligence analysis failed.")
        result["errors"].append(
            "Domain intelligence analysis could not be completed."
        )
        return result
