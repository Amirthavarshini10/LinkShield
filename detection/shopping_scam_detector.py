
import re


SCAM_INDICATORS = {
    "cash on delivery unavailable": 10,
    "payment through personal account": 25,
    "pay through upi": 10,
    "no refund": 15,
    "no return": 10,
    "limited time offer": 5,
    "100% free": 10,
    "too good to be true": 20,
    "whatsapp order only": 15,
    "telegram order only": 15,
    "send payment screenshot": 15,
    "advance payment required": 20,
    "advance payment": 20,
    "pay advance": 20,
    "bank transfer only": 20,
    "bank transfer": 20,
    "no contact details": 15,
    "no customer support": 15,
    "guaranteed lowest price": 5
}


PAYMENT_PATTERNS = [
    r"\bpay\b.{0,40}\b(?:advance|deposit|fee|booking amount)\b",
    r"\b(?:advance|deposit|booking amount)\b.{0,40}\b(?:required|mandatory|before delivery)\b",
    r"\btransfer\b.{0,40}\b(?:personal account|individual account)\b",
    r"\bpay\b.{0,40}\b(?:personal upi|personal bank account)\b",
    r"\b(?:send|transfer)\b.{0,40}\b(?:upi id|bank account)\b"
]


SENSITIVE_PATTERNS = [
    r"\b(?:send|share|provide|enter|reply with)\b.{0,40}\b(?:otp|password|pin|cvv|card number)\b",
    r"\b(?:otp|password|pin|cvv|card number)\b.{0,40}\b(?:send|share|provide|reply)\b",
    r"\b(?:verify|confirm)\b.{0,30}\b(?:card|bank account|payment)\b.{0,30}\b(?:otp|pin|cvv)\b"
]


DISCOUNT_PATTERNS = [
    r"\b(\d{2,3})\s*%\s*off\b",
    r"\b(\d{2,3})\s*%\s*discount\b",
    r"\bdiscount\s+of\s+(\d{2,3})\s*%"
]


WARNING_PATTERNS = [
    r"\b(?:do not|don't|never|avoid)\b.{0,60}\b(?:pay|paying|share|sharing|send|sending|click|clicking|transfer|transferring)\b"
]


LEGITIMATE_CONTEXT = [
    r"\b(?:our|official)\s+(?:return|refund)\s+policy\b",
    r"\b(?:returns|refunds)\s+accepted\b",
    r"\b(?:customer care|customer support)\s+(?:available|number)\b",
    r"\b(?:secure|encrypted)\s+payment\b",
    r"\bofficial checkout\b",
    r"\bno advance payment\b"
]


def _has_warning_context(content):
    """Identify explicit warnings against suspicious actions."""

    return any(
        re.search(pattern, content, re.IGNORECASE)
        for pattern in WARNING_PATTERNS
    )


def _has_legitimate_context(content):
    """Identify common legitimate shopping policy statements."""

    return any(
        re.search(pattern, content, re.IGNORECASE)
        for pattern in LEGITIMATE_CONTEXT
    )


def _is_negated_match(content, match_start):
    """
    Check whether a suspicious phrase is explicitly negated.

    Examples:
    - No advance payment is required.
    - Advance payment is not required.
    - Advance payment is never mandatory.

    This prevents ordinary payment-policy statements from
    being treated as suspicious payment demands.
    """

    prefix = content[max(0, match_start - 90):match_start]

    negation_pattern = (
        r"\b(?:no|not|never|without|isn't|aren't|"
        r"wasn't|weren't|is not|are not|was not|were not)\b"
        r"(?:\W+\w+){0,5}\W*$"
    )

    return bool(
        re.search(
            negation_pattern,
            prefix,
            re.IGNORECASE
        )
    )


def _find_matches(content, patterns):
    """Return only non-negated regular-expression matches."""

    active_matches = []

    for pattern in patterns:
        for match in re.finditer(
            pattern,
            content,
            re.IGNORECASE
        ):
            if not _is_negated_match(content, match.start()):
                active_matches.append(match)

    return active_matches


def _remove_warning_sentences(content):
    """
    Remove explicit warning sentences from scoring.

    Other sentences remain available for analysis.
    """

    sentences = re.split(
        r"(?<=[.!?])\s+|\n+",
        content
    )

    retained = []
    warning_found = False

    for sentence in sentences:
        sentence = sentence.strip()

        if not sentence:
            continue

        if _has_warning_context(sentence):
            warning_found = True
            continue

        retained.append(sentence)

    return " ".join(retained), warning_found


def _find_discount(content):
    """Detect discounts between 90% and 100%."""

    for pattern in DISCOUNT_PATTERNS:
        matches = re.findall(
            pattern,
            content,
            re.IGNORECASE
        )

        for match in matches:
            discount = int(match)

            if 90 <= discount <= 100:
                return True

    return False


def detect_shopping_scam(text):
    """Identify common suspicious online shopping indicators."""

    if not isinstance(text, str) or not text.strip():
        return {
            "valid": False,
            "risk_score": 0,
            "risk_level": "Unknown",
            "reasons": [
                "Please enter shopping website details."
            ]
        }

    if len(text) > 20000:
        return {
            "valid": False,
            "risk_score": 0,
            "risk_level": "Unknown",
            "reasons": [
                "Shopping information is too long to analyze."
            ]
        }

    content = re.sub(
        r"\s+",
        " ",
        text.lower()
    ).strip()

    analysis_content, warning_found = _remove_warning_sentences(
        content
    )

    if not analysis_content:
        return {
            "valid": True,
            "risk_score": 0,
            "risk_level": "Low",
            "reasons": [
                "Message contains warning instructions rather than "
                "suspicious shopping actions."
            ]
        }

    score = 0
    reasons = []

    legitimate_context = _has_legitimate_context(
        analysis_content
    )

    # 1. Suspicious shopping phrases.
    matched_indicators = []

    for phrase, points in SCAM_INDICATORS.items():

        if phrase not in analysis_content:
            continue

        # Find the phrase's actual occurrence.
        occurrences = list(
            re.finditer(
                re.escape(phrase),
                analysis_content,
                re.IGNORECASE
            )
        )

        # Ignore phrases explicitly negated by the sentence.
        active_occurrences = [
            match for match in occurrences
            if not _is_negated_match(
                analysis_content,
                match.start()
            )
        ]

        if not active_occurrences:
            continue

        # Preserve the legitimate-policy exception for refund
        # and return statements.
        if (
            phrase in {"no refund", "no return"}
            and legitimate_context
        ):
            continue

        matched_indicators.append((phrase, points))

    if matched_indicators:
        indicator_score = sum(
            points for _, points in matched_indicators
        )

        score += min(35, indicator_score)

        for phrase, _ in matched_indicators:
            reasons.append(
                f"Suspicious shopping indicator detected: '{phrase}'."
            )

    # 2. Suspicious payment demands.
    payment_matches = _find_matches(
        analysis_content,
        PAYMENT_PATTERNS
    )

    if payment_matches:

        # Avoid adding the same payment signal twice.
        payment_phrase_detected = any(
            phrase in analysis_content
            for phrase in (
                "advance payment",
                "pay advance",
                "bank transfer",
                "payment through personal account",
                "pay through upi"
            )
        )

        if not payment_phrase_detected:
            score += 25

        reasons.append(
            "Shopping website contains potentially suspicious "
            "payment instructions."
        )

    # 3. Sensitive authentication information.
    sensitive_matches = _find_matches(
        analysis_content,
        SENSITIVE_PATTERNS
    )

    if sensitive_matches:
        score += 35

        reasons.append(
            "Shopping website requests sensitive payment "
            "or authentication information."
        )

    # 4. Unusually high discounts.
    if _find_discount(analysis_content):
        score += 15

        reasons.append(
            "Website advertises an unusually high discount of 90% or more."
        )

    score = min(score, 100)

    if score >= 60:
        level = "High"
    elif score >= 30:
        level = "Medium"
    else:
        level = "Low"

    if not reasons:
        if warning_found:
            reasons.append(
                "Warning language detected. No separate suspicious "
                "shopping indicators were identified."
            )
        else:
            reasons.append(
                "No major shopping scam indicators were detected."
            )

    return {
        "valid": True,
        "risk_score": score,
        "risk_level": level,
        "reasons": reasons
    }
