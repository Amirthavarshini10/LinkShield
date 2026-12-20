
import re


# Phrase indicators and their individual weights.
SCAM_PHRASES = {
    "you have won": 20,
    "you won": 20,
    "claim your prize": 20,
    "claim your reward": 15,
    "claim reward": 15,
    "click the link": 10,
    "verify your account": 20,
    "account blocked": 20,
    "account suspended": 20,
    "urgent action required": 15,
    "send otp": 40,
    "share otp": 40,
    "send your password": 40,
    "bank account details": 25,
    "update kyc": 20,
    "kyc expired": 20,
    "lottery winner": 25,
    "lottery prize": 25,
    "free gift": 10,
    "receive money": 10,
    "pay processing fee": 25,
    "job offer guaranteed": 20,
    "investment guaranteed": 20,
    "double your money": 25,
    "limited time": 5
}


SENSITIVE_PATTERNS = [
    r"\b(?:send|share|provide|reply with|tell us)\b.{0,50}\b(?:otp|password|pin|cvv|card number|upi pin)\b",
    r"\b(?:otp|password|pin|cvv|card number|upi pin)\b.{0,50}\b(?:send|share|provide|reply)\b",
    r"\b(?:enter|submit)\b.{0,40}\b(?:otp|password|pin|cvv|upi pin)\b"
]


BANKING_PATTERNS = [
    r"\b(?:account|bank account)\b.{0,40}\b(?:blocked|suspended|frozen|disabled)\b",
    r"\b(?:update|verify|complete)\b.{0,30}\bkyc\b",
    r"\bkyc\b.{0,30}\b(?:expired|blocked|suspended)\b",
    r"\b(?:send|share|provide)\b.{0,40}\b(?:bank details|account number|ifsc|upi id)\b"
]


PAYMENT_PATTERNS = [
    r"\bpay\b.{0,60}\b(?:processing fee|registration fee|tax|charge|deposit)\b",
    r"\b(?:processing fee|registration fee|advance payment)\b.{0,40}\b(?:required|mandatory|to claim|to receive)\b",
    r"\btransfer\b.{0,40}\b(?:money|amount|payment)\b.{0,40}\b(?:personal account|individual account)\b"
]


URL_PATTERN = re.compile(
    r"https?://[^\s<>\"']+|www\.[^\s<>\"']+",
    re.IGNORECASE
)


# Only explicit warnings that negate an action are used to
# exclude that sentence from scam scoring.
WARNING_PATTERNS = [
    r"\b(?:do not|don't|never|avoid)\b.{0,80}\b(?:click|clicking|pay|paying|share|sharing|send|sending|reply|replying|transfer|transferring|provide|providing|enter|entering)\b"
]


def _matches(content, patterns):
    """Return whether any supplied regular expression matches."""

    return any(
        re.search(pattern, content, re.IGNORECASE)
        for pattern in patterns
    )


def _is_warning_message(content):
    """Identify explicit warning or negated-action language."""

    return _matches(content, WARNING_PATTERNS)


def _normalize_content(message):
    """Normalize whitespace and lowercase the message."""

    return re.sub(
        r"\s+",
        " ",
        message.lower()
    ).strip()


def _remove_warning_clauses(content):
    """
    Remove sentences that explicitly tell the reader not to
    perform a potentially risky action.

    Other sentences remain available for scam analysis.
    """

    sentences = re.split(
        r"(?<=[.!?])\s+|\n+",
        content
    )

    retained_sentences = []
    warning_found = False

    for sentence in sentences:
        sentence = sentence.strip()

        if not sentence:
            continue

        if _is_warning_message(sentence):
            warning_found = True
            continue

        retained_sentences.append(sentence)

    return " ".join(retained_sentences), warning_found


def _find_phrase_matches(content):
    """Find configured phrases using word-boundary matching."""

    matched = []

    for phrase, points in SCAM_PHRASES.items():
        phrase_pattern = (
            r"\b" +
            re.escape(phrase).replace(r"\ ", r"\s+") +
            r"\b"
        )

        if re.search(phrase_pattern, content, re.IGNORECASE):
            matched.append((phrase, points))

    return matched


def detect_message_scam(message):
    """Analyze SMS and messages for common scam indicators."""

    if not isinstance(message, str) or not message.strip():
        return {
            "valid": False,
            "risk_score": 0,
            "risk_level": "Unknown",
            "reasons": [
                "Please enter a message to analyze."
            ]
        }

    if len(message) > 20000:
        return {
            "valid": False,
            "risk_score": 0,
            "risk_level": "Unknown",
            "reasons": [
                "Message is too long to analyze."
            ]
        }

    content = _normalize_content(message)

    # Exclude explicit warning sentences without ignoring
    # other potentially suspicious instructions in the message.
    analysis_content, warning_found = _remove_warning_clauses(content)

    score = 0
    reasons = []

    # If the entire message consists of explicit warnings,
    # do not classify it as a scam.
    if not analysis_content.strip():
        return {
            "valid": True,
            "risk_score": 0,
            "risk_level": "Low",
            "reasons": [
                "Message contains warning instructions rather than "
                "suspicious actions."
            ]
        }

    # 1. Detect suspicious phrases.
    matched_phrases = _find_phrase_matches(analysis_content)

    if matched_phrases:
        # Phrase indicators are grouped and capped to avoid
        # excessive scoring from several similar expressions.
        phrase_score = sum(
            points for _, points in matched_phrases
        )

        score += min(35, phrase_score)

        for phrase, _ in matched_phrases:
            reasons.append(
                f"Suspicious message phrase detected: '{phrase}'."
            )

    # 2. Detect requests for sensitive information.
    if _matches(analysis_content, SENSITIVE_PATTERNS):
        score += 35

        reasons.append(
            "Message requests sensitive authentication or payment information."
        )

    # 3. Detect banking and KYC fraud patterns.
    if _matches(analysis_content, BANKING_PATTERNS):
        score += 25

        reasons.append(
            "Message contains suspicious banking or KYC-related instructions."
        )

    # 4. Detect suspicious payment requests.
    if _matches(analysis_content, PAYMENT_PATTERNS):
        score += 25

        reasons.append(
            "Message requests a potentially suspicious payment or fee."
        )

    # 5. Detect URLs in the original message.
    # A URL remains relevant even when another sentence is a warning.
    urls = URL_PATTERN.findall(message)

    if urls:
        score += 10

        reasons.append(
            "Message contains a web link. Verify its destination before opening."
        )

    # 6. Limit the risk score to 100.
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
                "Message contains warning language. No separate "
                "suspicious scam indicators were detected."
            )
        else:
            reasons.append(
                "No major message scam indicators were detected."
            )

    return {
        "valid": True,
        "risk_score": score,
        "risk_level": level,
        "reasons": reasons
    }
