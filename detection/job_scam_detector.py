
import re


SCAM_PHRASES = {
    "advance payment": 25,
    "registration fee": 25,
    "processing fee": 20,
    "pay to get job": 30,
    "guaranteed job": 20,
    "no interview": 20,
    "work from home": 5,
    "earn money instantly": 20,
    "limited vacancies": 10,
    "immediate joining": 5,
    "no experience required": 5,
    "training fee": 20,
    "security deposit": 25,
    "refundable deposit": 25,
    "whatsapp only": 15,
    "telegram only": 15,
    "personal bank account": 25,
    "send your otp": 40,
    "share your password": 40
}


FEE_PATTERNS = [
    r"\b(?:pay|send|transfer|deposit)\b.{0,40}\b(?:fee|money|amount|deposit|charges)\b",
    r"\b(?:fee|deposit|charges)\b.{0,40}\b(?:required|mandatory|before joining|to proceed)\b",
    r"\b(?:registration|application|interview|processing|training)\s+(?:fee|charge|payment)\b",
    r"\brefundable\s+(?:fee|deposit|payment)\b"
]


SALARY_PATTERNS = [
    r"\bearn\s+(?:rs\.?|inr|₹)?\s?\d+\s*(?:lakh|lakhs|lpa)\s*(?:per month|monthly)\b",
    r"\bearn\s+(?:rs\.?|inr|₹)?\s?\d{4,}\s*(?:per day|daily)\b",
    r"\b(?:salary|income|earnings)\s+(?:of\s+)?(?:rs\.?|inr|₹)?\s?\d+\s*(?:lakh|lakhs)\s*(?:per month|monthly)\b",
    r"\bguaranteed\s+(?:income|salary|earnings)\b"
]


SENSITIVE_PATTERNS = [
    r"\b(?:send|share|provide|submit|reply with)\b.{0,50}\b(?:otp|password|pin|cvv|card number)\b",
    r"\b(?:otp|password|pin|cvv|card number)\b.{0,50}\b(?:send|share|provide|reply)\b",
    r"\b(?:aadhaar|aadhar)\s+(?:number|card|details)\b",
    r"\bpan\s+(?:number|card|details)\b",
    r"\b(?:bank account|account number|ifsc|upi id)\b.{0,40}\b(?:send|share|provide|submit)\b",
    r"\b(?:send|share|provide|submit)\b.{0,40}\b(?:bank account|account number|ifsc|upi id)\b"
]


WARNING_CONTEXT = [
    r"\bdo not\b.{0,30}\b(?:pay|send|share|transfer)\b",
    r"\bnever\b.{0,30}\b(?:pay|send|share|transfer)\b",
    r"\bavoid\b.{0,30}\b(?:paying|sending|sharing)\b",
    r"\b(?:beware|warning|scam alert|fraud alert)\b"
]


def _contains_warning_context(content):
    """Check whether the message appears to warn against scam activity."""

    return any(
        re.search(pattern, content)
        for pattern in WARNING_CONTEXT
    )


def _matched_patterns(content, patterns):
    """Return matching regular-expression patterns."""

    return [
        pattern
        for pattern in patterns
        if re.search(pattern, content)
    ]


def detect_job_scam(text):
    """Analyze job descriptions for common scam indicators."""

    if not isinstance(text, str) or not text.strip():
        return {
            "valid": False,
            "risk_score": 0,
            "risk_level": "Unknown",
            "reasons": ["Please enter job description text."]
        }

    if len(text) > 20000:
        return {
            "valid": False,
            "risk_score": 0,
            "risk_level": "Unknown",
            "reasons": ["Job description is too long to analyze."]
        }

    content = re.sub(r"\s+", " ", text.lower()).strip()

    score = 0
    reasons = []

    warning_context = _contains_warning_context(content)

    # 1. Detect suspicious job-related phrases.
    # Low-confidence phrases do not independently establish fraud.
    low_confidence_phrases = {
        "work from home",
        "no experience required",
        "immediate joining",
        "limited vacancies"
    }

    matched_phrases = []

    for phrase, points in SCAM_PHRASES.items():

        if phrase not in content:
            continue

        if warning_context:
            continue

        if phrase in low_confidence_phrases:
            continue

        matched_phrases.append((phrase, points))

    if matched_phrases:
        phrase_score = sum(
            points for _, points in matched_phrases
        )

        score += min(50, phrase_score)

        for phrase, _ in matched_phrases:
            reasons.append(
                f"Suspicious job-related phrase detected: '{phrase}'."
            )

    # 2. Detect suspicious payment requests.
    # Count this as one evidence group to avoid duplicate scoring.
    fee_matches = _matched_patterns(content, FEE_PATTERNS)

    if fee_matches and not warning_context:
        score += 25

        reasons.append(
            "Job offer contains possible advance fee or payment demands."
        )

    # 3. Detect potentially unrealistic salary claims.
    salary_matches = _matched_patterns(
        content,
        SALARY_PATTERNS
    )

    if salary_matches and not warning_context:
        score += 20

        reasons.append(
            "Job offer contains potentially unrealistic salary promises."
        )

    # 4. Detect sensitive personal or financial information requests.
    sensitive_matches = _matched_patterns(
        content,
        SENSITIVE_PATTERNS
    )

    if sensitive_matches and not warning_context:
        score += 35

        reasons.append(
            "Job offer requests sensitive personal or financial information."
        )

    # 5. Detect communication restricted to unofficial channels.
    if not warning_context:
        if (
            "whatsapp only" in content
            or "telegram only" in content
        ):
            score += 15

            reasons.append(
                "Recruitment communication appears restricted to "
                "private messaging platforms."
            )

    score = min(score, 100)

    if score >= 60:
        level = "High"
    elif score >= 30:
        level = "Medium"
    else:
        level = "Low"

    if not reasons:
        reasons.append(
            "No major job scam indicators were detected."
        )

    return {
        "valid": True,
        "risk_score": score,
        "risk_level": level,
        "reasons": reasons
    }
