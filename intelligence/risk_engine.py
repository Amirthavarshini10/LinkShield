
def calculate_risk(scan_result):
    """
    Calculate and classify the risk score.

    Scores:
    0–29   : Low
    30–59  : Medium
    60–100 : High
    """

    if not isinstance(scan_result, dict):
        raise TypeError("Scan result must be a dictionary.")

    if not scan_result.get("valid", True):
        return {
            "score": 0,
            "level": "Unknown",
            "recommendation": "Unable to analyze the submitted content."
        }

    score = scan_result.get("risk_score", 0)

    if not isinstance(score, (int, float)) or isinstance(score, bool):
        raise ValueError("Risk score must be a number.")

    score = max(0, min(100, int(score)))

    if score >= 60:
        level = "High"
        recommendation = (
            "Avoid interacting with this content. "
            "Do not share personal or financial information."
        )

    elif score >= 30:
        level = "Medium"
        recommendation = (
            "Proceed with caution. Verify the source "
            "before clicking links or sharing information."
        )

    else:
        level = "Low"
        recommendation = (
            "No major suspicious patterns were detected. "
            "However, this does not guarantee that the content is safe."
        )

    return {
        "score": score,
        "level": level,
        "recommendation": recommendation
    }
