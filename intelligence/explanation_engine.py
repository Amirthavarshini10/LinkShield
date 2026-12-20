
def generate_explanation(scan_result):
    """Generate a readable explanation of detection results."""

    if not isinstance(scan_result, dict):
        return {
            "summary": "Unable to explain the scan result.",
            "details": []
        }

    if not scan_result.get("valid", True):
        return {
            "summary": "The submitted content could not be analyzed.",
            "details": scan_result.get("reasons", [])
        }

    score = scan_result.get("risk_score", 0)
    level = scan_result.get("risk_level", "Unknown")
    reasons = scan_result.get("reasons", [])

    if level == "High":
        summary = (
            f"The analysis identified several warning signs. "
            f"The content received a risk score of {score}/100."
        )

    elif level == "Medium":
        summary = (
            f"The analysis identified some suspicious patterns. "
            f"The content received a risk score of {score}/100."
        )

    else:
        summary = (
            f"No major suspicious patterns were identified. "
            f"The content received a risk score of {score}/100. "
            f"This does not prove that it is safe."
        )

    if not reasons:
        reasons = ["No additional explanation is available."]

    return {
        "summary": summary,
        "details": reasons
    }
