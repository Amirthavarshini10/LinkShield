
import csv
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

OUTPUT_FILE = BASE_DIR / "manual_fraud_examples.csv"

FIELDS = [
    "text",
    "label",
    "category",
    "scenario",
    "source",
    "review_status",
]

EXAMPLES = [
    # UPI AND PAYMENT FRAUD
    (
        "Your UPI account will be blocked today. "
        "Share your OTP immediately to reactivate it.",
        "scam",
        "UPI & Payment Fraud",
        "Fake UPI account blocking",
    ),
    (
        "Congratulations! You received a cashback reward. "
        "Enter your UPI PIN to receive the money.",
        "scam",
        "UPI & Payment Fraud",
        "Fraudulent cashback request",
    ),
    (
        "I have sent the payment through UPI. "
        "Please check your bank statement.",
        "legitimate",
        "UPI & Payment Fraud",
        "Normal payment communication",
    ),
    (
        "Your UPI transaction was successful. "
        "The amount has been debited from your account.",
        "legitimate",
        "UPI & Payment Fraud",
        "Normal transaction notification",
    ),

    # OTP AND CREDENTIAL THEFT
    (
        "Your bank account will be suspended. "
        "Send your OTP and password to verify your identity.",
        "scam",
        "Credential Theft",
        "OTP and password theft",
    ),
    (
        "A support executive will never ask you to share "
        "your OTP, PIN or password.",
        "legitimate",
        "Credential Theft",
        "Security awareness notification",
    ),

    # BANKING FRAUD
    (
        "Your KYC has expired. Click this unofficial link "
        "and enter your card details to avoid account closure.",
        "scam",
        "Banking Fraud",
        "Fake KYC verification",
    ),
    (
        "Your monthly account statement is now available "
        "through the official bank application.",
        "legitimate",
        "Banking Fraud",
        "Normal banking notification",
    ),

    # FAKE JOB AND INTERNSHIP
    (
        "Congratulations! You are selected for a work from home "
        "job. Pay a registration fee to confirm your position.",
        "scam",
        "Fake Job Scams",
        "Advance fee recruitment fraud",
    ),
    (
        "We guarantee a software developer job with a salary "
        "of 50000 per month. Pay for mandatory document verification.",
        "scam",
        "Fake Job Scams",
        "Fake job with upfront payment",
    ),
    (
        "Applications are open for our software development "
        "internship. Submit your resume through the official "
        "company careers page.",
        "legitimate",
        "Fake Job Scams",
        "Normal internship announcement",
    ),
    (
        "Your interview for the junior developer position "
        "is scheduled for Monday at 10 AM.",
        "legitimate",
        "Fake Job Scams",
        "Normal interview notification",
    ),

    # FAKE SHOPPING AND REFUND
    (
        "Your shopping order is eligible for a refund. "
        "Share your card number, CVV and OTP to receive it.",
        "scam",
        "Fake Shopping Scams",
        "Fake refund information theft",
    ),
    (
        "Your order has been shipped. Track its delivery "
        "using the official shopping application.",
        "legitimate",
        "Fake Shopping Scams",
        "Normal order notification",
    ),

    # PHISHING
    (
        "Unusual login detected. Verify your account immediately "
        "using this shortened link or your account will be deleted.",
        "scam",
        "Phishing",
        "Fake account verification",
    ),
    (
        "A new login was detected on your account. "
        "If this was not you, open the official application "
        "and review your security settings.",
        "legitimate",
        "Phishing",
        "Normal security notification",
    ),

    # LOAN AND INVESTMENT
    (
        "Instant loan approved without documents. "
        "Pay a processing fee to receive your loan immediately.",
        "scam",
        "Loan Scams",
        "Advance fee loan fraud",
    ),
    (
        "Your loan application has been received. "
        "Check its status through the lender's official website.",
        "legitimate",
        "Loan Scams",
        "Normal loan application update",
    ),

    # DELIVERY FRAUD
    (
        "Your parcel is on hold. Pay a small redelivery fee "
        "through this suspicious link to release it.",
        "scam",
        "Delivery Scams",
        "Fake parcel delivery payment",
    ),
    (
        "Your parcel has been dispatched and is expected "
        "to arrive tomorrow.",
        "legitimate",
        "Delivery Scams",
        "Normal delivery update",
    ),
]


def main():
    print("=" * 70)
    print("LINKSHIELD MANUAL FRAUD DATASET")
    print("=" * 70)

    if OUTPUT_FILE.exists():
        print("[STOPPED] File already exists.")
        print("No existing examples were overwritten.")
        return

    with OUTPUT_FILE.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as file:
        writer = csv.writer(file)
        writer.writerow(FIELDS)

        for text, label, category, scenario in EXAMPLES:
            writer.writerow([
                text,
                label,
                category,
                scenario,
                "Manually written",
                "pending_review",
            ])

    scam_count = sum(
        example[1] == "scam" for example in EXAMPLES
    )

    legitimate_count = sum(
        example[1] == "legitimate" for example in EXAMPLES
    )

    print(f"\nTotal examples: {len(EXAMPLES)}")
    print(f"Scam examples: {scam_count}")
    print(f"Legitimate examples: {legitimate_count}")
    print(f"Saved to: {OUTPUT_FILE}")

    print("\nAll examples marked pending_review.")
    print("Public datasets, models and database unchanged.")
    print("=" * 70)


if __name__ == "__main__":
    main()
