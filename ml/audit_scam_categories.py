
import csv
import os
import re
from collections import Counter, defaultdict

# ==========================================================
# LINKSHIELD - ADVANCED MULTI-LABEL SCAM CATEGORY AUDIT
# ==========================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATASET_PATH = os.path.join(BASE_DIR, "ml", "dataset.csv")

REPORT_PATH = os.path.join(
    BASE_DIR, "ml", "category_audit_report.csv"
)

UNCATEGORIZED_PATH = os.path.join(
    BASE_DIR, "ml", "uncategorized_scams.csv"
)

VALID_LABELS = {"scam", "legitimate"}


# ==========================================================
# FINAL SCAM CATEGORY TAXONOMY
# ==========================================================

CATEGORIES = {

    "Phishing": [
        "verify your account",
        "verify account",
        "account verification",
        "confirm your identity",
        "security alert",
        "account suspended",
        "account blocked",
        "unofficial website",
        "lookalike website",
        "fake login",
        "login credentials",
        "update your account",
        "enter your credentials",
        "security verification",
        "security verification has expired"
    ],

    "Credential Theft": [
        "password",
        "confidential password",
        "banking login",
        "banking credentials",
        "login details",
        "atm pin",
        "card pin",
        "card cvv",
        "cvv",
        "upi pin",
        "otp",
        "secret code",
        "recovery code",
        "verification code",
        "seed phrase",
        "reveal the code",
        "share the code",
        "share your screen",
        "banking login"
    ],

    "Banking Fraud": [
        "bank account",
        "bank representative",
        "bank security team",
        "bank fraud team",
        "bank details",
        "bank balance",
        "bank transaction",
        "account blocked",
        "account closure",
        "account compromised",
        "unknown transaction",
        "transfer funds to this new account",
        "temporary account",
        "bank refund",
        "online banking",
        "bank has detected fraud"
    ],

    "UPI & Payment Fraud": [
        "upi payment",
        "upi pin",
        "upi account",
        "upi id",
        "personal upi",
        "receive money",
        "collect request",
        "approve the collect request",
        "pending payment",
        "payment verification",
        "payment failed",
        "transfer money",
        "payment confirmation",
        "send money",
        "transfer the amount",
        "personal account"
    ],

    "Lottery & Prize Scams": [
        "lottery",
        "lottery winnings",
        "lottery ticket",
        "cash prize",
        "cash reward",
        "lucky winner",
        "lucky draw",
        "prize draw",
        "winning amount",
        "guaranteed prize",
        "claim your reward",
        "selected for a prize",
        "won a special reward",
        "prize money",
        "unexpected inheritance",
        "inheritance payment"
    ],

    "Advance Fee Scams": [
        "processing fee",
        "processing charges",
        "registration fee",
        "registration charges",
        "verification fee",
        "advance fee",
        "advance payment",
        "release fee",
        "release charge",
        "joining amount",
        "joining fee",
        "joining deposit",
        "selection fee",
        "booking charge",
        "refundable fee",
        "refundable deposit",
        "security deposit",
        "security deposit to reserve",
        "activation fee",
        "activation charge",
        "delivery insurance payment",
        "interview deposit",
        "confirmation charge",
        "background verification charge",
        "document clearance fee",
        "file activation fee",
        "pay a small amount",
        "transfer the verification amount",
        "advance insurance fee",
        "seat blocking amount",
        "employer's security deposit"
    ],

    "Fake Job Scams": [
        "job offer",
        "government job",
        "overseas job",
        "work from home",
        "part time job",
        "remote job",
        "international company",
        "hiring immediately",
        "job registration",
        "job placement",
        "placement charge",
        "placement is confirmed",
        "employment offer",
        "salary is ready",
        "guaranteed job",
        "job application",
        "appointment letter",
        "offer letter",
        "interview result",
        "interview confirmation",
        "employee account",
        "employment opportunity"
    ],

    "Scholarship Scams": [
        "scholarship approval",
        "scholarship approved",
        "scholarship amount",
        "scholarship application",
        "student scholarship",
        "education grant",
        "student grant",
        "scholarship fee",
        "scholarship processing charge",
        "approved grant"
    ],

    "Loan Scams": [
        "instant loan",
        "loan approval",
        "loan approved",
        "loan processing",
        "advance approval",
        "personal loan",
        "guaranteed loan",
        "loan offer",
        "loan amount",
        "loan release",
        "approved loan",
        "loan is approved"
    ],

    "Investment Scams": [
        "investment return",
        "guaranteed returns",
        "guaranteed investment",
        "fixed daily income",
        "double your money",
        "earn easy money",
        "deposit funds",
        "invest money",
        "daily profit",
        "high returns",
        "investment opportunity",
        "ten times the profit",
        "unlimited money daily",
        "guaranteed scheme",
        "investment profit"
    ],

    "Fake Shopping Scams": [
        "online shopping",
        "flash sale",
        "limited time offer",
        "exclusive deal",
        "cheap products",
        "shopping offer",
        "discount offer",
        "order now",
        "shopping voucher",
        "shopping coupon",
        "free shopping voucher",
        "shopping coupon",
        "free laptop",
        "free upgrade"
    ],

    "Refund & Tax Scams": [
        "tax refund",
        "refund processing",
        "refund is waiting",
        "subscription refund",
        "debit card refund",
        "credit card refund",
        "insurance claim",
        "claim is approved",
        "refund amount",
        "pending refund",
        "tax department",
        "refund release",
        "annual fee refund",
        "unexpected refund",
        "bank refund",
        "refund is ready"
    ],

    "Gift & Giveaway Scams": [
        "free gift",
        "free smartphone",
        "free laptop",
        "free vacation",
        "free holiday",
        "free upgrade",
        "gift voucher",
        "free reward",
        "giveaway",
        "free package",
        "claim your gift",
        "free mobile",
        "vacation package",
        "special bonus",
        "shopping voucher",
        "exclusive shopping voucher"
    ],

    "Delivery Scams": [
        "delivery failed",
        "delivery delayed",
        "courier",
        "parcel",
        "package delivery",
        "shipment",
        "customs fee",
        "delivery charge",
        "delivery activation",
        "redelivery",
        "tracking number",
        "delivery pending",
        "address confirmation",
        "package is delayed",
        "delivery will be cancelled",
        "delivery insurance"
    ],

    "SIM & Telecom Scams": [
        "sim card",
        "sim deactivated",
        "sim deactivation",
        "mobile number",
        "mobile connection",
        "telecom verification",
        "mobile service",
        "connection disconnected",
        "phone number verification",
        "sim will be permanently disabled",
        "verification code to our agent"
    ],

    "Government Impersonation": [
        "government job",
        "government scheme",
        "government officer",
        "official notice",
        "government approval",
        "government grant",
        "official verification",
        "lookalike government website",
        "government vacancy",
        "government website"
    ],

    "Threat & Urgency Scams": [
        "urgent action",
        "immediately",
        "account will be closed",
        "account closure",
        "legal action",
        "avoid legal action",
        "disconnected",
        "deactivated",
        "frozen",
        "suspended",
        "blocked",
        "today",
        "immediate verification",
        "permanently disabled",
        "avoid arrest",
        "no payment means cancellation",
        "unless you pay",
        "unless you verify",
        "urgent security issue",
        "fraud team is calling"
    ],

    "Identity Theft": [
        "identity documents",
        "personal information",
        "personal details",
        "personal documents",
        "identity proof",
        "identity verification",
        "send your documents",
        "aadhaar",
        "passport details",
        "date of birth",
        "confidential information",
        "banking details",
        "account details",
        "card information",
        "card details",
        "card number"
    ],

    "Wallet & Transaction Fraud": [
        "digital wallet",
        "frozen digital wallet",
        "wallet balance",
        "safe account",
        "transfer your balance",
        "unknown transaction",
        "suspicious transaction",
        "wallet verification",
        "unlock your wallet",
        "transaction detected",
        "mobile wallet",
        "wallet reward",
        "wallet has received a reward",
        "withdraw it through this link"
    ],

    "Malicious Links & QR Threats": [
        "http://",
        "https://",
        "bit.ly",
        "tinyurl",
        "click this link",
        "unknown link",
        "unofficial website",
        "lookalike website",
        "malicious link",
        "scan qr",
        "qr code",
        "scan this code",
        "qr payment",
        "through this link",
        "using this link",
        "payment link"
    ],

    "Cryptocurrency Scams": [
        "crypto wallet",
        "cryptocurrency",
        "seed phrase",
        "crypto investment",
        "crypto recovery",
        "wallet recovery expert",
        "digital currency",
        "crypto exchange",
        "crypto account",
        "recover your crypto"
    ],

    "Utility Impersonation": [
        "electricity service",
        "electricity connection",
        "electricity bill",
        "power supply",
        "utility service",
        "service will stop",
        "connection will be disconnected",
        "electricity disconnection",
        "unpaid utility bill",
        "utility payment"
    ],

    "Law Enforcement Impersonation": [
        "police have issued",
        "police case",
        "case against your account",
        "avoid arrest",
        "police officer",
        "arrest warrant",
        "court action",
        "pay the fine",
        "legal fine",
        "officer's temporary account",
        "law enforcement",
        "traffic fine",
        "unpaid traffic fine"
    ],

    "Education Admission Scams": [
        "college admission",
        "university admission",
        "admission confirmed",
        "admission fee",
        "seat blocking",
        "seat blocking amount",
        "admission confirmation",
        "university seat",
        "college seat",
        "education admission"
    ],

    "Recovery Scams": [
        "recover your lost money",
        "recovery charge",
        "money recovery",
        "fund recovery",
        "recover your money",
        "lost money",
        "recovery expert",
        "recovery service",
        "recovery fee"
    ],

    "Remote Access & Screen Sharing Fraud": [
        "share your screen",
        "screen sharing",
        "remote access",
        "remote control",
        "approve the collect request",
        "follow our agent's instructions",
        "disable security alerts",
        "install remote access",
        "access your device"
    ],

    "Credit Card Reward Fraud": [
        "credit card reward",
        "reward points",
        "reward points are expiring",
        "card reward is expiring",
        "redeem your reward",
        "redeem reward points",
        "credit card points",
        "share your cvv",
        "enter your cvv",
        "card pin for validation"
    ]
}


# ==========================================================
# DATASET LOADING
# ==========================================================

def load_dataset():

    if not os.path.exists(DATASET_PATH):
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}"
        )

    with open(
        DATASET_PATH,
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        sample = file.read(4096)
        file.seek(0)

        if not sample.strip():
            raise ValueError("Dataset is empty.")

        first_line = sample.splitlines()[0]

        delimiter = (
            "\t"
            if first_line.count("\t") > first_line.count(",")
            else ","
        )

        reader = csv.DictReader(
            file,
            delimiter=delimiter
        )

        if not reader.fieldnames:
            raise ValueError("Dataset headers are missing.")

        reader.fieldnames = [
            name.strip().lower()
            for name in reader.fieldnames
        ]

        required = {"text", "label"}

        missing = required - set(reader.fieldnames)

        if missing:
            raise ValueError(
                f"Missing columns: {missing}. "
                f"Available: {reader.fieldnames}"
            )

        rows = list(reader)

    print("\nDataset loaded successfully.")
    print(
        "Detected delimiter:",
        "TAB" if delimiter == "\t" else "COMMA"
    )
    print(f"Total records: {len(rows)}")

    return rows


# ==========================================================
# KEYWORD MATCHING
# ==========================================================

def find_matches(text, keywords):

    normalized_text = " ".join(text.lower().split())

    matches = []

    for keyword in keywords:

        keyword = keyword.lower().strip()

        pattern = (
            r"(?<![a-z0-9])"
            + re.escape(keyword)
            + r"(?![a-z0-9])"
        )

        if re.search(pattern, normalized_text):
            matches.append(keyword)

    return matches


# ==========================================================
# DATASET AUDIT
# ==========================================================

def audit_scam_categories(rows):

    category_counts = Counter()
    category_samples = defaultdict(list)

    label_counts = Counter()

    duplicate_messages = defaultdict(list)

    missing_text = []
    missing_labels = []
    invalid_labels = []

    uncategorized = []

    valid_records = 0

    for row_number, row in enumerate(rows, start=2):

        text = (row.get("text") or "").strip()

        label = (row.get("label") or "").strip().lower()

        if not text:
            missing_text.append(row_number)
            continue

        if not label:
            missing_labels.append(row_number)
            continue

        if label not in VALID_LABELS:
            invalid_labels.append((row_number, label))
            continue

        valid_records += 1
        label_counts[label] += 1

        normalized = " ".join(text.lower().split())

        duplicate_messages[normalized].append(row_number)

        if label != "scam":
            continue

        matched_categories = []

        for category, keywords in CATEGORIES.items():

            matches = find_matches(text, keywords)

            if matches:

                matched_categories.append(category)

                category_counts[category] += 1

                category_samples[category].append({
                    "row": row_number,
                    "text": text,
                    "keywords": matches
                })

        if not matched_categories:

            uncategorized.append({
                "row": row_number,
                "text": text
            })

    duplicates = {
        message: indexes
        for message, indexes in duplicate_messages.items()
        if len(indexes) > 1
    }

    return {
        "total": len(rows),
        "valid": valid_records,
        "labels": label_counts,
        "category_counts": category_counts,
        "category_samples": category_samples,
        "uncategorized": uncategorized,
        "duplicates": duplicates,
        "missing_text": missing_text,
        "missing_labels": missing_labels,
        "invalid_labels": invalid_labels
    }


# ==========================================================
# DISPLAY AUDIT REPORT
# ==========================================================

def display_report(report):

    print("\n" + "=" * 80)
    print("             LINKSHIELD ADVANCED SCAM CATEGORY AUDIT")
    print("=" * 80)

    print(f"\nTotal records       : {report['total']}")
    print(f"Valid records       : {report['valid']}")

    print("\nLABEL DISTRIBUTION")
    print("-" * 80)

    print(
        f"Scam messages       : "
        f"{report['labels'].get('scam', 0)}"
    )

    print(
        f"Legitimate messages : "
        f"{report['labels'].get('legitimate', 0)}"
    )

    print("\nMULTI-LABEL CATEGORY DISTRIBUTION")
    print("-" * 80)

    for category in CATEGORIES:

        count = report["category_counts"].get(category, 0)

        status = "FOUND" if count else "NOT FOUND"

        print(f"{category:<43} {count:<8} {status}")

    total_matches = sum(report["category_counts"].values())

    print("-" * 80)

    print(f"Total category matches: {total_matches}")

    print("\nDATA QUALITY")
    print("-" * 80)

    print(f"Uncategorized scams : {len(report['uncategorized'])}")
    print(f"Duplicate groups    : {len(report['duplicates'])}")
    print(f"Missing text        : {len(report['missing_text'])}")
    print(f"Missing labels      : {len(report['missing_labels'])}")
    print(f"Invalid labels      : {len(report['invalid_labels'])}")

    print("\nNOTE:")
    print("One scam message can match multiple categories.")
    print("Category counts are not mutually exclusive.")
    print("Keyword matches require human validation.")

    print("\n" + "=" * 80)


# ==========================================================
# EXPORT CATEGORY REPORT
# ==========================================================

def export_category_report(report):

    with open(
        REPORT_PATH,
        "w",
        encoding="utf-8",
        newline=""
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "Category",
            "Sample_Count",
            "Status",
            "Sample_Rows",
            "Matched_Keywords"
        ])

        for category in CATEGORIES:

            samples = report["category_samples"].get(
                category, []
            )

            count = len(samples)

            row_numbers = [
                str(item["row"])
                for item in samples
            ]

            keywords = sorted({
                keyword
                for item in samples
                for keyword in item["keywords"]
            })

            writer.writerow([
                category,
                count,
                "Available" if count else "Needs Data",
                ", ".join(row_numbers),
                ", ".join(keywords)
            ])

        writer.writerow([
            "Uncategorized Scams",
            len(report["uncategorized"]),
            "Needs Review",
            ", ".join(
                str(item["row"])
                for item in report["uncategorized"]
            ),
            ""
        ])

    print(f"\nCategory report saved: {REPORT_PATH}")


# ==========================================================
# EXPORT UNCATEGORIZED MESSAGES
# ==========================================================

def export_uncategorized(report):

    with open(
        UNCATEGORIZED_PATH,
        "w",
        encoding="utf-8",
        newline=""
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "Dataset_Row",
            "Message"
        ])

        for item in report["uncategorized"]:

            writer.writerow([
                item["row"],
                item["text"]
            ])

    print(
        f"Uncategorized messages saved: "
        f"{UNCATEGORIZED_PATH}"
    )


# ==========================================================
# MAIN
# ==========================================================

def main():

    print("\nStarting LinkShield Advanced Scam Audit...")

    try:

        rows = load_dataset()

        report = audit_scam_categories(rows)

        display_report(report)

        export_category_report(report)

        export_uncategorized(report)

        print("\nAudit completed successfully!")

    except Exception as error:

        print(f"\nAUDIT FAILED: {error}")


if __name__ == "__main__":
    main()
