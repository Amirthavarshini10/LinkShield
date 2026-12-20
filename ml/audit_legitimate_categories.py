
import csv
import re
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "dataset.csv"


CATEGORIES = {
    "Phishing and account security": [
        (
            "Password changed notification",
            r"\bpassword\b.{0,40}\b(?:was changed|has been changed|changed successfully)\b"
        ),
        (
            "Blocked login notification",
            r"\b(?:login attempt|sign in attempt)\b.{0,50}\b(?:blocked|unsuccessful|incorrect password|failed)\b"
        ),
        (
            "Account statement notification",
            r"\b(?:account statement|monthly statement|bank statement)\b.{0,45}\b(?:available|generated|ready|download)\b"
        ),
        (
            "Official account security notification",
            r"\b(?:security alert|security notification|account alert)\b.{0,50}\b(?:official website|registered email|directly)\b"
        ),
        (
            "Successful password reset",
            r"\b(?:password reset|password change)\b.{0,50}\b(?:successfully|completed|confirmed)\b"
        ),
    ],

    "Fake job and recruitment": [
        (
            "Application received by recruitment team",
            r"\bapplication\b.{0,55}\b(?:received|recorded|forwarded|under review|being reviewed)\b.{0,55}\b(?:recruitment|selection|company|hr|hiring)\b"
        ),
        (
            "Scheduled interview notification",
            r"\b(?:interview|placement interview)\b.{0,60}\b(?:scheduled|confirmed|will be conducted|date|venue|schedule)\b"
        ),
        (
            "Placement cell announcement",
            r"\bplacement cell\b.{0,70}\b(?:shared|published|announced|confirmed|updated|released)\b"
        ),
        (
            "Recruitment process update",
            r"\b(?:recruitment team|recruitment department|selection committee)\b.{0,65}\b(?:updated|received|reviewed|forwarded|announced|confirmed)\b"
        ),
        (
            "Interview instructions",
            r"\b(?:interview instructions|interview details|interview venue|interview schedule|interview preparation)\b"
        ),
        (
            "Salary credited notification",
            r"\b(?:salary|monthly salary)\b.{0,40}\b(?:credited|deposited)\b.{0,35}\b(?:account|bank)\b"
        ),
        (
            "Campus recruitment event",
            r"\b(?:campus recruitment|recruitment drive|campus interview)\b.{0,60}\b(?:schedule|event|calendar|date|announced|confirmed)\b"
        ),
    ],

    "Fake shopping and e-commerce": [
        (
            "Order dispatched notification",
            r"\b(?:order|package)\b.{0,50}\b(?:dispatched|shipped)\b"
        ),
        (
            "Order invoice notification",
            r"\b(?:order invoice|purchase invoice|shopping payment receipt)\b.{0,50}\b(?:available|sent|registered email|download)\b"
        ),
        (
            "Purchase confirmation",
            r"\b(?:purchase|order)\b.{0,50}\b(?:confirmed|successful|placed successfully)\b"
        ),
        (
            "Shopping order tracking",
            r"\b(?:order|shipment)\b.{0,60}\b(?:tracking information|tracking details|official shopping app)\b"
        ),
        (
            "Shopping refund status",
            r"\b(?:shopping refund|product refund|purchase refund|order refund)\b.{0,50}\b(?:processed|completed|credited|initiated|successful)\b"
        ),
    ],

    "Financial and payment fraud": [
        (
            "Successful transaction notification",
            r"\b(?:transaction|payment|transfer)\b.{0,50}\b(?:successful|completed|processed|confirmed)\b"
        ),
        (
            "Salary credited notification",
            r"\b(?:salary|monthly salary)\b.{0,40}\b(?:credited|deposited)\b"
        ),
        (
            "Bill payment receipt",
            r"\b(?:bill payment|utility payment|fee payment)\b.{0,50}\b(?:receipt|successful|completed|confirmed)\b"
        ),
        (
            "Bank statement availability",
            r"\b(?:bank statement|account statement)\b.{0,50}\b(?:available|generated|ready)\b"
        ),
        (
            "Scholarship payment notification",
            r"\bscholarship\b.{0,50}\b(?:credited|disbursed|released|amount received)\b"
        ),
        (
            "Tax payment receipt",
            r"\b(?:tax payment|tax receipt)\b.{0,50}\b(?:receipt|successful|completed|confirmed)\b"
        ),
    ],

    "Malicious links and URLs": [
        (
            "Official website reference",
            r"\b(?:official website|official web portal)\b.{0,60}\b(?:timetable|course information|admission details|results|notice|information|details)\b"
        ),
        (
            "Official student or college portal",
            r"\b(?:student portal|college portal|official portal)\b.{0,60}\b(?:examination results|timetable|admission details|course information|academic results)\b"
        ),
        (
            "Official website access instruction",
            r"\b(?:visit|open|check)\b.{0,25}\b(?:the )?official website\b"
        ),
    ],

    "Delivery and courier fraud": [
        (
            "Parcel delivery status",
            r"\b(?:parcel|package)\b.{0,60}\b(?:reached|delivered|scheduled for delivery|delivery centre|delivery hub)\b"
        ),
        (
            "Shipment delay notification",
            r"\bshipment\b.{0,60}\b(?:delayed|revised delivery date|weather conditions)\b"
        ),
        (
            "Delivery attempt notification",
            r"\bdelivery partner\b.{0,70}\b(?:attempted delivery|new attempt|scheduled)\b"
        ),
        (
            "Courier delivery preference",
            r"\bcourier service\b.{0,60}\b(?:delivery preference|next business day|recorded)\b"
        ),
        (
            "Order dispatch notification",
            r"\b(?:order|package)\b.{0,50}\b(?:dispatched|shipped)\b"
        ),
    ],

    "QR code threats": [
        (
            "Routine QR code information",
            r"\bqr code\b.{0,50}\b(?:menu|event registration|attendance|check in|information)\b"
        ),
    ],
}


def load_dataset():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(DATASET_PATH)

    records = []

    with DATASET_PATH.open(
        "r", encoding="utf-8-sig", newline=""
    ) as file:
        first_line = file.readline()
        file.seek(0)

        delimiter = "\t" if "\t" in first_line else ","
        reader = csv.DictReader(file, delimiter=delimiter)

        if not reader.fieldnames:
            raise ValueError("Dataset header is missing.")

        reader.fieldnames = [
            name.strip() for name in reader.fieldnames
        ]

        if not {"text", "label"}.issubset(reader.fieldnames):
            raise ValueError(
                "Dataset must contain text and label columns."
            )

        for row_number, row in enumerate(reader, start=2):
            text = (row.get("text") or "").strip()
            label = (row.get("label") or "").strip().lower()

            if text and label in {"scam", "legitimate"}:
                records.append({
                    "record": row_number - 1,
                    "text": text,
                    "label": label
                })

    return records


def find_matches(text, rules):
    normalized = re.sub(r"\s+", " ", text.lower())
    matches = []

    for rule_name, pattern in rules:
        if re.search(pattern, normalized, flags=re.IGNORECASE):
            matches.append(rule_name)

    return matches


def run_audit():
    records = load_dataset()

    legitimate_records = [
        item for item in records
        if item["label"] == "legitimate"
    ]

    print("=" * 90)
    print("LINKSHIELD - REFINED LEGITIMATE CATEGORY AUDIT")
    print("=" * 90)
    print(f"Total dataset records: {len(records)}")
    print(f"Legitimate messages: {len(legitimate_records)}")

    results = {}

    for category, rules in CATEGORIES.items():
        matches = []

        for record in legitimate_records:
            found = find_matches(record["text"], rules)

            if found:
                matches.append({
                    **record,
                    "matched_keywords": found
                })

        results[category] = matches

        print("\n" + "-" * 90)
        print(category.upper())
        print("-" * 90)
        print(
            f"Context-matched legitimate messages: {len(matches)}"
        )

        for item in matches[:10]:
            print(f"\nRecord {item['record']}: {item['text']}")
            print("Matched rules: " + "; ".join(
                item["matched_keywords"]
            ))

        if not matches:
            print("No contextual matches found.")

    print("\n" + "=" * 90)
    print("LEGITIMATE CATEGORY SUMMARY")
    print("=" * 90)

    for category, matches in results.items():
        print(f"{category}: {len(matches)}")

    print("\nIMPORTANT:")
    print("- Matching uses contextual regular-expression rules.")
    print("- Categories overlap; one message can match several.")
    print("- A match is a review candidate, not a verified label.")
    print("- Ordinary email instructions are not URL examples.")
    print("- No dataset, model or database files were modified.")

    return results


if __name__ == "__main__":
    run_audit()
