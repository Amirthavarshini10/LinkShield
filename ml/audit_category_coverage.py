
from collections import Counter

from ml.train_model import load_dataset


CATEGORIES = {
    "Phishing / Account Security": [
        "otp", "password", "verify", "verification",
        "account blocked", "account suspended",
        "login", "bank account", "pin", "credential",
        "security alert", "unauthorized"
    ],
    "Fake Job / Recruitment": [
        "job offer", "job vacancy", "recruitment",
        "interview", "internship", "work from home",
        "salary", "registration fee", "placement",
        "hiring", "employment", "job application"
    ],
    "Fake Shopping / E-commerce": [
        "shopping", "discount", "order", "parcel",
        "delivery", "refund", "cash on delivery",
        "voucher", "gift card", "free gift",
        "purchase", "online store"
    ],
    "Financial / Payment Scams": [
        "pay", "payment", "fee", "bank", "upi",
        "money", "cash", "transfer", "refund",
        "prize", "reward", "lottery", "claim",
        "receive", "transaction"
    ],
    "Malicious Links / URL Scams": [
        "click", "link", "website", "url",
        "http", "https", "redirect", "short link",
        "bit.ly", "tinyurl", "download"
    ],
    "Delivery / Courier Scams": [
        "courier", "delivery", "parcel",
        "shipment", "tracking", "dispatch",
        "customs fee", "package", "consignment"
    ],
    "QR Code Threats": [
        "qr code", "scan qr", "scan this code",
        "scan to pay", "qr payment", "scan code"
    ]
}


def normalize_label(label):
    label = str(label).strip().lower()

    if label in {"scam", "spam", "fraud", "1"}:
        return "scam"

    if label in {"legitimate", "ham", "genuine", "0"}:
        return "legitimate"

    raise ValueError(f"Unknown label: {label}")


def main():

    texts, labels = load_dataset()

    if len(texts) != len(labels):
        raise ValueError("Text and label counts do not match.")

    records = [
        (str(text).strip(), normalize_label(label))
        for text, label in zip(texts, labels)
        if str(text).strip()
    ]

    print("=" * 100)
    print("LINKSHIELD - CATEGORY COVERAGE AUDIT")
    print("=" * 100)

    print("Total records:", len(records))

    class_counts = Counter(label for _, label in records)

    print("\nCLASS DISTRIBUTION")

    for label in ["scam", "legitimate"]:
        print(f"{label.capitalize():15}: {class_counts[label]}")

    print("\nCATEGORY COVERAGE")
    print("-" * 100)

    print(
        f"{'Category':35}"
        f"{'Scam':10}"
        f"{'Legitimate':14}"
        f"{'Total':10}"
        f"{'Scam %':12}"
    )

    print("-" * 100)

    for category, keywords in CATEGORIES.items():

        counts = Counter()

        for text, label in records:

            text_lower = text.lower()

            if any(keyword in text_lower for keyword in keywords):
                counts[label] += 1

        total = counts["scam"] + counts["legitimate"]

        scam_percentage = (
            counts["scam"] / class_counts["scam"] * 100
            if class_counts["scam"] else 0
        )

        print(
            f"{category:35}"
            f"{counts['scam']:10}"
            f"{counts['legitimate']:14}"
            f"{total:10}"
            f"{scam_percentage:10.2f}%"
        )

    print("\nSCAM CATEGORY COVERAGE SUMMARY")
    print("-" * 100)

    for category, keywords in CATEGORIES.items():

        matched = sum(
            1
            for text, label in records
            if label == "scam"
            and any(k in text.lower() for k in keywords)
        )

        percentage = (
            matched / class_counts["scam"] * 100
            if class_counts["scam"] else 0
        )

        if matched == 0:
            status = "NO MATCHES"
        elif percentage < 5:
            status = "LOW KEYWORD COVERAGE"
        else:
            status = "KEYWORD COVERAGE PRESENT"

        print(
            f"{category:35} "
            f"{matched:5} messages | "
            f"{percentage:6.2f}% | {status}"
        )

    print("\nIMPORTANT:")
    print("Categories use keyword matching, not verified annotations.")
    print("A message can match multiple categories.")
    print("A zero match does not prove that a category is absent.")
    print("\nDataset modified: NO")
    print("Production model modified: NO")
    print("Database modified: NO")


if __name__ == "__main__":
    main()
