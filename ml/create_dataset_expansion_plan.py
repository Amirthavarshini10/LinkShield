
from collections import Counter

from ml.train_model import load_dataset


TARGET_SCAM_MATCHES = 100
TARGET_LEGITIMATE_MATCHES = 100

CATEGORIES = {
    "Phishing / Account Security": [
        "otp", "password", "verify",
        "verification", "account blocked",
        "account suspended", "login",
        "bank account", "pin", "credential",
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
        "http", "https", "redirect",
        "short link", "bit.ly", "tinyurl",
        "download"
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

    class_counts = Counter(
        label for _, label in records
    )

    print("=" * 110)
    print("LINKSHIELD - DATASET EXPANSION PLANNER")
    print("=" * 110)

    print("Total records:", len(records))
    print("Scam records:", class_counts["scam"])
    print("Legitimate records:", class_counts["legitimate"])

    print("\nCURRENT CLASS RATIO")

    ratio = (
        class_counts["legitimate"] /
        max(class_counts["scam"], 1)
    )

    print(f"Legitimate-to-scam ratio: {ratio:.2f}:1")

    print("\nCATEGORY EXPANSION PLAN")
    print("-" * 110)

    print(
        f"{'Category':35}"
        f"{'Scam now':12}"
        f"{'Scam gap':12}"
        f"{'Legit now':13}"
        f"{'Legit gap':13}"
    )

    print("-" * 110)

    total_scam_gap = 0
    total_legitimate_gap = 0

    for category, keywords in CATEGORIES.items():

        counts = Counter()

        for text, label in records:

            text_lower = text.lower()

            if any(
                keyword in text_lower
                for keyword in keywords
            ):

                counts[label] += 1

        scam_gap = max(
            0,
            TARGET_SCAM_MATCHES - counts["scam"]
        )

        legitimate_gap = max(
            0,
            TARGET_LEGITIMATE_MATCHES - counts["legitimate"]
        )

        total_scam_gap += scam_gap
        total_legitimate_gap += legitimate_gap

        print(
            f"{category:35}"
            f"{counts['scam']:12}"
            f"{scam_gap:12}"
            f"{counts['legitimate']:13}"
            f"{legitimate_gap:13}"
        )

    print("\nEXPANSION SUMMARY")
    print("-" * 110)

    print("Target scam matches per category:", TARGET_SCAM_MATCHES)

    print(
        "Target legitimate matches per category:",
        TARGET_LEGITIMATE_MATCHES
    )

    print(
        "Sum of category scam gaps:",
        total_scam_gap
    )

    print(
        "Sum of category legitimate gaps:",
        total_legitimate_gap
    )

    print("\nRECOMMENDED COLLECTION PRIORITIES")
    print("-" * 110)

    priorities = []

    for category, keywords in CATEGORIES.items():

        scam_count = sum(
            1
            for text, label in records
            if label == "scam"
            and any(k in text.lower() for k in keywords)
        )

        gap = max(0, TARGET_SCAM_MATCHES - scam_count)

        priorities.append((gap, category, scam_count))

    priorities.sort(reverse=True)

    for rank, (gap, category, current) in enumerate(
        priorities, start=1
    ):

        print(
            f"{rank}. {category}: "
            f"{current} current matches, "
            f"{gap} additional matches to reach the planning target"
        )

    print("\nIMPORTANT:")
    print("These are keyword-match counts, not verified category labels.")
    print("One message may contribute to multiple categories.")
    print("The summed gaps are not a count of unique messages required.")
    print("Review every newly collected example and its source.")
    print("Do not add generated examples as if they were verified real-world data.")

    print("\nDataset modified: NO")
    print("Production model modified: NO")
    print("Model JSON modified: NO")
    print("Database modified: NO")


if __name__ == "__main__":
    main()
