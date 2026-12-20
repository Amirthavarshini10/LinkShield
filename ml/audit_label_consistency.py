
import re
from collections import Counter

from ml.train_model import load_dataset


SCAM_INDICATORS = [
    "otp",
    "password",
    "pin",
    "cvv",
    "recovery phrase",
    "seed phrase",
    "banking credentials",
    "card number",
    "expiry date",
    "verify your account",
    "account suspended",
    "account blocked",
    "claim your prize",
    "claim reward",
    "registration fee",
    "processing fee",
    "release charge",
    "send money",
    "transfer money",
    "personal upi",
    "unknown link",
    "unofficial page",
    "lookalike website",
    "security deposit",
    "joining deposit",
    "redelivery charge",
    "reveal the code",
    "share your screen",
    "temporary account",
    "urgent payment",
    "guaranteed return",
    "pay the advance",
    "avoid arrest",
    "remote support app",
    "recovery expert"
]

LEGITIMATE_INDICATORS = [
    "official portal",
    "official website",
    "scheduled maintenance",
    "department",
    "college",
    "university",
    "examination",
    "application",
    "internship",
    "project evaluation",
    "appointment",
    "for your records",
    "successfully completed",
    "payment acknowledgement",
    "fee receipt",
    "order invoice",
    "transaction confirmation"
]


def normalize_label(label):

    label = str(label).strip().lower()

    if label in {"scam", "spam", "fraud", "1"}:
        return "scam"

    if label in {"legitimate", "ham", "genuine", "0"}:
        return "legitimate"

    raise ValueError(f"Unknown label: {label}")


def phrase_matches(text, phrases):

    text = str(text).lower()

    matches = []

    for phrase in phrases:

        pattern = (
            r"(?<![a-z0-9])"
            + re.escape(phrase.lower())
            + r"(?![a-z0-9])"
        )

        if re.search(pattern, text):
            matches.append(phrase)

    return matches


def main():

    texts, labels = load_dataset()

    if len(texts) != len(labels):
        raise ValueError("Text and label counts do not match.")

    flagged = []

    label_counts = Counter()

    for index, (text, label) in enumerate(
        zip(texts, labels), start=1
    ):

        text = str(text).strip()

        if not text:
            continue

        label = normalize_label(label)

        label_counts[label] += 1

        scam_matches = phrase_matches(
            text, SCAM_INDICATORS
        )

        legitimate_matches = phrase_matches(
            text, LEGITIMATE_INDICATORS
        )

        reasons = []

        if label == "legitimate" and scam_matches:

            reasons.append(
                "Legitimate label contains scam-indicator phrases"
            )

        if label == "scam" and not scam_matches:

            reasons.append(
                "Scam message contains none of the listed scam phrases"
            )

        if (
            label == "scam"
            and legitimate_matches
        ):

            reasons.append(
                "Scam message also contains legitimate-context phrases"
            )

        if reasons:

            flagged.append({
                "index": index,
                "text": text,
                "label": label,
                "scam_matches": scam_matches,
                "legitimate_matches": legitimate_matches,
                "reasons": reasons
            })

    print("=" * 100)
    print("LINKSHIELD - IMPROVED LABEL CONSISTENCY AUDIT")
    print("=" * 100)

    print("Total records:", sum(label_counts.values()))
    print("Scam records:", label_counts["scam"])
    print("Legitimate records:", label_counts["legitimate"])

    print("\nFLAG SUMMARY")
    print("-" * 100)

    reason_counts = Counter(
        reason
        for item in flagged
        for reason in item["reasons"]
    )

    print("Total flagged records:", len(flagged))

    for reason, count in reason_counts.most_common():

        print(f"{count:6} | {reason}")

    print("\nDETAILED REVIEW CANDIDATES")
    print("-" * 100)

    for item in flagged:

        print(f"\nRecord: {item['index']}")
        print("Current label:", item["label"])
        print("Message:", item["text"])

        print("Reasons:")

        for reason in item["reasons"]:
            print(" -", reason)

        print(
            "Scam phrases:",
            ", ".join(item["scam_matches"]) or "None"
        )

        print(
            "Legitimate phrases:",
            ", ".join(item["legitimate_matches"]) or "None"
        )

    print("\nIMPORTANT:")
    print("This is a phrase-based screening tool, not a label validator.")
    print("A legitimate message can contain suspicious phrases.")
    print("A scam message can avoid every listed phrase.")
    print("Manual review is required before changing any labels.")

    print("\nDataset modified: NO")
    print("Production model modified: NO")
    print("Model JSON modified: NO")
    print("Database modified: NO")


if __name__ == "__main__":
    main()
