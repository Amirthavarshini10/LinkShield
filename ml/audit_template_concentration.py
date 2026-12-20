
import re
from collections import defaultdict, Counter

from ml.train_model import load_dataset


def normalize_label(label):

    label = str(label).strip().lower()

    if label in {"scam", "spam", "fraud", "1"}:
        return "scam"

    if label in {"legitimate", "ham", "genuine", "0"}:
        return "legitimate"

    raise ValueError(f"Unknown label: {label}")


def create_signature(text):

    text = str(text).lower()

    text = re.sub(
        r"https?://\S+|www\.\S+",
        " URLTOKEN ",
        text
    )

    text = re.sub(
        r"\b[\w.+-]+@[\w.-]+\.[a-z]{2,}\b",
        " EMAILTOKEN ",
        text
    )

    text = re.sub(
        r"\b\d+(?:[.,]\d+)?\b",
        " NUMTOKEN ",
        text
    )

    text = re.sub(
        r"\b(?:rs\.?|inr|usd|eur|gbp)\s*\d+(?:[.,]\d+)?",
        " MONEYTOKEN ",
        text
    )

    text = re.sub(r"[^a-z0-9]+", " ", text)

    return " ".join(text.split())


def main():

    texts, labels = load_dataset()

    if len(texts) != len(labels):
        raise ValueError("Text and label counts do not match.")

    groups = {
        "scam": defaultdict(list),
        "legitimate": defaultdict(list)
    }

    total_counts = Counter()

    for index, (text, label) in enumerate(
        zip(texts, labels), start=1
    ):

        if not str(text).strip():
            continue

        label = normalize_label(label)

        signature = create_signature(text)

        groups[label][signature].append({
            "index": index,
            "text": str(text).strip()
        })

        total_counts[label] += 1

    print("=" * 100)
    print("LINKSHIELD - TEMPLATE CONCENTRATION AUDIT")
    print("=" * 100)

    for label in ["scam", "legitimate"]:

        class_groups = groups[label]

        repeated_groups = [
            (signature, messages)
            for signature, messages in class_groups.items()
            if len(messages) > 1
        ]

        repeated_groups.sort(
            key=lambda item: len(item[1]),
            reverse=True
        )

        repeated_records = sum(
            len(messages)
            for _, messages in repeated_groups
        )

        extra_records = sum(
            len(messages) - 1
            for _, messages in repeated_groups
        )

        total = total_counts[label]

        print("\n" + "=" * 100)
        print(label.upper())
        print("=" * 100)

        print("Total messages:", total)
        print("Unique signatures:", len(class_groups))
        print("Repeated signature groups:", len(repeated_groups))
        print("Records belonging to repeated groups:", repeated_records)
        print("Extra records beyond one per group:", extra_records)

        print(
            "Percentage of messages in repeated groups:",
            f"{repeated_records / max(total, 1) * 100:.2f}%"
        )

        print("\nTOP 15 REPEATED SIGNATURES")
        print("-" * 100)

        for rank, (signature, messages) in enumerate(
            repeated_groups[:15], start=1
        ):

            print(
                f"\n{rank}. Frequency: {len(messages)}"
            )

            print("Signature:", signature[:250])

            print("Original examples:")

            for item in messages[:3]:

                print(
                    f"  Record {item['index']}: "
                    f"{item['text'][:180]}"
                )

    print("\n" + "=" * 100)
    print("CROSS-LABEL SIGNATURE CHECK")
    print("=" * 100)

    scam_signatures = set(groups["scam"])

    legitimate_signatures = set(groups["legitimate"])

    shared = scam_signatures & legitimate_signatures

    print("Signatures found in both classes:", len(shared))

    for signature in list(sorted(shared))[:20]:

        print("\nSignature:", signature[:200])

        print("Scam examples:")

        for item in groups["scam"][signature][:2]:
            print(" ", item["text"][:180])

        print("Legitimate examples:")

        for item in groups["legitimate"][signature][:2]:
            print(" ", item["text"][:180])

    print("\nIMPORTANT:")
    print("A repeated signature is a structural similarity indicator.")
    print("It does not prove messages are semantically identical.")
    print("This audit does not create training groups or change splits.")

    print("\nDataset modified: NO")
    print("Production model modified: NO")
    print("Database modified: NO")


if __name__ == "__main__":
    main()
