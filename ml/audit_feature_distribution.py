
import csv
from collections import Counter
from pathlib import Path

from ml.tfidf import TFIDFVectorizer


BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "dataset.csv"

TARGET_FEATURES = [
    "pay", "to", "a", "this", "fee", "send",
    "receive", "you", "your", "account", "claim",
    "otp", "password", "free", "win", "prize",
    "the", "has", "been", "please", "official",
    "scheduled", "internship", "college",
    "department", "application"
]


def load_dataset():
    scam_messages = []
    legitimate_messages = []
    invalid_records = 0

    with DATASET_PATH.open(
        "r", encoding="utf-8-sig", newline=""
    ) as file:

        reader = csv.DictReader(file, delimiter="\t")

        if not reader.fieldnames:
            raise ValueError("Dataset headers are missing.")

        reader.fieldnames = [
            name.strip().lower() for name in reader.fieldnames
        ]

        if "text" not in reader.fieldnames or "label" not in reader.fieldnames:
            raise ValueError(
                f"Unexpected dataset columns: {reader.fieldnames}"
            )

        for row in reader:
            message = (row.get("text") or "").strip()
            label = (row.get("label") or "").strip().lower()

            if not message:
                invalid_records += 1
                continue

            if label in ("scam", "spam", "1"):
                scam_messages.append(message)

            elif label in ("legitimate", "ham", "0"):
                legitimate_messages.append(message)

            else:
                invalid_records += 1

    if not scam_messages or not legitimate_messages:
        raise ValueError(
            "Could not load both classes. "
            f"Scam: {len(scam_messages)}, "
            f"Legitimate: {len(legitimate_messages)}"
        )

    return scam_messages, legitimate_messages, invalid_records


def calculate_document_frequency(messages, vectorizer):
    frequency = Counter()

    for message in messages:
        features = set(vectorizer._generate_features(message))
        frequency.update(features)

    return frequency


def main():

    print("=" * 100)
    print("       LINKSHIELD - TRAINING FEATURE DISTRIBUTION AUDIT")
    print("=" * 100)

    scam_messages, legitimate_messages, invalid = load_dataset()

    vectorizer = TFIDFVectorizer()

    scam_frequency = calculate_document_frequency(
        scam_messages, vectorizer
    )

    legitimate_frequency = calculate_document_frequency(
        legitimate_messages, vectorizer
    )

    scam_total = len(scam_messages)
    legitimate_total = len(legitimate_messages)

    print("\nDATASET SUMMARY")
    print("-" * 100)
    print("Total messages:", scam_total + legitimate_total)
    print("Scam messages:", scam_total)
    print("Legitimate messages:", legitimate_total)
    print("Invalid records skipped:", invalid)

    print("\nTARGET FEATURE DOCUMENT FREQUENCY")
    print("-" * 100)

    print(
        f"{'Feature':20s}"
        f"{'Scam Count':>13s}"
        f"{'Scam %':>12s}"
        f"{'Legit Count':>14s}"
        f"{'Legit %':>12s}"
        f"{'Difference':>13s}"
    )

    print("-" * 100)

    for feature in TARGET_FEATURES:

        scam_count = scam_frequency.get(feature, 0)
        legitimate_count = legitimate_frequency.get(feature, 0)

        scam_rate = scam_count / scam_total * 100
        legitimate_rate = legitimate_count / legitimate_total * 100

        difference = scam_rate - legitimate_rate

        print(
            f"{feature:20s}"
            f"{scam_count:13d}"
            f"{scam_rate:11.2f}%"
            f"{legitimate_count:14d}"
            f"{legitimate_rate:11.2f}%"
            f"{difference:+12.2f}%"
        )

    print("\nVOCABULARY COVERAGE")
    print("-" * 100)

    all_messages = scam_messages + legitimate_messages
    vectorizer.fit(all_messages)

    for feature in TARGET_FEATURES:
        status = (
            "Present"
            if feature in vectorizer.vocabulary
            else "Missing"
        )
        print(f"{feature:20s} {status}")

    print("\n" + "=" * 100)
    print("       TRAINING FEATURE AUDIT COMPLETED")
    print("=" * 100)

    print(
        "Original dataset, production model and database "
        "were not modified."
    )


if __name__ == "__main__":
    main()
