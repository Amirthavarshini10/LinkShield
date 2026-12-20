
import csv
from collections import Counter
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
FILE_PATH = BASE_DIR / "manual_fraud_examples.csv"

FIELDS = {
    "text", "label", "category",
    "scenario", "source", "review_status"
}


def main():
    print("=" * 65)
    print("LINKSHIELD EXPANDED DATASET AUDIT")
    print("=" * 65)

    if not FILE_PATH.exists():
        print("[ERROR] Dataset not found.")
        return

    labels = Counter()
    categories = Counter()
    statuses = Counter()
    texts = Counter()
    invalid = 0

    with FILE_PATH.open(
        "r", encoding="utf-8-sig", newline=""
    ) as file:
        reader = csv.DictReader(file)

        if set(reader.fieldnames or []) != FIELDS:
            print("[ERROR] Incorrect CSV columns.")
            return

        for row in reader:
            text = row["text"].strip()

            if not text:
                invalid += 1

            if row["label"] not in {"scam", "legitimate"}:
                invalid += 1

            if not row["category"].strip():
                invalid += 1

            if not row["scenario"].strip():
                invalid += 1

            labels[row["label"]] += 1
            categories[row["category"]] += 1
            statuses[row["review_status"]] += 1
            texts[text.casefold()] += 1

    total = sum(labels.values())
    duplicates = sum(count - 1 for count in texts.values() if count > 1)

    print(f"\nTotal records: {total}")
    print(f"Scam: {labels['scam']}")
    print(f"Legitimate: {labels['legitimate']}")
    print(f"Duplicate records: {duplicates}")
    print(f"Invalid entries: {invalid}")

    print("\nCATEGORY DISTRIBUTION")
    for category, count in sorted(categories.items()):
        print(f"{category}: {count}")

    print("\nREVIEW STATUS")
    for status, count in sorted(statuses.items()):
        print(f"{status}: {count}")

    passed = (
        total == 100
        and labels["scam"] == 50
        and labels["legitimate"] == 50
        and duplicates == 0
        and invalid == 0
    )

    print("\nFINAL RESULT:", "PASSED" if passed else "CHECK REQUIRED")
    print("=" * 65)


if __name__ == "__main__":
    main()
