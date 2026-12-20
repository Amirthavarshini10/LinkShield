
import csv
from collections import Counter
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
FILE_PATH = BASE_DIR / "manual_fraud_examples.csv"

EXPECTED_FIELDS = {
    "text",
    "label",
    "category",
    "scenario",
    "source",
    "review_status",
}


def main():
    print("=" * 65)
    print("MANUAL FRAUD DATASET VERIFICATION")
    print("=" * 65)

    if not FILE_PATH.exists():
        print("[ERROR] Dataset file not found.")
        return

    counts = Counter()
    categories = Counter()
    invalid = 0

    with FILE_PATH.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        if set(reader.fieldnames or []) != EXPECTED_FIELDS:
            print("[ERROR] Unexpected CSV columns.")
            return

        for row in reader:
            if not row["text"].strip():
                invalid += 1

            if row["label"] not in ("scam", "legitimate"):
                invalid += 1

            if row["review_status"] != "pending_review":
                invalid += 1

            counts[row["label"]] += 1
            categories[row["category"]] += 1

    print(f"\nTotal examples: {sum(counts.values())}")
    print(f"Scam: {counts['scam']}")
    print(f"Legitimate: {counts['legitimate']}")
    print(f"Invalid entries: {invalid}")

    print("\nCATEGORY DISTRIBUTION")

    for category, count in sorted(categories.items()):
        print(f"{category}: {count}")

    print("\nVerification completed.")
    print("No files were modified.")
    print("=" * 65)


if __name__ == "__main__":
    main()
