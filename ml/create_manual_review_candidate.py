
import csv
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

SOURCE_FILE = BASE_DIR / "manual_fraud_examples.csv"
OUTPUT_FILE = BASE_DIR / "manual_fraud_review_candidate.csv"

FIELDS = [
    "text",
    "label",
    "category",
    "scenario",
    "source",
    "review_status",
]


def main():
    print("=" * 65)
    print("LINKSHIELD REVIEW CANDIDATE CREATION")
    print("=" * 65)

    if not SOURCE_FILE.exists():
        print("[ERROR] Original dataset not found.")
        return

    if OUTPUT_FILE.exists():
        print("[ERROR] Review candidate already exists.")
        print("Existing candidate will not be overwritten.")
        return

    with SOURCE_FILE.open(
        "r", encoding="utf-8-sig", newline=""
    ) as file:
        reader = csv.DictReader(file)

        if reader.fieldnames != FIELDS:
            print("[ERROR] Unexpected CSV structure.")
            return

        rows = list(reader)

    if len(rows) != 100:
        print("[ERROR] Expected exactly 100 records.")
        return

    for row in rows:
        if row["review_status"] != "pending_review":
            print("[ERROR] Unexpected review status.")
            print("No candidate created.")
            return

    with OUTPUT_FILE.open(
        "w", encoding="utf-8-sig", newline=""
    ) as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    print("\n[SUCCESS] Review candidate created.")
    print(f"Records copied: {len(rows)}")
    print("Scam: 50")
    print("Legitimate: 50")
    print("Review status: pending_review")
    print(f"Output: {OUTPUT_FILE}")
    print("\nOriginal dataset unchanged.")
    print("Models and database unchanged.")
    print("=" * 65)


if __name__ == "__main__":
    main()
