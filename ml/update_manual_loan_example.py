
import csv
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATASET_FILE = BASE_DIR / "manual_fraud_examples.csv"
TEMP_FILE = BASE_DIR / "manual_fraud_examples.tmp"

OLD_TEXT = (
    "Your loan application is approved. Pay a processing "
    "fee through an unknown payment link."
)

NEW_TEXT = (
    "An unverified loan agent claims that your loan is approved "
    "and demands an advance processing fee through a personal "
    "UPI account before providing any official loan documents."
)


def main():
    if not DATASET_FILE.exists():
        print("[ERROR] Dataset not found.")
        return

    with DATASET_FILE.open(
        "r", encoding="utf-8-sig", newline=""
    ) as file:
        reader = csv.DictReader(file)
        fields = reader.fieldnames
        rows = list(reader)

    matches = [
        row for row in rows
        if row["text"] == OLD_TEXT
        and row["label"] == "scam"
        and row["category"] == "Loan Scams"
    ]

    if len(matches) != 1:
        print("[ERROR] Expected exactly one matching row.")
        print("No changes made.")
        return

    if any(row["text"] == NEW_TEXT for row in rows):
        print("[ERROR] Replacement text already exists.")
        print("No changes made.")
        return

    matches[0]["text"] = NEW_TEXT
    matches[0]["review_status"] = "pending_review"

    try:
        with TEMP_FILE.open(
            "w", encoding="utf-8-sig", newline=""
        ) as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

        TEMP_FILE.replace(DATASET_FILE)

        print("[SUCCESS] Loan Scams example updated.")
        print("Label: scam")
        print("Category: Loan Scams")
        print(f"New text: {NEW_TEXT}")
        print("Review status: pending_review")
        print(f"Total records preserved: {len(rows)}")

    finally:
        if TEMP_FILE.exists():
            TEMP_FILE.unlink()


if __name__ == "__main__":
    main()
