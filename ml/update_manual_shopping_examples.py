
import csv
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATASET_FILE = BASE_DIR / "manual_fraud_examples.csv"
TEMP_FILE = BASE_DIR / "manual_fraud_examples.tmp"

UPDATES = {
    (
        "A seller is offering a branded phone at an unusually "
        "low price and demands full payment before showing the product."
    ): (
        "An unknown seller advertises a branded phone at an unusually "
        "low price, refuses to provide verifiable seller details and "
        "demands full payment to a personal account before showing "
        "the product."
    ),
    (
        "Pay an additional verification charge through this link "
        "to confirm your shopping account."
    ): (
        "An unknown shopping website demands an unexpected "
        "verification fee through a personal UPI account and "
        "threatens to suspend the shopping account if payment "
        "is not made."
    ),
}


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

    if not fields or len(rows) != 100:
        print("[ERROR] Unexpected dataset structure.")
        print("No changes made.")
        return

    for old_text, new_text in UPDATES.items():
        matches = [
            row for row in rows
            if row["text"] == old_text
            and row["label"] == "scam"
            and row["category"] == "Fake Shopping Scams"
        ]

        if len(matches) != 1:
            print("[ERROR] Expected exactly one matching row.")
            print("No changes made.")
            return

        if any(row["text"] == new_text for row in rows):
            print("[ERROR] Replacement text already exists.")
            print("No changes made.")
            return

    for old_text, new_text in UPDATES.items():
        for row in rows:
            if row["text"] == old_text:
                row["text"] = new_text
                row["review_status"] = "pending_review"

    try:
        with TEMP_FILE.open(
            "w", encoding="utf-8-sig", newline=""
        ) as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

        TEMP_FILE.replace(DATASET_FILE)

        print("[SUCCESS] Two Fake Shopping examples updated.")
        print("Labels retained: scam, scam")
        print("Category: Fake Shopping Scams")
        print("Review status: pending_review")
        print(f"Total records preserved: {len(rows)}")

    finally:
        if TEMP_FILE.exists():
            TEMP_FILE.unlink()


if __name__ == "__main__":
    main()
