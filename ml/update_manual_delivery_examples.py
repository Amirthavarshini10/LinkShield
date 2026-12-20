
import csv
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATASET_FILE = BASE_DIR / "manual_fraud_examples.csv"
TEMP_FILE = BASE_DIR / "manual_fraud_examples.tmp"

UPDATES = {
    (
        "Your package could not be delivered. Enter your card "
        "details to schedule another attempt."
    ): (
        "An unknown sender claims that my parcel could not be "
        "delivered and directs me to an unofficial payment page "
        "to enter my card details and pay a redelivery charge."
    ),
    (
        "A delivery agent requested an OTP over the phone "
        "before arriving with my parcel."
    ): (
        "An unknown caller pretending to be a delivery agent "
        "asks me to reveal a banking OTP over the phone before "
        "delivering my parcel."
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

    # Validate every update before changing anything.
    for old_text, new_text in UPDATES.items():
        matches = [
            row for row in rows
            if row["text"] == old_text
            and row["label"] == "scam"
            and row["category"] == "Delivery Scams"
        ]

        if len(matches) != 1:
            print("[ERROR] Expected exactly one matching row.")
            print("No changes made.")
            return

        if any(row["text"] == new_text for row in rows):
            print("[ERROR] Replacement text already exists.")
            print("No changes made.")
            return

    # Apply the two validated updates.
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

        print("[SUCCESS] Two Delivery Scams examples updated.")
        print("Labels retained: scam, scam")
        print("Category: Delivery Scams")
        print("Review status: pending_review")
        print(f"Total records preserved: {len(rows)}")

    finally:
        if TEMP_FILE.exists():
            TEMP_FILE.unlink()


if __name__ == "__main__":
    main()
