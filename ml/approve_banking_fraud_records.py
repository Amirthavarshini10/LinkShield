
import csv
import shutil
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

QUEUE_FILE = BASE_DIR / "manual_fraud_approval_queue.csv"
BACKUP_FILE = BASE_DIR / "manual_fraud_approval_queue.before_banking_approval.csv"

TARGET_IDS = {
    "7", "8",
    "41", "42", "43", "44", "45",
    "46", "47", "48", "49", "50"
}

TARGET_CATEGORY = "Banking Fraud"

REQUIRED_FIELDS = {
    "record_id",
    "original_label",
    "approved_label",
    "category",
    "review_decision",
    "review_notes"
}


def main():
    if not QUEUE_FILE.exists():
        raise FileNotFoundError("Approval queue not found.")

    if BACKUP_FILE.exists():
        raise FileExistsError(
            f"Backup already exists: {BACKUP_FILE}\n"
            "No changes were made."
        )

    with QUEUE_FILE.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)

        if not reader.fieldnames or not REQUIRED_FIELDS.issubset(reader.fieldnames):
            raise ValueError("Required columns are missing.")

        rows = list(reader)
        fieldnames = reader.fieldnames

    target_rows = [
        row for row in rows
        if row["record_id"] in TARGET_IDS
    ]

    if len(target_rows) != 12:
        raise ValueError(
            f"Expected 12 records, found {len(target_rows)}. No changes made."
        )

    for row in target_rows:
        if row["category"] != TARGET_CATEGORY:
            raise ValueError(
                f"Unexpected category for record {row['record_id']}."
            )

        if row["review_decision"] != "pending":
            raise ValueError(
                f"Record {row['record_id']} is not pending. No changes made."
            )

        if row["original_label"] not in {"scam", "legitimate"}:
            raise ValueError(
                f"Invalid label for record {row['record_id']}."
            )

    # Create backup before updating the queue.
    shutil.copy2(QUEUE_FILE, BACKUP_FILE)

    for row in target_rows:
        row["approved_label"] = row["original_label"]
        row["review_decision"] = "approved"
        row["review_notes"] = "Approved by user after manual review."

        if row["record_id"] == "45":
            row["review_notes"] = (
                "Approved as scam. Urgent bank-verification link "
                "sent by an unknown number; sender and destination "
                "require independent verification."
            )

        elif row["record_id"] == "50":
            row["review_notes"] = (
                "Approved as legitimate as a general banking-app "
                "features example. Verify the app publisher and "
                "authenticity independently."
            )

    with QUEUE_FILE.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    scam_count = sum(
        row["approved_label"] == "scam" for row in target_rows
    )
    legitimate_count = sum(
        row["approved_label"] == "legitimate" for row in target_rows
    )

    print("\n[SUCCESS] Banking Fraud approval completed.")
    print(f"Approved records: {len(target_rows)}")
    print(f"Scam: {scam_count}")
    print(f"Legitimate: {legitimate_count}")
    print("Records 45 and 50: Contextual notes added.")
    print(f"\nBackup: {BACKUP_FILE}")
    print(f"Updated queue: {QUEUE_FILE}")
    print("\nOriginal dataset, models and database were not modified.")


if __name__ == "__main__":
    main()
