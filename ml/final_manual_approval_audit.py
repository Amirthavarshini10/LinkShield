
import csv
from collections import Counter
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
QUEUE_FILE = BASE_DIR / "manual_fraud_approval_queue.csv"

EXPECTED_CATEGORIES = {
    "UPI & Payment Fraud": 14,
    "Credential Theft": 12,
    "Delivery Scams": 12,
    "Fake Job Scams": 14,
    "Fake Shopping Scams": 12,
    "Loan Scams": 12,
    "Phishing": 12,
    "Banking Fraud": 12,
}

REQUIRED_FIELDS = {
    "record_id",
    "text",
    "original_label",
    "approved_label",
    "category",
    "review_decision",
    "review_notes",
}


def main():
    if not QUEUE_FILE.exists():
        raise FileNotFoundError("Manual approval queue not found.")

    with QUEUE_FILE.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)

        if not reader.fieldnames or not REQUIRED_FIELDS.issubset(reader.fieldnames):
            raise ValueError("Approval queue is missing required columns.")

        rows = list(reader)

    errors = []

    if len(rows) != 100:
        errors.append(f"Expected 100 records, found {len(rows)}.")

    record_ids = [row["record_id"] for row in rows]

    if len(record_ids) != len(set(record_ids)):
        errors.append("Duplicate record IDs found.")

    if any(not record_id.strip() for record_id in record_ids):
        errors.append("Empty record ID found.")

    decision_counts = Counter(row["review_decision"] for row in rows)
    label_counts = Counter(row["approved_label"] for row in rows)
    category_counts = Counter(row["category"] for row in rows)

    for row in rows:
        record_id = row["record_id"]

        if row["review_decision"] != "approved":
            errors.append(
                f"Record {record_id} is not approved: "
                f"{row['review_decision']}"
            )

        if row["approved_label"] not in {"scam", "legitimate"}:
            errors.append(
                f"Record {record_id} has an invalid or empty approved label."
            )

        if row["approved_label"] != row["original_label"]:
            errors.append(
                f"Record {record_id} has a changed label. "
                "Manual reconciliation is required."
            )

        if not row["review_notes"].strip():
            errors.append(f"Record {record_id} has no review note.")

    for category, expected_count in EXPECTED_CATEGORIES.items():
        actual_count = category_counts.get(category, 0)

        if actual_count != expected_count:
            errors.append(
                f"{category}: expected {expected_count}, found {actual_count}."
            )

    unexpected_categories = set(category_counts) - set(EXPECTED_CATEGORIES)

    if unexpected_categories:
        errors.append(
            f"Unexpected categories found: {sorted(unexpected_categories)}"
        )

    print("\n======================================")
    print("       LINKSHIELD FINAL DATA AUDIT")
    print("======================================")

    print(f"\nTotal records: {len(rows)}")
    print(f"Approved: {decision_counts.get('approved', 0)}")
    print(f"Pending: {decision_counts.get('pending', 0)}")
    print(f"Scam labels: {label_counts.get('scam', 0)}")
    print(f"Legitimate labels: {label_counts.get('legitimate', 0)}")

    print("\nCATEGORY COUNTS")

    for category, expected_count in EXPECTED_CATEGORIES.items():
        print(
            f"{category}: "
            f"{category_counts.get(category, 0)}/{expected_count}"
        )

    print("\nVALIDATION RESULTS")

    if errors:
        print(f"\n[FAILED] {len(errors)} issue(s) found.")

        for error in errors:
            print(f"- {error}")

        print("\nNo files were modified by this audit.")
        raise SystemExit(1)

    print("[PASS] Exactly 100 records found.")
    print("[PASS] All record IDs are unique.")
    print("[PASS] All 8 categories have expected record counts.")
    print("[PASS] All 100 records are approved.")
    print("[PASS] No pending records remain.")
    print("[PASS] All approved labels are valid.")
    print("[PASS] Approved labels match original labels.")
    print("[PASS] Every record has a review note.")

    print("\n[SUCCESS] FINAL MANUAL APPROVAL AUDIT PASSED.")
    print("The approval queue was only read, not modified.")
    print("Original training dataset, models and database were not modified by this audit.")


if __name__ == "__main__":
    main()
