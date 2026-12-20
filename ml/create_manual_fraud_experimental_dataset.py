
import csv
from collections import Counter
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

QUEUE_FILE = BASE_DIR / "manual_fraud_approval_queue.csv"
OUTPUT_FILE = BASE_DIR / "manual_fraud_experimental_dataset.csv"

REQUIRED_FIELDS = {
    "record_id",
    "text",
    "original_label",
    "approved_label",
    "category",
    "scenario",
    "source",
    "review_decision",
    "review_notes",
}


def main():
    if not QUEUE_FILE.exists():
        raise FileNotFoundError("Manual approval queue not found.")

    if OUTPUT_FILE.exists():
        raise FileExistsError(
            f"Output already exists: {OUTPUT_FILE}\n"
            "No files were overwritten."
        )

    with QUEUE_FILE.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)

        if not reader.fieldnames or not REQUIRED_FIELDS.issubset(reader.fieldnames):
            raise ValueError("Approval queue is missing required columns.")

        rows = list(reader)

    if len(rows) != 100:
        raise ValueError(f"Expected 100 records, found {len(rows)}.")

    if any(row["review_decision"] != "approved" for row in rows):
        raise ValueError("Pending or unapproved records detected.")

    if any(row["approved_label"] not in {"scam", "legitimate"} for row in rows):
        raise ValueError("Invalid approved labels detected.")

    if any(row["approved_label"] != row["original_label"] for row in rows):
        raise ValueError("Approved label differs from original label.")

    if len({row["record_id"] for row in rows}) != 100:
        raise ValueError("Duplicate or missing record IDs detected.")

    label_counts = Counter(row["approved_label"] for row in rows)

    if label_counts != {"scam": 50, "legitimate": 50}:
        raise ValueError(f"Unexpected label distribution: {label_counts}")

    output_fields = [
        "record_id",
        "text",
        "label",
        "category",
        "scenario",
        "source",
        "review_notes",
        "review_status",
    ]

    output_rows = []

    for row in rows:
        output_rows.append({
            "record_id": row["record_id"],
            "text": row["text"],
            "label": row["approved_label"],
            "category": row["category"],
            "scenario": row["scenario"],
            "source": row["source"],
            "review_notes": row["review_notes"],
            "review_status": "approved_manual",
        })

    # Exclusive creation prevents accidental overwriting.
    with OUTPUT_FILE.open(
        "x", newline="", encoding="utf-8-sig"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=output_fields)
        writer.writeheader()
        writer.writerows(output_rows)

    print("\n======================================")
    print("  MANUAL EXPERIMENTAL DATASET")
    print("======================================")
    print(f"Total records: {len(output_rows)}")
    print(f"Scam: {label_counts['scam']}")
    print(f"Legitimate: {label_counts['legitimate']}")
    print(f"Categories: {len(set(row['category'] for row in rows))}")
    print(f"\n[SUCCESS] Experimental dataset created.")
    print(f"Output: {OUTPUT_FILE}")
    print("\nOriginal dataset, models and database were not modified.")
    print("No model training was performed.")


if __name__ == "__main__":
    main()
