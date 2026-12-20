
import csv
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

SOURCE_FILE = BASE_DIR / "manual_fraud_review_candidate.csv"
OUTPUT_FILE = BASE_DIR / "manual_fraud_approval_queue.csv"

SOURCE_FIELDS = [
    "text",
    "label",
    "category",
    "scenario",
    "source",
    "review_status",
]

OUTPUT_FIELDS = [
    "record_id",
    "text",
    "original_label",
    "approved_label",
    "category",
    "scenario",
    "source",
    "review_decision",
    "review_notes",
]


def main():
    print("=" * 65)
    print("LINKSHIELD MANUAL APPROVAL QUEUE")
    print("=" * 65)

    if not SOURCE_FILE.exists():
        print("[ERROR] Review candidate not found.")
        return

    if OUTPUT_FILE.exists():
        print("[ERROR] Approval queue already exists.")
        print("Existing queue will not be overwritten.")
        return

    with SOURCE_FILE.open(
        "r", encoding="utf-8-sig", newline=""
    ) as file:
        reader = csv.DictReader(file)

        if reader.fieldnames != SOURCE_FIELDS:
            print("[ERROR] Unexpected source columns.")
            return

        rows = list(reader)

    if len(rows) != 100:
        print("[ERROR] Expected exactly 100 records.")
        return

    queue = []

    for number, row in enumerate(rows, start=1):
        if row["label"] not in ("scam", "legitimate"):
            print("[ERROR] Invalid original label.")
            return

        if row["review_status"] != "pending_review":
            print("[ERROR] Unexpected review status.")
            return

        queue.append({
            "record_id": number,
            "text": row["text"],
            "original_label": row["label"],
            "approved_label": "",
            "category": row["category"],
            "scenario": row["scenario"],
            "source": row["source"],
            "review_decision": "pending",
            "review_notes": "",
        })

    with OUTPUT_FILE.open(
        "w", encoding="utf-8-sig", newline=""
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=OUTPUT_FIELDS
        )
        writer.writeheader()
        writer.writerows(queue)

    print("\n[SUCCESS] Approval queue created.")
    print(f"Total records: {len(queue)}")
    print("Pending decisions: 100")
    print("Approved labels: 0")
    print("Rejected records: 0")
    print(f"Output: {OUTPUT_FILE}")
    print("\nOriginal datasets unchanged.")
    print("Models and database unchanged.")
    print("=" * 65)


if __name__ == "__main__":
    main()
