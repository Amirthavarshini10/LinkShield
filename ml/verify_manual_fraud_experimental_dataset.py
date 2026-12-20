
import csv
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

QUEUE_FILE = BASE_DIR / "manual_fraud_approval_queue.csv"
DATASET_FILE = BASE_DIR / "manual_fraud_experimental_dataset.csv"


def read_csv(path):
    with path.open("r", newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def main():
    if not QUEUE_FILE.exists() or not DATASET_FILE.exists():
        raise FileNotFoundError("Required CSV file is missing.")

    queue = read_csv(QUEUE_FILE)
    dataset = read_csv(DATASET_FILE)

    errors = []

    if len(dataset) != 100:
        errors.append(f"Expected 100 dataset rows, found {len(dataset)}.")

    if len(queue) != 100:
        errors.append(f"Expected 100 queue rows, found {len(queue)}.")

    if len({row["record_id"] for row in dataset}) != len(dataset):
        errors.append("Duplicate record IDs in experimental dataset.")

    if len({row["record_id"] for row in queue}) != len(queue):
        errors.append("Duplicate record IDs in approval queue.")

    queue_by_id = {row["record_id"]: row for row in queue}

    for row in dataset:
        source = queue_by_id.get(row["record_id"])

        if source is None:
            errors.append(f"Record {row['record_id']} missing from queue.")
            continue

        comparisons = {
            "text": row["text"] == source["text"],
            "label": row["label"] == source["approved_label"],
            "category": row["category"] == source["category"],
            "scenario": row["scenario"] == source["scenario"],
            "source": row["source"] == source["source"],
            "review_notes": row["review_notes"] == source["review_notes"],
            "review_status": row["review_status"] == "approved_manual",
            "decision": source["review_decision"] == "approved",
        }

        for field, passed in comparisons.items():
            if not passed:
                errors.append(
                    f"Record {row['record_id']}: {field} verification failed."
                )

    labels = [row["label"] for row in dataset]

    if labels.count("scam") != 50:
        errors.append("Scam count is not 50.")

    if labels.count("legitimate") != 50:
        errors.append("Legitimate count is not 50.")

    categories = {row["category"] for row in dataset}

    if len(categories) != 8:
        errors.append(f"Expected 8 categories, found {len(categories)}.")

    print("\n======================================")
    print(" EXPERIMENTAL DATASET VERIFICATION")
    print("======================================")

    print(f"Queue records: {len(queue)}")
    print(f"Dataset records: {len(dataset)}")
    print(f"Scam: {labels.count('scam')}")
    print(f"Legitimate: {labels.count('legitimate')}")
    print(f"Categories: {len(categories)}")

    if errors:
        print(f"\n[FAILED] {len(errors)} issue(s) found.")

        for error in errors:
            print("-", error)

        raise SystemExit(1)

    print("\n[PASS] All 100 records match the approval queue.")
    print("[PASS] Text and labels preserved.")
    print("[PASS] Categories and metadata preserved.")
    print("[PASS] All records marked approved_manual.")
    print("[PASS] No duplicate record IDs.")
    print("[PASS] Balanced scam and legitimate labels.")
    print("\n[SUCCESS] EXPERIMENTAL DATASET VERIFICATION PASSED.")
    print("No files were modified by this verification.")


if __name__ == "__main__":
    main()
