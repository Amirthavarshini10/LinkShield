
import csv
from pathlib import Path
from collections import Counter

BASE_DIR = Path(__file__).resolve().parent

SOURCE = BASE_DIR / "manual_fraud_examples.csv"
CANDIDATE = BASE_DIR / "manual_fraud_review_candidate.csv"

FIELDS = [
    "text", "label", "category",
    "scenario", "source", "review_status"
]


def read_dataset(path):
    with path.open(
        "r", encoding="utf-8-sig", newline=""
    ) as file:
        reader = csv.DictReader(file)

        if reader.fieldnames != FIELDS:
            raise ValueError(f"Invalid columns in {path.name}")

        return list(reader)


def main():
    print("=" * 65)
    print("MANUAL REVIEW CANDIDATE VERIFICATION")
    print("=" * 65)

    if not SOURCE.exists() or not CANDIDATE.exists():
        print("[ERROR] One or both datasets are missing.")
        return

    original = read_dataset(SOURCE)
    candidate = read_dataset(CANDIDATE)

    checks = {
        "Both datasets contain 100 records":
            len(original) == len(candidate) == 100,

        "All records match exactly":
            original == candidate,

        "50 scam and 50 legitimate":
            Counter(r["label"] for r in candidate)
            == Counter({"scam": 50, "legitimate": 50}),

        "All records pending review":
            all(r["review_status"] == "pending_review"
                for r in candidate),

        "All 8 categories present":
            len(set(r["category"] for r in candidate)) == 8,
    }

    for description, passed in checks.items():
        print(f"[{'PASS' if passed else 'FAIL'}] {description}")

    print("\nFINAL RESULT:",
          "PASSED" if all(checks.values()) else "CHECK REQUIRED")

    print("No files modified during verification.")
    print("=" * 65)


if __name__ == "__main__":
    main()
