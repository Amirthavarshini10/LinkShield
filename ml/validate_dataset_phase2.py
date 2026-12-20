
import csv
from pathlib import Path
from collections import Counter

BASE_DIR = Path(__file__).resolve().parent

DATASET = BASE_DIR / "dataset.csv"
BACKUP = BASE_DIR / "dataset_backup_phase2_20261215_214305.csv"


def load_data(path):
    with open(path, "r", encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file, delimiter="\t"))


def normalize(text):
    return " ".join(text.lower().split())


def main():
    current = load_data(DATASET)
    backup = load_data(BACKUP)

    labels = Counter(
        row["label"].strip().lower() for row in current
    )

    blank_messages = [
        row for row in current
        if not row["text"].strip()
    ]

    invalid_labels = [
        row for row in current
        if row["label"].strip().lower()
        not in {"scam", "legitimate"}
    ]

    normalized = [normalize(row["text"]) for row in current]
    duplicate_count = len(normalized) - len(set(normalized))

    backup_messages = {
        (normalize(row["text"]), row["label"].strip().lower())
        for row in backup
    }

    current_messages = {
        (normalize(row["text"]), row["label"].strip().lower())
        for row in current
    }

    missing_original = backup_messages - current_messages

    print("=" * 60)
    print("LINKSHIELD PHASE 2 DATASET VALIDATION")
    print("=" * 60)

    print("Current records:", len(current))
    print("Backup records:", len(backup))
    print("Scam:", labels["scam"])
    print("Legitimate:", labels["legitimate"])
    print("Blank messages:", len(blank_messages))
    print("Invalid labels:", len(invalid_labels))
    print("Duplicate messages:", duplicate_count)
    print("Original records missing:", len(missing_original))

    valid = (
        len(current) == 2881
        and len(backup) == 2818
        and labels["scam"] == 360
        and labels["legitimate"] == 2521
        and not blank_messages
        and not invalid_labels
        and duplicate_count == 0
        and not missing_original
    )

    print("\nVALIDATION STATUS:", "PASSED" if valid else "CHECK REQUIRED")
    print("=" * 60)


if __name__ == "__main__":
    main()
