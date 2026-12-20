
import csv
import re
from collections import Counter, defaultdict
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATASET_FILE = BASE_DIR / "manual_fraud_experimental_dataset.csv"


def normalize(text):
    return re.sub(r"\s+", " ", text.lower().strip())


def main():
    if not DATASET_FILE.exists():
        raise FileNotFoundError("Experimental dataset not found.")

    with DATASET_FILE.open(
        "r", newline="", encoding="utf-8-sig"
    ) as file:
        rows = list(csv.DictReader(file))

    category_labels = defaultdict(Counter)
    scenario_labels = defaultdict(Counter)
    text_groups = defaultdict(list)

    for row in rows:
        category_labels[row["category"]][row["label"]] += 1
        scenario_labels[row["scenario"]][row["label"]] += 1
        text_groups[normalize(row["text"])].append(row["record_id"])

    duplicate_groups = {
        text: ids for text, ids in text_groups.items() if len(ids) > 1
    }

    print("\n======================================")
    print(" MANUAL DATASET QUALITY AUDIT")
    print("======================================")

    print(f"\nTotal records: {len(rows)}")

    print("\nCATEGORY LABEL DISTRIBUTION")

    for category, counts in sorted(category_labels.items()):
        print(
            f"{category}: "
            f"Scam={counts['scam']}, "
            f"Legitimate={counts['legitimate']}"
        )

    print("\nSCENARIO LABEL DISTRIBUTION")

    for scenario, counts in sorted(scenario_labels.items()):
        print(
            f"{scenario}: "
            f"Scam={counts['scam']}, "
            f"Legitimate={counts['legitimate']}"
        )

    print("\nTEXT DUPLICATE AUDIT")
    print(f"Unique normalized texts: {len(text_groups)}")
    print(f"Duplicate text groups: {len(duplicate_groups)}")

    if duplicate_groups:
        for text, ids in duplicate_groups.items():
            print(f"IDs {', '.join(ids)}: {text}")

    print("\nSCENARIO SUMMARY")
    print(f"Unique scenarios: {len(scenario_labels)}")

    print("\n[SUCCESS] Quality audit completed.")
    print("No dataset, model or database files were modified.")


if __name__ == "__main__":
    main()
