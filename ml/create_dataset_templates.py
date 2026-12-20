
import csv
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

TEMPLATES = {
    "fraud_dataset_additions.csv": [
        "text",
        "label",
        "category",
        "source",
        "notes"
    ],
    "spam_dataset_additions.csv": [
        "text",
        "label",
        "category",
        "source",
        "notes"
    ]
}


def create_template(filename, headers):
    file_path = BASE_DIR / filename

    if file_path.exists():
        print(f"[SKIPPED] {filename} already exists.")
        return

    with file_path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:
        writer = csv.writer(file)
        writer.writerow(headers)

    print(f"[CREATED] {file_path}")


def main():
    print("=" * 65)
    print("LINKSHIELD DATASET TEMPLATE CREATION")
    print("=" * 65)

    for filename, headers in TEMPLATES.items():
        create_template(filename, headers)

    print("\nDataset templates are ready.")
    print("Original dataset and models were not modified.")
    print("SQLite database was not modified.")
    print("=" * 65)


if __name__ == "__main__":
    main()
