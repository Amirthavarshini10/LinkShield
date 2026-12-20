
import csv
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "external_sources" / "difraud"

SOURCE_FILE = DATA_DIR / "difraud_group_aware_development.csv"

DOMAINS = {
    "sms": "sms_public_dataset.csv",
    "phishing": "phishing_public_dataset.csv",
    "job_scams": "job_scams_public_dataset.csv",
}

FIELDS = [
    "text",
    "label",
    "domain",
    "source_name",
    "original_split",
    "new_split",
    "group_id",
    "review_status",
]


def set_csv_limit():
    limit = sys.maxsize
    while True:
        try:
            csv.field_size_limit(limit)
            return
        except OverflowError:
            limit //= 10


def main():
    set_csv_limit()

    print("=" * 70)
    print("LINKSHIELD DOMAIN DATASET CREATION")
    print("=" * 70)

    if not SOURCE_FILE.exists():
        raise FileNotFoundError(SOURCE_FILE)

    outputs = {}

    for domain, filename in DOMAINS.items():
        destination = DATA_DIR / filename

        if destination.exists():
            print(f"[STOPPED] {destination.name} already exists.")
            print("No existing files were overwritten.")
            return

        outputs[domain] = []

    with SOURCE_FILE.open(
        "r", encoding="utf-8-sig", newline=""
    ) as file:
        reader = csv.DictReader(file)

        for row in reader:
            domain = row["domain"]

            if domain not in outputs:
                raise ValueError(f"Unknown domain: {domain}")

            outputs[domain].append({
                "text": row["text"],
                "label": row["source_label"],
                "domain": domain,
                "source_name": row["source_name"],
                "original_split": row["source_split"],
                "new_split": row["new_split"],
                "group_id": row["group_id"],
                "review_status": "source_label_preserved",
            })

    for domain, records in outputs.items():
        destination = DATA_DIR / DOMAINS[domain]

        with destination.open(
            "w", encoding="utf-8-sig", newline=""
        ) as file:
            writer = csv.DictWriter(
                file,
                fieldnames=FIELDS
            )
            writer.writeheader()
            writer.writerows(records)

        print(f"\n[CREATED] {destination.name}")
        print(f"Records: {len(records)}")

        for split in ("train", "validation", "test"):
            count = sum(
                row["new_split"] == split
                for row in records
            )
            print(f"  {split}: {count}")

    print("\nAll three domain datasets created.")
    print("Source labels and group IDs preserved.")
    print("Original datasets, models and database unchanged.")
    print("=" * 70)


if __name__ == "__main__":
    main()
