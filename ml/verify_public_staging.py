
import csv
import sys
from collections import Counter
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

STAGING_FILE = (
    BASE_DIR
    / "external_sources"
    / "difraud"
    / "difraud_staging.csv"
)

EXPECTED_FIELDS = {
    "text",
    "domain",
    "source_label",
    "source_split",
    "source_name",
    "proposed_task",
    "proposed_label",
    "review_status",
}


def set_csv_field_limit():
    limit = sys.maxsize

    while True:
        try:
            csv.field_size_limit(limit)
            break
        except OverflowError:
            limit //= 10


def main():
    set_csv_field_limit()

    print("=" * 70)
    print("LINKSHIELD STAGING DATA VERIFICATION")
    print("=" * 70)

    if not STAGING_FILE.exists():
        print("[ERROR] Staging file not found.")
        return

    total = 0
    invalid = 0
    domains = Counter()
    splits = Counter()
    labels = Counter()
    review_status = Counter()
    seen = set()
    duplicates = 0

    with STAGING_FILE.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:
        reader = csv.DictReader(file)

        if set(reader.fieldnames or []) != EXPECTED_FIELDS:
            print("[ERROR] Unexpected CSV columns.")
            print("Found:", reader.fieldnames)
            return

        for row in reader:
            total += 1

            if not row["text"].strip():
                invalid += 1

            if row["source_label"] not in ("0", "1"):
                invalid += 1

            if row["source_split"] not in (
                "train", "validation", "test"
            ):
                invalid += 1

            domains[row["domain"]] += 1
            splits[row["source_split"]] += 1
            labels[(row["domain"], row["source_label"])] += 1
            review_status[row["review_status"]] += 1

            key = (
                row["domain"],
                row["source_split"],
                row["text"].strip()
            )

            if key in seen:
                duplicates += 1
            else:
                seen.add(key)

    print(f"\nTotal records: {total}")
    print(f"Invalid records: {invalid}")
    print(
        "Duplicate records within same domain and split: "
        f"{duplicates}"
    )

    print("\nDOMAIN COUNTS")
    for key, value in sorted(domains.items()):
        print(f"{key}: {value}")

    print("\nSPLIT COUNTS")
    for key, value in sorted(splits.items()):
        print(f"{key}: {value}")

    print("\nLABEL COUNTS")
    for (domain, label), value in sorted(labels.items()):
        print(f"{domain}, label {label}: {value}")

    print("\nREVIEW STATUS")
    for key, value in review_status.items():
        print(f"{key}: {value}")

    print("\nVerification completed.")
    print("This audit did not modify any files.")
    print("=" * 70)


if __name__ == "__main__":
    main()
