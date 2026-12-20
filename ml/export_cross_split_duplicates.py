
import csv
import hashlib
import sys
from collections import defaultdict
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

SOURCE_FILE = (
    BASE_DIR / "external_sources" / "difraud"
    / "difraud_staging.csv"
)

OUTPUT_FILE = (
    BASE_DIR / "external_sources" / "difraud"
    / "cross_split_duplicates.csv"
)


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

    if OUTPUT_FILE.exists():
        print("[STOPPED] Report already exists.")
        print("No existing file was overwritten.")
        return

    groups = defaultdict(list)

    with SOURCE_FILE.open(
        "r", encoding="utf-8-sig", newline=""
    ) as file:
        reader = csv.DictReader(file)

        for row in reader:
            normalized_text = row["text"].strip().casefold()

            key = (
                row["domain"],
                normalized_text
            )

            groups[key].append(row)

    output_rows = []
    cross_split_groups = 0

    for (domain, normalized_text), records in groups.items():
        splits = sorted({
            record["source_split"] for record in records
        })

        if len(splits) <= 1:
            continue

        cross_split_groups += 1

        group_id = hashlib.sha256(
            f"{domain}|{normalized_text}".encode("utf-8")
        ).hexdigest()[:16]

        for record in records:
            output_rows.append({
                "group_id": group_id,
                "domain": domain,
                "source_split": record["source_split"],
                "source_label": record["source_label"],
                "all_group_splits": "|".join(splits),
                "occurrences": len(records),
                "text": record["text"],
            })

    fields = [
        "group_id",
        "domain",
        "source_split",
        "source_label",
        "all_group_splits",
        "occurrences",
        "text",
    ]

    with OUTPUT_FILE.open(
        "w", encoding="utf-8-sig", newline=""
    ) as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(output_rows)

    print("=" * 70)
    print("CROSS-SPLIT DUPLICATE REPORT")
    print("=" * 70)
    print(f"Cross-split groups: {cross_split_groups}")
    print(f"Duplicate records exported: {len(output_rows)}")
    print(f"Report: {OUTPUT_FILE}")
    print("\nOriginal dataset and staging file unchanged.")
    print("Models and database unchanged.")
    print("=" * 70)


if __name__ == "__main__":
    main()
