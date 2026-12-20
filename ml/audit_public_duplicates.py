
import csv
import sys
from collections import defaultdict
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

STAGING_FILE = (
    BASE_DIR / "external_sources" / "difraud"
    / "difraud_staging.csv"
)

def set_field_limit():
    limit = sys.maxsize
    while True:
        try:
            csv.field_size_limit(limit)
            return
        except OverflowError:
            limit //= 10


def main():
    set_field_limit()

    groups = defaultdict(list)

    with STAGING_FILE.open(
        "r", encoding="utf-8-sig", newline=""
    ) as file:
        reader = csv.DictReader(file)

        for row_number, row in enumerate(reader, start=2):
            key = (row["domain"], row["text"].strip().casefold())

            groups[key].append({
                "row": row_number,
                "split": row["source_split"],
                "label": row["source_label"],
            })

    duplicate_groups = {
        key: rows for key, rows in groups.items()
        if len(rows) > 1
    }

    print("=" * 70)
    print("PUBLIC DATASET DUPLICATE AUDIT")
    print("=" * 70)

    print(f"Duplicate groups: {len(duplicate_groups)}")

    cross_split = 0
    cross_label = 0

    for (domain, text), rows in duplicate_groups.items():
        splits = {r["split"] for r in rows}
        labels = {r["label"] for r in rows}

        if len(splits) > 1:
            cross_split += 1

        if len(labels) > 1:
            cross_label += 1

    print(f"Cross-split duplicate groups: {cross_split}")
    print(f"Conflicting-label duplicate groups: {cross_label}")

    print("\nFIRST 15 DUPLICATE GROUPS")

    for index, ((domain, text), rows) in enumerate(
        duplicate_groups.items()
    ):
        if index >= 15:
            break

        print(f"\n{index + 1}. Domain: {domain}")
        print(f"Text: {text[:180]}")
        print(f"Occurrences: {rows}")

    print("\nAudit completed. No files modified.")


if __name__ == "__main__":
    main()
