
import csv
import sys
from collections import defaultdict
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

SOURCE_FILE = (
    BASE_DIR / "external_sources" / "difraud"
    / "difraud_staging.csv"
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

    groups = defaultdict(list)

    with SOURCE_FILE.open(
        "r", encoding="utf-8-sig", newline=""
    ) as file:
        reader = csv.DictReader(file)

        for row in reader:
            text = row["text"].strip().casefold()

            if not text:
                continue

            groups[text].append({
                "domain": row["domain"],
                "split": row["source_split"],
                "label": row["source_label"],
            })

    duplicates = {
        text: records
        for text, records in groups.items()
        if len(records) > 1
    }

    cross_domain = 0
    cross_split = 0
    conflicting_labels = 0

    print("=" * 70)
    print("GLOBAL DUPLICATE AUDIT")
    print("=" * 70)

    for records in duplicates.values():
        domains = {r["domain"] for r in records}
        splits = {r["split"] for r in records}
        labels = {r["label"] for r in records}

        if len(domains) > 1:
            cross_domain += 1

        if len(splits) > 1:
            cross_split += 1

        if len(labels) > 1:
            conflicting_labels += 1

    print(f"Duplicate text groups: {len(duplicates)}")
    print(f"Cross-domain duplicate groups: {cross_domain}")
    print(f"Cross-split duplicate groups: {cross_split}")
    print(f"Conflicting-label duplicate groups: {conflicting_labels}")

    print("\nFIRST 10 CROSS-DOMAIN GROUPS")

    shown = 0

    for text, records in duplicates.items():
        domains = {r["domain"] for r in records}

        if len(domains) > 1:
            shown += 1
            print(f"\n{shown}. {text[:200]}")
            print(records)

            if shown == 10:
                break

    print("\nAudit completed. No files modified.")
    print("=" * 70)


if __name__ == "__main__":
    main()
