
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

SOURCE_FILE = (
    BASE_DIR
    / "external_sources"
    / "difraud"
    / "difraud_staging.csv"
)

DOMAINS = ["sms", "phishing", "job_scams"]
LABELS = ["0", "1"]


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
    record_counts = Counter()
    split_counts = Counter()

    print("=" * 75)
    print("LINKSHIELD GROUP SPLIT FEASIBILITY AUDIT")
    print("=" * 75)

    with SOURCE_FILE.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        for row in reader:
            domain = row["domain"]
            label = row["source_label"]
            text = row["text"].strip().casefold()

            if not text:
                continue

            key = (domain, text)

            groups[key].append({
                "label": label,
                "split": row["source_split"]
            })

            record_counts[(domain, label)] += 1
            split_counts[(domain, row["source_split"])] += 1

    group_counts = Counter()
    size_distributions = defaultdict(Counter)
    conflicting_groups = []
    original_split_overlap = 0

    for (domain, text), records in groups.items():

        labels = {record["label"] for record in records}
        original_splits = {
            record["split"] for record in records
        }

        if len(labels) > 1:
            conflicting_groups.append((domain, text))

        label = records[0]["label"]

        group_counts[(domain, label)] += 1
        size_distributions[(domain, label)][len(records)] += 1

        if len(original_splits) > 1:
            original_split_overlap += 1

    print("\nDOMAIN AND LABEL DISTRIBUTION")
    print("-" * 75)

    for domain in DOMAINS:
        print(f"\n{domain.upper()}")

        for label in LABELS:
            records = record_counts[(domain, label)]
            groups_count = group_counts[(domain, label)]

            print(
                f"Label {label}: "
                f"{records} records | "
                f"{groups_count} unique groups"
            )

            distribution = size_distributions[(domain, label)]

            if distribution:
                print("  Group sizes:", dict(sorted(distribution.items())))

            if groups_count < 3:
                print(
                    "  WARNING: Fewer than 3 independent groups. "
                    "A three-way split is not feasible."
                )

    print("\nTOTAL GROUP INFORMATION")
    print("-" * 75)

    total_records = sum(record_counts.values())
    total_groups = len(groups)

    print(f"Total records: {total_records}")
    print(f"Unique exact-text groups: {total_groups}")
    print(f"Duplicate groups: {sum(1 for g in groups.values() if len(g) > 1)}")
    print(f"Groups crossing original splits: {original_split_overlap}")
    print(f"Conflicting-label groups: {len(conflicting_groups)}")

    overall_sizes = Counter(len(records) for records in groups.values())

    print("\nOVERALL GROUP SIZE DISTRIBUTION")
    for size, count in sorted(overall_sizes.items()):
        print(f"Group size {size}: {count} groups")

    largest_group = max(overall_sizes) if overall_sizes else 0
    print(f"\nLargest group size: {largest_group}")

    print("\nORIGINAL SPLIT COUNTS")
    for domain in DOMAINS:
        print(f"\n{domain}:")
        for split in ["train", "validation", "test"]:
            print(
                f"  {split}: "
                f"{split_counts[(domain, split)]}"
            )

    if conflicting_groups:
        print("\nCONFLICTING GROUP EXAMPLES")

        for domain, text in conflicting_groups[:5]:
            print(f"{domain}: {text[:200]}")

    print("\nAUDIT COMPLETED")
    print("Read-only: no datasets, models or database modified.")
    print("=" * 75)


if __name__ == "__main__":
    main()
