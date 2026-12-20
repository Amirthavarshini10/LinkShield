
import csv
import hashlib
import random
import sys
from collections import defaultdict, Counter
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

SOURCE_FILE = (
    BASE_DIR / "external_sources" / "difraud"
    / "difraud_staging.csv"
)

OUTPUT_FILE = (
    BASE_DIR / "external_sources" / "difraud"
    / "difraud_group_aware_development.csv"
)

SEED = 42

RATIOS = {
    "train": 0.70,
    "validation": 0.15,
    "test": 0.15,
}

SPLITS = ["train", "validation", "test"]


def set_csv_limit():
    limit = sys.maxsize

    while True:
        try:
            csv.field_size_limit(limit)
            return
        except OverflowError:
            limit //= 10


def load_groups():
    groups = defaultdict(list)

    with SOURCE_FILE.open(
        "r", encoding="utf-8-sig", newline=""
    ) as file:

        reader = csv.DictReader(file)

        for row in reader:
            domain = row["domain"]
            label = row["source_label"]
            normalized_text = row["text"].strip().casefold()

            if not normalized_text:
                raise ValueError("Empty text encountered.")

            key = (domain, label, normalized_text)
            groups[key].append(row)

    return groups


def allocate_groups(groups):
    rng = random.Random(SEED)

    strata = defaultdict(list)

    for key, records in groups.items():
        domain, label, text = key
        strata[(domain, label)].append((key, records))

    assignments = {}

    for stratum in sorted(strata):
        items = strata[stratum]

        total_records = sum(
            len(records) for _, records in items
        )

        targets = {
            split: total_records * RATIOS[split]
            for split in SPLITS
        }

        current = {split: 0 for split in SPLITS}

        # Randomize ties while retaining largest-first allocation.
        rng.shuffle(items)
        items.sort(key=lambda item: len(item[1]), reverse=True)

        for key, records in items:
            size = len(records)

            def allocation_cost(candidate):
                cost = 0

                for split in SPLITS:
                    projected = current[split]

                    if split == candidate:
                        projected += size

                    difference = (
                        projected - targets[split]
                    )

                    cost += (
                        difference / targets[split]
                    ) ** 2

                return cost

            chosen_split = min(
                SPLITS,
                key=allocation_cost
            )

            assignments[key] = chosen_split
            current[chosen_split] += size

    return assignments


def main():
    set_csv_limit()

    print("=" * 75)
    print("LINKSHIELD GROUP-AWARE PUBLIC DATASET SPLIT")
    print("=" * 75)

    if OUTPUT_FILE.exists():
        print("[STOPPED] Output already exists.")
        print("No existing file was overwritten.")
        return

    groups = load_groups()
    assignments = allocate_groups(groups)

    output_fields = [
        "text",
        "domain",
        "source_label",
        "source_split",
        "source_name",
        "proposed_task",
        "proposed_label",
        "review_status",
        "group_id",
        "new_split",
    ]

    record_counts = Counter()
    group_counts = Counter()
    output_records = []

    for key, records in groups.items():
        domain, label, normalized_text = key
        new_split = assignments[key]

        group_id = hashlib.sha256(
            f"{domain}|{normalized_text}".encode("utf-8")
        ).hexdigest()[:16]

        for original in records:
            row = dict(original)
            row["group_id"] = group_id
            row["new_split"] = new_split

            output_records.append(row)

            record_counts[(domain, label, new_split)] += 1
            group_counts[(domain, label, new_split)] += (
                1 if len(records) > 0 else 0
            )

    # Write only after all groups have been allocated.
    with OUTPUT_FILE.open(
        "w", encoding="utf-8-sig", newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=output_fields
        )

        writer.writeheader()
        writer.writerows(output_records)

    print(f"\nUnique groups: {len(groups)}")
    print(f"Total records: {len(output_records)}")

    print("\nSPLIT DISTRIBUTION")
    print("-" * 75)

    for domain in sorted({
        key[0] for key in groups
    }):
        print(f"\n{domain.upper()}")

        for split in SPLITS:
            total = sum(
                record_counts[(domain, label, split)]
                for label in ("0", "1")
            )

            print(f"  {split}: {total} records")

            for label in ("0", "1"):
                count = record_counts[
                    (domain, label, split)
                ]

                print(
                    f"    Label {label}: {count}"
                )

    # Verify that each group has exactly one assigned split.
    group_splits = defaultdict(set)

    for key, split in assignments.items():
        group_splits[key].add(split)

    crossing_groups = sum(
        len(splits) > 1
        for splits in group_splits.values()
    )

    print("\nFINAL CHECKS")
    print("-" * 75)
    print(f"Groups crossing new splits: {crossing_groups}")
    print(f"Unassigned groups: {len(groups) - len(assignments)}")
    print(f"Output records: {len(output_records)}")

    print(f"\nSaved to: {OUTPUT_FILE}")
    print("\nOriginal staging dataset unchanged.")
    print("Original public source files unchanged.")
    print("Original models and SQLite database unchanged.")
    print("=" * 75)


if __name__ == "__main__":
    main()
