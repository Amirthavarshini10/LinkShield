
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "external_sources" / "difraud"

SOURCE_FILE = DATA_DIR / "difraud_staging.csv"
SPLIT_FILE = DATA_DIR / "difraud_group_aware_development.csv"

SPLITS = {"train", "validation", "test"}


def set_csv_limit():
    limit = sys.maxsize
    while True:
        try:
            csv.field_size_limit(limit)
            return
        except OverflowError:
            limit //= 10


def read_csv(path):
    with path.open(
        "r", encoding="utf-8-sig", newline=""
    ) as file:
        return list(csv.DictReader(file))


def main():
    set_csv_limit()

    print("=" * 75)
    print("INDEPENDENT GROUP-AWARE SPLIT VERIFICATION")
    print("=" * 75)

    if not SOURCE_FILE.exists() or not SPLIT_FILE.exists():
        print("[FAILED] Required file is missing.")
        return

    source = read_csv(SOURCE_FILE)
    output = read_csv(SPLIT_FILE)

    source_fields = [
        "text", "domain", "source_label", "source_split",
        "source_name", "proposed_task", "proposed_label",
        "review_status"
    ]

    required_output_fields = set(source_fields + [
        "group_id", "new_split"
    ])

    if not output or not required_output_fields.issubset(output[0]):
        print("[FAILED] Output columns are missing.")
        return

    source_rows = Counter(
        tuple(row[field] for field in source_fields)
        for row in source
    )

    output_rows = Counter(
        tuple(row[field] for field in source_fields)
        for row in output
    )

    exact_records_match = source_rows == output_rows

    group_splits = defaultdict(set)
    group_ids = defaultdict(set)
    counts = Counter()
    invalid_rows = 0

    for row in output:
        text = row["text"].strip().casefold()
        domain = row["domain"]
        label = row["source_label"]
        split = row["new_split"]
        group_id = row["group_id"]

        if not text or split not in SPLITS or label not in ("0", "1"):
            invalid_rows += 1
            continue

        key = (domain, text)
        group_splits[key].add(split)
        group_ids[key].add(group_id)
        counts[(domain, label, split)] += 1

    crossing_groups = sum(
        len(splits) > 1
        for splits in group_splits.values()
    )

    inconsistent_ids = sum(
        len(ids) != 1
        for ids in group_ids.values()
    )

    expected_groups = len(group_splits)

    checks = {
        "All source records preserved exactly once": exact_records_match,
        "No invalid output rows": invalid_rows == 0,
        "No duplicate group crosses partitions": crossing_groups == 0,
        "Every group has one group ID": inconsistent_ids == 0,
        "All three splits are represented": {
            split for _, _, split in counts
        } == SPLITS,
    }

    print(f"\nSource records: {len(source)}")
    print(f"Output records: {len(output)}")
    print(f"Unique exact-text groups: {expected_groups}")
    print(f"Invalid rows: {invalid_rows}")
    print(f"Groups crossing splits: {crossing_groups}")
    print(f"Groups with inconsistent IDs: {inconsistent_ids}")

    print("\nDOMAIN / LABEL / SPLIT COUNTS")
    for domain in ("sms", "phishing", "job_scams"):
        print(f"\n{domain.upper()}")

        for label in ("0", "1"):
            for split in ("train", "validation", "test"):
                print(
                    f"  Label {label}, {split}: "
                    f"{counts[(domain, label, split)]}"
                )

    print("\nVERIFICATION CHECKS")
    for description, passed in checks.items():
        print(f"[{'PASS' if passed else 'FAIL'}] {description}")

    print("\n" + "=" * 75)

    if all(checks.values()):
        print("ALL CHECKS PASSED")
    else:
        print("VERIFICATION FAILED - DO NOT USE FOR TRAINING")

    print("Read-only verification. No files modified.")
    print("=" * 75)


if __name__ == "__main__":
    main()
