
import csv
from collections import Counter
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "dataset.csv"
REVIEW_PATH = BASE_DIR / "reports" / "manual_review_dataset.csv"

REQUIRED_COLUMNS = {
    "review_type",
    "category",
    "label",
    "record_a",
    "record_b",
    "similarity",
    "matched_keywords",
    "gap_count",
    "review_reason",
    "text_a",
    "text_b"
}


def load_dataset():
    records = {}

    with DATASET_PATH.open(
        "r", encoding="utf-8-sig", newline=""
    ) as file:
        first_line = file.readline()
        file.seek(0)

        delimiter = "\t" if "\t" in first_line else ","
        reader = csv.DictReader(file, delimiter=delimiter)

        for row_number, row in enumerate(reader, start=1):
            text = (row.get("text") or "").strip()
            label = (row.get("label") or "").strip().lower()

            if text and label in {"scam", "legitimate"}:
                records[str(row_number)] = {
                    "text": text,
                    "label": label
                }

    return records


def validate_review():
    print("=" * 85)
    print("LINKSHIELD - MANUAL REVIEW CSV VALIDATION")
    print("=" * 85)

    errors = []
    warnings = []

    if not DATASET_PATH.exists():
        print(f"ERROR: Dataset not found: {DATASET_PATH}")
        return

    if not REVIEW_PATH.exists():
        print(f"ERROR: Review CSV not found: {REVIEW_PATH}")
        return

    dataset = load_dataset()

    with REVIEW_PATH.open(
        "r", encoding="utf-8-sig", newline=""
    ) as file:
        reader = csv.DictReader(file)

        if not reader.fieldnames:
            print("ERROR: Review CSV header is missing.")
            return

        missing_columns = REQUIRED_COLUMNS - set(reader.fieldnames)

        if missing_columns:
            print("ERROR: Missing columns:", sorted(missing_columns))
            return

        rows = list(reader)

    counts = Counter(
        row["review_type"] for row in rows
    )

    print(f"\nOriginal dataset records: {len(dataset)}")
    print(f"Review CSV rows: {len(rows)}")

    print("\nREVIEW ROW BREAKDOWN")
    print("-" * 85)

    for review_type, count in sorted(counts.items()):
        print(f"{review_type}: {count}")

    allowed_types = {
        "CATEGORY_MESSAGE",
        "CATEGORY_GAP",
        "SIMILAR_SCAM_PAIR"
    }

    for index, row in enumerate(rows, start=2):

        review_type = row["review_type"]
        label = row["label"]

        if review_type not in allowed_types:
            errors.append(
                f"Row {index}: Unknown review type."
            )
            continue

        if label not in {"scam", "legitimate"}:
            errors.append(
                f"Row {index}: Invalid label '{label}'."
            )

        if review_type == "CATEGORY_MESSAGE":
            record_id = row["record_a"]

            if record_id not in dataset:
                errors.append(
                    f"Row {index}: Record {record_id} "
                    "does not exist in the original dataset."
                )
                continue

            original = dataset[record_id]

            if original["label"] != label:
                errors.append(
                    f"Row {index}: Label does not match "
                    f"original record {record_id}."
                )

            if original["text"] != row["text_a"]:
                errors.append(
                    f"Row {index}: Text does not match "
                    f"original record {record_id}."
                )

        elif review_type == "CATEGORY_GAP":
            try:
                gap = int(row["gap_count"])
                if gap <= 0:
                    errors.append(
                        f"Row {index}: Gap must be positive."
                    )
            except ValueError:
                errors.append(
                    f"Row {index}: Invalid gap count."
                )

        elif review_type == "SIMILAR_SCAM_PAIR":
            first = row["record_a"]
            second = row["record_b"]

            if first not in dataset or second not in dataset:
                errors.append(
                    f"Row {index}: Similarity pair references "
                    "a missing record."
                )
                continue

            if (
                dataset[first]["label"] != "scam"
                or dataset[second]["label"] != "scam"
            ):
                errors.append(
                    f"Row {index}: Similarity pair contains "
                    "a non-scam record."
                )

            if row["text_a"] != dataset[first]["text"]:
                errors.append(
                    f"Row {index}: First pair text mismatch."
                )

            if row["text_b"] != dataset[second]["text"]:
                errors.append(
                    f"Row {index}: Second pair text mismatch."
                )

            try:
                score = float(row["similarity"])
                if not 0 <= score <= 1:
                    errors.append(
                        f"Row {index}: Similarity is outside 0-1."
                    )
            except ValueError:
                errors.append(
                    f"Row {index}: Invalid similarity score."
                )

    # Check for duplicate similarity pairs.
    pair_keys = []

    for row in rows:
        if row["review_type"] == "SIMILAR_SCAM_PAIR":
            pair_keys.append(
                tuple(sorted((
                    row["record_a"],
                    row["record_b"]
                )))
            )

    duplicate_pairs = [
        pair for pair, count in Counter(pair_keys).items()
        if count > 1
    ]

    if duplicate_pairs:
        errors.append(
            f"Found {len(duplicate_pairs)} duplicate similarity pairs."
        )

    # Check for unexpected empty text in category review rows.
    empty_category_text = sum(
        1 for row in rows
        if row["review_type"] == "CATEGORY_MESSAGE"
        and not row["text_a"].strip()
    )

    if empty_category_text:
        errors.append(
            f"{empty_category_text} category rows have empty text."
        )

    if len(dataset) == 0:
        errors.append("Original dataset contains no valid records.")

    print("\nVALIDATION RESULTS")
    print("-" * 85)

    print(f"Dataset record references checked: {len(dataset)}")
    print(f"Similarity pairs checked: {len(pair_keys)}")
    print(f"Duplicate similarity pairs: {len(duplicate_pairs)}")
    print(f"Empty category messages: {empty_category_text}")

    if warnings:
        print("\nWARNINGS:")
        for warning in warnings:
            print("-", warning)

    if errors:
        print(f"\nVALIDATION FAILED: {len(errors)} issue(s)")

        for error in errors[:30]:
            print("-", error)

        if len(errors) > 30:
            print(
                f"... and {len(errors) - 30} more issue(s)."
            )

    else:
        print("\nSUCCESS: All structural validation checks passed.")
        print("All referenced records match the original dataset.")
        print("Similarity pairs contain valid scam records.")
        print("No duplicate similarity pairs were found.")

    print("\nIMPORTANT:")
    print("- This validates CSV structure and record references.")
    print("- It does not verify category relevance or label correctness.")
    print("- No dataset, model or database was modified.")


if __name__ == "__main__":
    validate_review()
