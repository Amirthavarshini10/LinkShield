
import csv
import os
from collections import Counter

from ml.audit_scam_categories import CATEGORIES

# ==========================================================
# LINKSHIELD - ANNOTATION VALIDATION
# ==========================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

ANNOTATION_PATH = os.path.join(
    BASE_DIR, "ml", "category_review.csv"
)

SOURCE_DATASET_PATH = os.path.join(
    BASE_DIR, "ml", "dataset.csv"
)

OUTPUT_PATH = os.path.join(
    BASE_DIR, "ml", "category_training_dataset.csv"
)

ERROR_REPORT_PATH = os.path.join(
    BASE_DIR, "ml", "category_annotation_errors.csv"
)

VALID_CATEGORIES = set(CATEGORIES.keys())


# ==========================================================
# CSV READER
# ==========================================================

def read_csv_file(path):

    if not os.path.exists(path):
        raise FileNotFoundError(path)

    with open(
        path,
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        sample = file.read(4096)
        file.seek(0)

        if not sample.strip():
            raise ValueError(f"File is empty: {path}")

        first_line = sample.splitlines()[0]

        delimiter = (
            "\t"
            if first_line.count("\t") > first_line.count(",")
            else ","
        )

        reader = csv.DictReader(
            file,
            delimiter=delimiter
        )

        if not reader.fieldnames:
            raise ValueError("CSV headers are missing.")

        reader.fieldnames = [
            name.strip().lower()
            for name in reader.fieldnames
        ]

        return list(reader)


# ==========================================================
# LOAD ORIGINAL SCAM RECORDS
# ==========================================================

def load_original_scam_records():

    rows = read_csv_file(SOURCE_DATASET_PATH)

    required = {"text", "label"}

    if not rows or not required.issubset(rows[0].keys()):
        raise ValueError(
            "Original dataset must contain text and label columns."
        )

    original_records = {}

    for row_number, row in enumerate(rows, start=2):

        text = (row.get("text") or "").strip()

        label = (row.get("label") or "").strip().lower()

        if label == "scam":
            original_records[str(row_number)] = text

    return original_records


# ==========================================================
# LOAD ANNOTATIONS
# ==========================================================

def load_annotations():

    rows = read_csv_file(ANNOTATION_PATH)

    required = {
        "dataset_row",
        "text",
        "suggested_categories",
        "reviewed_categories",
        "review_status"
    }

    if not rows or not required.issubset(rows[0].keys()):
        raise ValueError(
            f"Annotation file must contain: {required}"
        )

    return rows


# ==========================================================
# VALIDATE ANNOTATIONS
# ==========================================================

def validate_annotations(rows, original_records):

    errors = []
    valid_records = []

    seen_rows = set()

    category_counts = Counter()

    for index, row in enumerate(rows, start=2):

        dataset_row = (row.get("dataset_row") or "").strip()

        text = (row.get("text") or "").strip()

        reviewed_categories = (
            row.get("reviewed_categories") or ""
        ).strip()

        review_status = (
            row.get("review_status") or ""
        ).strip().lower()

        # ----------------------------------------------
        # Check dataset row
        # ----------------------------------------------

        if not dataset_row.isdigit():

            errors.append({
                "annotation_row": index,
                "dataset_row": dataset_row,
                "error": "Invalid dataset row number"
            })

            continue

        if dataset_row in seen_rows:

            errors.append({
                "annotation_row": index,
                "dataset_row": dataset_row,
                "error": "Duplicate dataset row"
            })

            continue

        seen_rows.add(dataset_row)

        # ----------------------------------------------
        # Check source record
        # ----------------------------------------------

        if dataset_row not in original_records:

            errors.append({
                "annotation_row": index,
                "dataset_row": dataset_row,
                "error": "Record not found in original scam dataset"
            })

            continue

        if text != original_records[dataset_row]:

            errors.append({
                "annotation_row": index,
                "dataset_row": dataset_row,
                "error": "Message text differs from original dataset"
            })

            continue

        # ----------------------------------------------
        # Check review status
        # ----------------------------------------------

        if review_status != "reviewed":

            errors.append({
                "annotation_row": index,
                "dataset_row": dataset_row,
                "error": "Annotation is not marked as reviewed"
            })

            continue

        # ----------------------------------------------
        # Check category labels
        # ----------------------------------------------

        if not reviewed_categories:

            errors.append({
                "annotation_row": index,
                "dataset_row": dataset_row,
                "error": "No reviewed categories assigned"
            })

            continue

        categories = [
            category.strip()
            for category in reviewed_categories.split(";")
            if category.strip()
        ]

        if not categories:

            errors.append({
                "annotation_row": index,
                "dataset_row": dataset_row,
                "error": "Empty category list"
            })

            continue

        if len(categories) != len(set(categories)):

            errors.append({
                "annotation_row": index,
                "dataset_row": dataset_row,
                "error": "Duplicate category assigned"
            })

            continue

        invalid_categories = [
            category
            for category in categories
            if category not in VALID_CATEGORIES
        ]

        if invalid_categories:

            errors.append({
                "annotation_row": index,
                "dataset_row": dataset_row,
                "error": (
                    "Invalid categories: "
                    + "; ".join(invalid_categories)
                )
            })

            continue

        # ----------------------------------------------
        # Save valid record
        # ----------------------------------------------

        record = {
            "dataset_row": dataset_row,
            "text": text,
            "category_labels": "; ".join(categories)
        }

        for category in CATEGORIES:
            record[category] = int(category in categories)

        valid_records.append(record)

        category_counts.update(categories)

    # ----------------------------------------------
    # Check missing scam records
    # ----------------------------------------------

    for dataset_row in original_records:

        if dataset_row not in seen_rows:

            errors.append({
                "annotation_row": "",
                "dataset_row": dataset_row,
                "error": "Scam record missing from annotation file"
            })

    return valid_records, errors, category_counts


# ==========================================================
# EXPORT VALIDATION ERRORS
# ==========================================================

def export_errors(errors):

    with open(
        ERROR_REPORT_PATH,
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "annotation_row",
                "dataset_row",
                "error"
            ]
        )

        writer.writeheader()
        writer.writerows(errors)


# ==========================================================
# EXPORT TRAINING DATASET
# ==========================================================

def export_training_dataset(records):

    fieldnames = [
        "dataset_row",
        "text",
        "category_labels"
    ] + list(CATEGORIES.keys())

    with open(
        OUTPUT_PATH,
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(records)


# ==========================================================
# DISPLAY SUMMARY
# ==========================================================

def display_summary(
    original_count,
    annotation_count,
    valid_records,
    errors,
    category_counts
):

    print("\n" + "=" * 70)
    print("       LINKSHIELD ANNOTATION VALIDATION REPORT")
    print("=" * 70)

    print(f"\nOriginal scam records : {original_count}")
    print(f"Annotation records    : {annotation_count}")
    print(f"Valid annotations     : {len(valid_records)}")
    print(f"Validation errors     : {len(errors)}")

    print("\nCATEGORY DISTRIBUTION")
    print("-" * 70)

    for category in CATEGORIES:

        print(
            f"{category:<43} "
            f"{category_counts.get(category, 0)}"
        )

    print("\n" + "-" * 70)

    if errors:

        print("VALIDATION FAILED")

        print("\nPlease correct the annotation errors.")
        print(f"Error report: {ERROR_REPORT_PATH}")

    else:

        print("VALIDATION SUCCESSFUL")

        print("\nVerified training dataset created.")
        print(OUTPUT_PATH)

    print("\n" + "=" * 70)


# ==========================================================
# MAIN
# ==========================================================

def main():

    print("\nStarting LinkShield Annotation Validation...")

    try:

        original_records = load_original_scam_records()

        annotation_rows = load_annotations()

        valid_records, errors, category_counts = (
            validate_annotations(
                annotation_rows,
                original_records
            )
        )

        export_errors(errors)

        if not errors:

            export_training_dataset(valid_records)

        display_summary(
            len(original_records),
            len(annotation_rows),
            valid_records,
            errors,
            category_counts
        )

    except Exception as error:

        print(f"\nVALIDATION FAILED: {error}")


if __name__ == "__main__":
    main()
