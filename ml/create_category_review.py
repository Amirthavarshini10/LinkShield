
import csv
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

INPUT_FILE = BASE_DIR / "category_suggestions.csv"
OUTPUT_FILE = BASE_DIR / "category_review.csv"

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"Input file not found: {INPUT_FILE}"
    )

with INPUT_FILE.open(
    "r", encoding="utf-8-sig", newline=""
) as file:
    reader = csv.DictReader(file)
    records = list(reader)

if not records:
    raise ValueError("No annotation records found.")

required_columns = {
    "dataset_row",
    "text",
    "suggested_categories",
    "reviewed_categories",
    "review_status",
}

missing = required_columns - set(records[0].keys())

if missing:
    raise ValueError(
        f"Missing required columns: {missing}"
    )

with OUTPUT_FILE.open(
    "w", encoding="utf-8-sig", newline=""
) as file:
    writer = csv.DictWriter(
        file,
        fieldnames=[
            "dataset_row",
            "text",
            "suggested_categories",
            "reviewed_categories",
            "review_status",
        ],
    )

    writer.writeheader()

    for record in records:
        writer.writerow({
            "dataset_row": record["dataset_row"],
            "text": record["text"],
            "suggested_categories": record["suggested_categories"],
            "reviewed_categories": "",
            "review_status": "pending",
        })

print("=" * 55)
print("LINKSHIELD CATEGORY REVIEW FILE")
print("=" * 55)
print("Total records:", len(records))
print("Pending reviews:", len(records))
print("Output:", OUTPUT_FILE)
print("\nReview file created successfully!")
