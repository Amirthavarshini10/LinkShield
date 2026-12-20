
import csv
import os

from ml.audit_scam_categories import CATEGORIES, find_matches

# ==========================================================
# LINKSHIELD - CATEGORY LABEL SUGGESTION
# ==========================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

INPUT_PATH = os.path.join(
    BASE_DIR, "ml", "category_annotation_template.csv"
)

OUTPUT_PATH = os.path.join(
    BASE_DIR, "ml", "category_suggestions.csv"
)


def generate_suggestions():

    if not os.path.exists(INPUT_PATH):
        raise FileNotFoundError(
            f"Annotation template not found: {INPUT_PATH}"
        )

    suggestions = []

    with open(
        INPUT_PATH,
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        for row in reader:

            text = (row.get("text") or "").strip()

            matched_categories = []

            for category, keywords in CATEGORIES.items():

                matches = find_matches(text, keywords)

                if matches:
                    matched_categories.append(category)

            suggestions.append({
                "dataset_row": row["dataset_row"],
                "text": text,
                "suggested_categories": "; ".join(
                    matched_categories
                ),
                "reviewed_categories": "",
                "review_status": "pending"
            })

    return suggestions


def export_suggestions(suggestions):

    fieldnames = [
        "dataset_row",
        "text",
        "suggested_categories",
        "reviewed_categories",
        "review_status"
    ]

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
        writer.writerows(suggestions)

    print("\nCategory suggestions exported.")
    print(OUTPUT_PATH)


def display_summary(suggestions):

    categorized = sum(
        1 for row in suggestions
        if row["suggested_categories"]
    )

    uncategorized = len(suggestions) - categorized

    print("\n" + "=" * 65)
    print("       LINKSHIELD CATEGORY SUGGESTION REPORT")
    print("=" * 65)

    print(f"Total scam messages       : {len(suggestions)}")
    print(f"Messages with suggestions : {categorized}")
    print(f"Messages without matches  : {uncategorized}")
    print(f"Pending human review      : {len(suggestions)}")

    print("\nIMPORTANT:")
    print("Suggested categories are not verified labels.")
    print("Review every message before approving its labels.")
    print("Multiple categories can be assigned to one message.")

    print("\n" + "=" * 65)


def main():

    print("\nGenerating LinkShield Category Suggestions...")

    try:

        suggestions = generate_suggestions()

        export_suggestions(suggestions)

        display_summary(suggestions)

        print("\nSuggestion generation completed!")

    except Exception as error:

        print(f"\nFAILED: {error}")


if __name__ == "__main__":
    main()
