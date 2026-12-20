
import csv
from pathlib import Path

from ml.audit_scam_categories import (
    CATEGORIES as SCAM_CATEGORIES,
    load_dataset,
    find_matches
)

from ml.audit_legitimate_categories import (
    CATEGORIES as LEGITIMATE_CATEGORIES
)

from ml.audit_scam_similarity import (
    run_audit as run_scam_similarity
)


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "reports"
OUTPUT_PATH = OUTPUT_DIR / "manual_review_dataset.csv"

TARGET_PER_CLASS = 100


# Primary category priorities for scam messages.
# Specific fraud scenarios take priority over broader indicators.
SCAM_PRIORITY = [
    "QR code threats",
    "Delivery and courier fraud",
    "Fake job and recruitment",
    "Phishing and account security",
    "Fake shopping and e-commerce",
    "Malicious links and URLs",
    "Financial and payment fraud"
]


# Primary category priorities for legitimate messages.
# Ordinary financial notifications should not be classified
# primarily as job or phishing activity just because of overlap.
LEGITIMATE_PRIORITY = [
    "Financial and payment fraud",
    "Phishing and account security",
    "Fake job and recruitment",
    "Fake shopping and e-commerce",
    "Delivery and courier fraud",
    "Malicious links and URLs",
    "QR code threats"
]


def validate_categories():
    scam_names = set(SCAM_CATEGORIES)
    legitimate_names = set(LEGITIMATE_CATEGORIES)

    if scam_names != legitimate_names:
        raise ValueError(
            "Category names do not match between the scam "
            "and legitimate audit files."
        )

    if set(SCAM_PRIORITY) != scam_names:
        raise ValueError(
            "SCAM_PRIORITY must contain every category exactly once."
        )

    if set(LEGITIMATE_PRIORITY) != legitimate_names:
        raise ValueError(
            "LEGITIMATE_PRIORITY must contain every category exactly once."
        )


def get_category_matches(record):
    """
    Find all matching categories for one dataset record.

    Returns:
        {
            category_name: [matched rule names]
        }
    """

    label = record["label"]

    if label == "scam":
        category_rules = SCAM_CATEGORIES
    elif label == "legitimate":
        category_rules = LEGITIMATE_CATEGORIES
    else:
        return {}

    category_matches = {}

    for category, rules in category_rules.items():
        matches = find_matches(record["text"], rules)

        if matches:
            category_matches[category] = matches

    return category_matches


def assign_primary_and_secondary(record, category_matches):
    """
    Assign exactly one primary category when matches exist.

    All remaining matched categories are retained as secondary tags.
    No match means Uncategorized.
    """

    if not category_matches:
        return {
            "primary_category": "Uncategorized",
            "secondary_categories": [],
            "matched_categories": []
        }

    if record["label"] == "scam":
        priority = SCAM_PRIORITY
    else:
        priority = LEGITIMATE_PRIORITY

    matched_categories = [
        category
        for category in priority
        if category in category_matches
    ]

    primary = matched_categories[0]
    secondary = matched_categories[1:]

    return {
        "primary_category": primary,
        "secondary_categories": secondary,
        "matched_categories": matched_categories
    }


def build_category_review_rows(records):
    review_rows = []
    category_summary = {}

    primary_summary = {
        "scam": {},
        "legitimate": {}
    }

    matched_record_count = {
        "scam": 0,
        "legitimate": 0
    }

    uncategorized_count = {
        "scam": 0,
        "legitimate": 0
    }

    for category in SCAM_CATEGORIES:
        category_summary[category] = {
            "scam": 0,
            "legitimate": 0
        }

    for record in records:
        category_matches = get_category_matches(record)

        assignment = assign_primary_and_secondary(
            record,
            category_matches
        )

        label = record["label"]

        if not category_matches:
            uncategorized_count[label] += 1
            continue

        matched_record_count[label] += 1

        primary = assignment["primary_category"]
        secondary = assignment["secondary_categories"]

        primary_summary[label][primary] = (
            primary_summary[label].get(primary, 0) + 1
        )

        for category in category_matches:
            category_summary[category][label] += 1

        matched_rules = []

        for category, rules in category_matches.items():
            matched_rules.append(
                f"{category}: {', '.join(rules)}"
            )

        review_rows.append({
            "review_type": "CATEGORY_MESSAGE",
            "category": primary,
            "primary_category": primary,
            "secondary_categories": "; ".join(secondary),
            "all_matched_categories": "; ".join(
                assignment["matched_categories"]
            ),
            "label": label,
            "record_a": record["record"],
            "record_b": "",
            "similarity": "",
            "matched_keywords": " | ".join(matched_rules),
            "gap_count": "",
            "review_reason": (
                "Primary category assigned using the configured "
                "priority order. Secondary categories preserve "
                "all additional contextual matches. "
                "Manual review is still required."
            ),
            "text_a": record["text"],
            "text_b": ""
        })

    return (
        review_rows,
        category_summary,
        primary_summary,
        matched_record_count,
        uncategorized_count
    )


def add_category_gap_rows(category_summary):
    gap_rows = []

    total_scam_gaps = 0
    total_legitimate_gaps = 0

    for category, counts in category_summary.items():

        for label in ("scam", "legitimate"):
            gap = max(
                0,
                TARGET_PER_CLASS - counts[label]
            )

            if gap == 0:
                continue

            if label == "scam":
                total_scam_gaps += gap
            else:
                total_legitimate_gaps += gap

            gap_rows.append({
                "review_type": "CATEGORY_GAP",
                "category": category,
                "primary_category": "",
                "secondary_categories": "",
                "all_matched_categories": "",
                "label": label,
                "record_a": "",
                "record_b": "",
                "similarity": "",
                "matched_keywords": "",
                "gap_count": gap,
                "review_reason": (
                    "Provisional planning estimate only. "
                    "This is not a verified sample requirement. "
                    "Review category coverage before collecting data."
                ),
                "text_a": "",
                "text_b": ""
            })

    return gap_rows, total_scam_gaps, total_legitimate_gaps


def add_similarity_rows(similarity, scam_records):
    similarity_rows = []

    scam_text_by_record = {
        item["record"]: item["text"]
        for item in scam_records
    }

    for pair in similarity["pairs"]:
        record_a = pair["record_a"]
        record_b = pair["record_b"]

        if record_a not in scam_text_by_record:
            continue

        if record_b not in scam_text_by_record:
            continue

        similarity_rows.append({
            "review_type": "SIMILAR_SCAM_PAIR",
            "category": "Manual category review",
            "primary_category": "",
            "secondary_categories": "",
            "all_matched_categories": "",
            "label": "scam",
            "record_a": record_a,
            "record_b": record_b,
            "similarity": round(pair["similarity"], 4),
            "matched_keywords": "; ".join(
                pair["shared_words"]
            ),
            "gap_count": "",
            "review_reason": (
                "Similarity candidate. Manually review whether "
                "the messages are meaningful variations or duplicates."
            ),
            "text_a": scam_text_by_record[record_a],
            "text_b": scam_text_by_record[record_b]
        })

    return similarity_rows


def print_summary(
    records,
    category_summary,
    primary_summary,
    matched_record_count,
    uncategorized_count,
    total_scam_gaps,
    total_legitimate_gaps,
    similarity_count,
    review_row_count
):
    scam_count = sum(
        1 for item in records if item["label"] == "scam"
    )

    legitimate_count = sum(
        1 for item in records if item["label"] == "legitimate"
    )

    print("=" * 90)
    print("LINKSHIELD - PRIMARY CATEGORY REVIEW")
    print("=" * 90)

    print(f"Total dataset records: {len(records)}")
    print(f"Scam records: {scam_count}")
    print(f"Legitimate records: {legitimate_count}")

    print("\nCATEGORY MATCH SUMMARY")
    print("-" * 90)

    for category, counts in category_summary.items():
        print(f"\n{category}")
        print(f"  Scam matches: {counts['scam']}")
        print(f"  Legitimate matches: {counts['legitimate']}")

    print("\nPRIMARY CATEGORY SUMMARY")
    print("-" * 90)

    for label in ("scam", "legitimate"):
        print(f"\n{label.upper()}")

        for category in (
            SCAM_PRIORITY if label == "scam"
            else LEGITIMATE_PRIORITY
        ):
            count = primary_summary[label].get(category, 0)

            print(f"  {category}: {count}")

        print(
            f"  Uncategorized: {uncategorized_count[label]}"
        )

        print(
            f"  Records with a primary category: "
            f"{matched_record_count[label]}"
        )

    print("\nPLANNING GAPS")
    print("-" * 90)
    print(f"Provisional scam gaps: {total_scam_gaps}")
    print(f"Provisional legitimate gaps: {total_legitimate_gaps}")

    print("\nREVIEW SUMMARY")
    print("-" * 90)
    print(f"Similar scam pairs: {similarity_count}")
    print(f"Review CSV rows: {review_row_count}")

    print("\nCSV saved to:")
    print(OUTPUT_PATH)

    print("\nDATA SAFETY")
    print("-" * 90)
    print("Dataset modified: NO")
    print("Production model modified: NO")
    print("Model JSON modified: NO")
    print("SQLite database modified: NO")

    print("\nIMPORTANT:")
    print("- Primary categories follow a configurable priority order.")
    print("- Secondary categories preserve overlapping matches.")
    print("- Uncategorized records are not forcibly assigned.")
    print("- All assignments remain candidates for manual validation.")
    print("- Planning gaps are not verified data requirements.")


def generate_review():
    validate_categories()

    records = load_dataset()

    scam_records = [
        item for item in records
        if item["label"] == "scam"
    ]

    (
        category_rows,
        category_summary,
        primary_summary,
        matched_record_count,
        uncategorized_count
    ) = build_category_review_rows(records)

    gap_rows, scam_gaps, legitimate_gaps = (
        add_category_gap_rows(category_summary)
    )

    similarity = run_scam_similarity(verbose=False)

    similarity_rows = add_similarity_rows(
        similarity,
        scam_records
    )

    review_rows = (
        category_rows
        + gap_rows
        + similarity_rows
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "review_type",
        "category",
        "primary_category",
        "secondary_categories",
        "all_matched_categories",
        "label",
        "record_a",
        "record_b",
        "similarity",
        "matched_keywords",
        "gap_count",
        "review_reason",
        "text_a",
        "text_b"
    ]

    with OUTPUT_PATH.open(
        "w", encoding="utf-8-sig", newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(review_rows)

    print_summary(
        records=records,
        category_summary=category_summary,
        primary_summary=primary_summary,
        matched_record_count=matched_record_count,
        uncategorized_count=uncategorized_count,
        total_scam_gaps=scam_gaps,
        total_legitimate_gaps=legitimate_gaps,
        similarity_count=len(similarity["pairs"]),
        review_row_count=len(review_rows)
    )


if __name__ == "__main__":
    generate_review()
