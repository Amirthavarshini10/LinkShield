
import csv
import os

# ==========================================================
# LINKSHIELD - MULTI-LABEL DATASET PREPARATION
# ==========================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATASET_PATH = os.path.join(BASE_DIR, "ml", "dataset.csv")

OUTPUT_PATH = os.path.join(
    BASE_DIR, "ml", "category_annotation_template.csv"
)

CATEGORY_GUIDE_PATH = os.path.join(
    BASE_DIR, "ml", "scam_category_guide.csv"
)

VALID_LABELS = {"scam", "legitimate"}


# ==========================================================
# APPROVED SCAM CATEGORIES
# ==========================================================

CATEGORIES = [
    "Phishing",
    "Credential Theft",
    "Banking Fraud",
    "UPI & Payment Fraud",
    "Lottery & Prize Scams",
    "Advance Fee Scams",
    "Fake Job Scams",
    "Scholarship Scams",
    "Loan Scams",
    "Investment Scams",
    "Fake Shopping Scams",
    "Refund & Tax Scams",
    "Gift & Giveaway Scams",
    "Delivery Scams",
    "SIM & Telecom Scams",
    "Government Impersonation",
    "Threat & Urgency Scams",
    "Identity Theft",
    "Wallet & Transaction Fraud",
    "Malicious Links & QR Threats",
    "Cryptocurrency Scams",
    "Utility Impersonation",
    "Law Enforcement Impersonation",
    "Education Admission Scams",
    "Recovery Scams",
    "Remote Access & Screen Sharing Fraud",
    "Credit Card Reward Fraud"
]


# ==========================================================
# LOAD ORIGINAL DATASET
# ==========================================================

def load_dataset():

    if not os.path.exists(DATASET_PATH):
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}"
        )

    with open(
        DATASET_PATH,
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        sample = file.read(4096)
        file.seek(0)

        if not sample.strip():
            raise ValueError("Dataset is empty.")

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
            raise ValueError("Dataset headers are missing.")

        reader.fieldnames = [
            name.strip().lower()
            for name in reader.fieldnames
        ]

        required = {"text", "label"}

        missing = required - set(reader.fieldnames)

        if missing:
            raise ValueError(
                f"Missing columns: {missing}"
            )

        rows = list(reader)

    print("\nOriginal dataset loaded.")
    print(f"Total records: {len(rows)}")

    return rows


# ==========================================================
# PREPARE SCAM ANNOTATION DATASET
# ==========================================================

def prepare_annotation_dataset(rows):

    annotation_rows = []

    for row_number, row in enumerate(rows, start=2):

        text = (row.get("text") or "").strip()

        label = (row.get("label") or "").strip().lower()

        if not text:
            raise ValueError(
                f"Empty message at dataset row {row_number}"
            )

        if label not in VALID_LABELS:
            raise ValueError(
                f"Invalid label at row {row_number}: {label}"
            )

        if label == "scam":

            annotation_rows.append({
                "dataset_row": row_number,
                "text": text,
                "category_labels": "",
                "review_status": "pending"
            })

    return annotation_rows


# ==========================================================
# EXPORT ANNOTATION TEMPLATE
# ==========================================================

def export_annotation_template(annotation_rows):

    with open(
        OUTPUT_PATH,
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        fieldnames = [
            "dataset_row",
            "text",
            "category_labels",
            "review_status"
        ]

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()

        writer.writerows(annotation_rows)

    print("\nAnnotation template created:")
    print(OUTPUT_PATH)


# ==========================================================
# EXPORT CATEGORY GUIDE
# ==========================================================

def export_category_guide():

    with open(
        CATEGORY_GUIDE_PATH,
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "Category_ID",
            "Category_Name"
        ])

        for index, category in enumerate(
            CATEGORIES,
            start=1
        ):

            writer.writerow([
                index,
                category
            ])

    print("\nCategory guide created:")
    print(CATEGORY_GUIDE_PATH)


# ==========================================================
# DISPLAY SUMMARY
# ==========================================================

def display_summary(rows, annotation_rows):

    legitimate_count = sum(
        1 for row in rows
        if (row.get("label") or "").strip().lower()
        == "legitimate"
    )

    print("\n" + "=" * 65)
    print("       LINKSHIELD CATEGORY DATASET PREPARATION")
    print("=" * 65)

    print(f"Original records       : {len(rows)}")
    print(f"Scam messages           : {len(annotation_rows)}")
    print(f"Legitimate messages     : {legitimate_count}")
    print(f"Available categories    : {len(CATEGORIES)}")
    print(f"Pending annotations     : {len(annotation_rows)}")

    print("\nGenerated files:")
    print("1. category_annotation_template.csv")
    print("2. scam_category_guide.csv")

    print("\nIMPORTANT:")
    print("Category labels are intentionally left blank.")
    print("Verify each message before assigning categories.")
    print("Multiple categories can be assigned to one message.")
    print("The original dataset remains unchanged.")

    print("\n" + "=" * 65)


# ==========================================================
# MAIN
# ==========================================================

def main():

    print("\nStarting LinkShield Category Dataset Preparation...")

    try:

        rows = load_dataset()

        annotation_rows = prepare_annotation_dataset(rows)

        export_annotation_template(annotation_rows)

        export_category_guide()

        display_summary(rows, annotation_rows)

        print("\nPreparation completed successfully!")

    except Exception as error:

        print(f"\nPREPARATION FAILED: {error}")


if __name__ == "__main__":
    main()
