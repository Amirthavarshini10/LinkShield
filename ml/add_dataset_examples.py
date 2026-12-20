
import csv
import os
import tempfile
from pathlib import Path
from collections import Counter


BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "dataset.csv"


# --------------------------------------------------
# NEW SCAM MESSAGES (20)
# --------------------------------------------------

NEW_EXAMPLES = [
    # Banking and payment scams
    ("Your bank account will be frozen tonight unless you verify your details through this link", "scam"),
    ("A suspicious transfer was detected share your banking OTP with our verification officer", "scam"),
    ("Your UPI account has been selected for a cashback reward enter your PIN to claim it", "scam"),
    ("Your debit card refund is pending provide your CVV to complete the transaction", "scam"),

    # Recruitment scams
    ("Congratulations your resume is selected pay the refundable interview processing fee today", "scam"),
    ("Work remotely for an international company earn a high salary after paying the joining deposit", "scam"),
    ("Your appointment letter is ready transfer the recruitment fee to confirm your position", "scam"),
    ("You are selected for a government vacancy without an examination pay the confirmation charge", "scam"),

    # Education and scholarship scams
    ("Your scholarship amount is approved send your Aadhaar OTP to release the payment", "scam"),
    ("Pay the scholarship registration fee immediately to receive your guaranteed student grant", "scam"),
    ("Your university admission is confirmed transfer the seat blocking amount to this personal account", "scam"),
    ("Claim your education benefit by submitting your bank password through this verification page", "scam"),

    # Utility scams
    ("Your electricity meter will be disconnected today pay the overdue bill using this unknown link", "scam"),
    ("Your gas connection is suspended share your payment details to restore the service immediately", "scam"),
    ("Your mobile SIM will expire tonight send your OTP to avoid permanent deactivation", "scam"),
    ("Pay the pending electricity verification charge to prevent legal action against your connection", "scam"),

    # Shopping and delivery scams
    ("Your parcel is held at the warehouse pay the release fee through this link immediately", "scam"),
    ("Your online shopping refund is approved enter your card details to receive the amount", "scam"),
    ("You have won an exclusive shopping voucher pay a small activation fee to unlock it", "scam"),
    ("Your delivery failed provide your banking password to schedule another delivery", "scam"),

    # --------------------------------------------------
    # NEW LEGITIMATE MESSAGES (20)
    # --------------------------------------------------

    # Banking and payments
    ("Your monthly account statement is available in the bank's official mobile application", "legitimate"),
    ("Your debit card payment was completed successfully and the transaction receipt is available", "legitimate"),
    ("The salary amount has been credited to your registered bank account", "legitimate"),
    ("Your electricity bill payment receipt has been generated successfully", "legitimate"),

    # Recruitment and employment
    ("Thank you for attending the technical interview the recruitment team will share an update soon", "legitimate"),
    ("The company has scheduled your next interview round for Monday morning", "legitimate"),
    ("Please upload your updated resume through the company's official careers portal", "legitimate"),
    ("Your internship application is currently under review by the placement department", "legitimate"),

    # Education
    ("The college has published the revised semester examination timetable on the student portal", "legitimate"),
    ("Your scholarship application has been received and is awaiting document verification", "legitimate"),
    ("The department meeting regarding project submissions will take place tomorrow", "legitimate"),
    ("Your semester fee receipt is available for download from the college portal", "legitimate"),

    # Utilities
    ("Your electricity bill for this month is ready and can be viewed through the official service portal", "legitimate"),
    ("The scheduled water supply maintenance work will be completed by this evening", "legitimate"),
    ("Your mobile recharge was successful and the updated validity is available in your account", "legitimate"),
    ("Your broadband service request has been registered and the support team will contact you", "legitimate"),

    # Shopping and delivery
    ("Your online order has been dispatched and the tracking information is available in your account", "legitimate"),
    ("Your parcel has reached the local delivery centre and is scheduled for delivery tomorrow", "legitimate"),
    ("The refund for your returned product has been processed to the original payment method", "legitimate"),
    ("Thank you for shopping with us your order invoice is available in your registered email", "legitimate"),
]


def normalize_text(text):
    """Normalize text for duplicate checking."""
    return " ".join(text.strip().lower().split())


def load_dataset():
    """Load and validate the existing dataset."""

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}"
        )

    with DATASET_PATH.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        first_line = file.readline()
        file.seek(0)

        delimiter = "\t" if "\t" in first_line else ","

        reader = csv.DictReader(
            file,
            delimiter=delimiter
        )

        if not reader.fieldnames:
            raise ValueError("Dataset header is missing.")

        if not {"text", "label"}.issubset(reader.fieldnames):
            raise ValueError(
                "Dataset must contain text and label columns."
            )

        rows = list(reader)

        for row_number, row in enumerate(rows, start=2):

            text = (row.get("text") or "").strip()
            label = (row.get("label") or "").strip().lower()

            if not text:
                raise ValueError(
                    f"Empty message found at row {row_number}."
                )

            if label not in {"scam", "legitimate"}:
                raise ValueError(
                    f"Invalid label at row {row_number}: {label}"
                )

        return rows, delimiter, reader.fieldnames


def validate_new_examples():
    """Validate the new examples before modifying the dataset."""

    if not NEW_EXAMPLES:
        raise ValueError("No new examples provided.")

    seen = set()
    counts = Counter()

    for text, label in NEW_EXAMPLES:

        if not isinstance(text, str) or not text.strip():
            raise ValueError("A new message is empty.")

        if label not in {"scam", "legitimate"}:
            raise ValueError(f"Invalid new label: {label}")

        normalized = normalize_text(text)

        if normalized in seen:
            raise ValueError(
                f"Duplicate found in new examples: {text}"
            )

        seen.add(normalized)
        counts[label] += 1

    if counts["scam"] != 20 or counts["legitimate"] != 20:
        raise ValueError(
            "The batch must contain exactly 20 scam "
            "and 20 legitimate messages."
        )

    return counts


def append_examples():
    """Append only new, validated examples safely."""

    rows, delimiter, fieldnames = load_dataset()

    new_counts = validate_new_examples()

    existing_messages = {
        normalize_text(row["text"])
        for row in rows
    }

    examples_to_add = []

    for text, label in NEW_EXAMPLES:

        if normalize_text(text) in existing_messages:
            print("Skipped existing message:", text)
            continue

        examples_to_add.append({
            "text": text,
            "label": label
        })

    if not examples_to_add:
        print("\nNo new messages to add.")
        return

    # Preserve all original columns and records.
    updated_rows = rows + examples_to_add

    # Write to a temporary file first.
    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            suffix=".tmp",
            prefix="linkshield_dataset_",
            dir=BASE_DIR,
            delete=False
        ) as temp_file:

            temp_path = Path(temp_file.name)

            writer = csv.DictWriter(
                temp_file,
                fieldnames=fieldnames,
                delimiter=delimiter,
                extrasaction="ignore"
            )

            writer.writeheader()
            writer.writerows(updated_rows)

        # Replace only after the temporary file is written.
        os.replace(temp_path, DATASET_PATH)

    finally:
        if temp_path and temp_path.exists():
            temp_path.unlink()

    final_counts = Counter(
        row["label"].strip().lower()
        for row in updated_rows
    )

    added_counts = Counter(
        row["label"]
        for row in examples_to_add
    )

    print("\n" + "=" * 55)
    print("       LINKSHIELD DATASET IMPROVEMENT")
    print("=" * 55)

    print("\nBEFORE UPDATE")
    print("Total samples:", len(rows))

    print("\nNEW MESSAGES ADDED")
    print("Scam messages:", added_counts["scam"])
    print("Legitimate messages:", added_counts["legitimate"])
    print("Total added:", len(examples_to_add))

    print("\nAFTER UPDATE")
    print("Total samples:", len(updated_rows))
    print("Scam samples:", final_counts["scam"])
    print("Legitimate samples:", final_counts["legitimate"])

    print("\nDataset saved:", DATASET_PATH)
    print("Backup file was not modified.")
    print("\nDataset update completed successfully!")
    print("=" * 55)


if __name__ == "__main__":
    append_examples()
