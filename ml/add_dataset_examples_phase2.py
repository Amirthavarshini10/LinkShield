
import csv
import shutil
from datetime import datetime
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "dataset.csv"

# ---------------------------------------------------------
# PHASE 2: CONTEXT-AWARE DATASET EXAMPLES
# 8 legitimate + 8 scam examples in each category.
# ---------------------------------------------------------

EXAMPLES = [

    # DELIVERY: LEGITIMATE
    ("Your parcel has reached the local delivery hub and is scheduled for delivery today.", "legitimate"),
    ("The delivery partner attempted delivery but could not reach your address. A new attempt is scheduled.", "legitimate"),
    ("Your order has been dispatched. You can view its progress in the official shopping app.", "legitimate"),
    ("Your delivery executive will contact you when they are near your registered address.", "legitimate"),
    ("The courier service has recorded your delivery preference for the next business day.", "legitimate"),
    ("Your package was delivered successfully and the delivery status is available in your order history.", "legitimate"),
    ("Your shipment is delayed due to weather conditions. The revised delivery date is shown in your account.", "legitimate"),
    ("Your return pickup has been scheduled. Please keep the item ready with its original packaging.", "legitimate"),

    # DELIVERY: SCAM
    ("Your parcel is held at customs. Pay the release fee through this unofficial link immediately.", "scam"),
    ("Your delivery will be cancelled unless you pay a redelivery charge using this payment link.", "scam"),
    ("Courier verification failed. Send your card number and CVV to release your package.", "scam"),
    ("Your parcel is waiting. Share the OTP received on your phone with our delivery agent to complete delivery.", "scam"),
    ("A small delivery insurance payment is required now. Transfer the amount to this personal UPI ID.", "scam"),
    ("Your shipment address is blocked. Click this unknown link and enter your banking password to reactivate it.", "scam"),
    ("You have an undelivered prize parcel. Pay the processing fee today to claim your valuable gift.", "scam"),
    ("Your package will be permanently returned unless you submit your UPI PIN through this verification page.", "scam"),

    # RECRUITMENT: LEGITIMATE
    ("Thank you for attending the interview. The recruitment team will share the result after reviewing all candidates.", "legitimate"),
    ("Your application has been received. Shortlisted candidates will be contacted through their registered email address.", "legitimate"),
    ("The technical interview is scheduled for Friday. Please join using the meeting details sent by the company.", "legitimate"),
    ("Your resume has been forwarded to the hiring manager for further review.", "legitimate"),
    ("The company has received your internship application. You can check its status on the official careers portal.", "legitimate"),
    ("Thank you for completing the assessment. The selection process is still in progress.", "legitimate"),
    ("Your interview has been rescheduled to Monday. Please confirm your availability through the official recruitment portal.", "legitimate"),
    ("The placement office has published the list of candidates selected for the next interview round.", "legitimate"),

    # RECRUITMENT: SCAM
    ("Congratulations! You are selected for a guaranteed job. Pay the registration fee to receive your offer letter.", "scam"),
    ("Your interview is confirmed only after you transfer the refundable security deposit to this personal account.", "scam"),
    ("Earn a high salary from home without an interview. Pay the training charge to secure your position today.", "scam"),
    ("Our recruiter needs your bank OTP to verify your salary account before issuing the appointment letter.", "scam"),
    ("Your job application is approved. Submit your card details and CVV to activate your employee account.", "scam"),
    ("A limited number of overseas jobs are available. Send the visa processing fee to this UPI number immediately.", "scam"),
    ("You have been shortlisted for a work from home position. Pay the document verification fee through this unknown link.", "scam"),
    ("Your guaranteed internship offer expires today. Share your banking password to complete candidate verification.", "scam"),

    # ACCOUNT SECURITY: LEGITIMATE
    ("Your two-step verification settings were updated successfully from your account security page.", "legitimate"),
    ("A new device was added to your account. Review the device list in the official application if you do not recognize it.", "legitimate"),
    ("Your password was changed successfully. If you did not make this change, visit the official website directly.", "legitimate"),
    ("Your security preferences have been saved. You can manage them from your account settings.", "legitimate"),
    ("The login attempt was blocked because the password entered was incorrect.", "legitimate"),
    ("Your recovery email address has been updated successfully in your account profile.", "legitimate"),
    ("A monthly security summary is available in your account dashboard.", "legitimate"),
    ("Your account verification is complete. No further action is required at this time.", "legitimate"),

    # ACCOUNT SECURITY: SCAM
    ("Your account will be permanently suspended. Click this unknown link and enter your password immediately.", "scam"),
    ("Suspicious activity detected. Reply with your OTP and account PIN to prevent account closure.", "scam"),
    ("Your security verification has expired. Share your recovery code with our agent to restore access.", "scam"),
    ("Your account is blocked. Pay the reactivation fee through this personal payment link now.", "scam"),
    ("Unauthorized login detected. Enter your banking credentials on this unofficial page to secure your account.", "scam"),
    ("Your account will be deleted today unless you confirm your password and card details through this link.", "scam"),
    ("We detected a security issue. Send the six digit OTP to this support number for immediate protection.", "scam"),
    ("Your identity verification failed. Upload your documents and pay the urgent verification charge using this link.", "scam"),

    # BANKING: LEGITIMATE
    ("Your bank has generated a transaction confirmation for your records.", "legitimate"),
    ("Your monthly bank statement is available for download through the official mobile banking application.", "legitimate"),
    ("The amount has been credited to your account successfully. Check your transaction history for details.", "legitimate"),
    ("Your scheduled bill payment was completed successfully.", "legitimate"),
    ("Your debit card replacement request has been registered. The request status is available in your bank account.", "legitimate"),
    ("A transaction alert is available in your banking application. Contact your bank through its official number if you need assistance.", "legitimate"),
    ("Your fixed deposit renewal instruction has been recorded successfully.", "legitimate"),
    ("Your account balance and recent transactions can be viewed through the official banking portal.", "legitimate"),

    # BANKING: SCAM
    ("Your bank account will be frozen today. Click this unofficial link and enter your net banking password.", "scam"),
    ("You have received a cashback reward. Enter your ATM PIN to transfer the money into your bank account.", "scam"),
    ("Your bank transaction is pending. Share your OTP and CVV with our agent to release the funds.", "scam"),
    ("Your debit card will be blocked unless you complete verification through this unknown payment page.", "scam"),
    ("A suspicious transfer was detected. Send your UPI PIN to this number to reverse the transaction.", "scam"),
    ("Your account has won a special banking reward. Pay a processing fee to receive the cash prize.", "scam"),
    ("Your bank KYC has expired. Upload your card details and password using this urgent verification link.", "scam"),
    ("Your refund cannot be processed until you provide your ATM PIN and banking OTP.", "scam"),
]


def normalize_text(text):
    return " ".join(text.lower().split())


def main():

    print("=" * 65)
    print("LINKSHIELD DATASET IMPROVEMENT - PHASE 2")
    print("=" * 65)

    if not DATASET_PATH.exists():
        print("ERROR: Dataset file not found:", DATASET_PATH)
        return

    with open(DATASET_PATH, "r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file, delimiter="\t")

        if reader.fieldnames != ["text", "label"]:
            print("ERROR: Unexpected dataset columns.")
            print("Found:", reader.fieldnames)
            return

        rows = list(reader)

    existing_texts = {
        normalize_text(row["text"])
        for row in rows
    }

    existing_labels = {
        row["label"].strip().lower()
        for row in rows
    }

    if not existing_labels.issubset({"scam", "legitimate"}):
        print("ERROR: Unexpected labels found:", existing_labels)
        return

    print("\nCURRENT DATASET")
    print("-" * 65)
    print("Total records:", len(rows))
    print("Scam:", sum(row["label"].lower() == "scam" for row in rows))
    print("Legitimate:", sum(row["label"].lower() == "legitimate" for row in rows))

    additions = []
    seen = set()

    for text, label in EXAMPLES:

        normalized = normalize_text(text)

        if normalized in existing_texts or normalized in seen:
            print("Skipping duplicate:", text)
            continue

        additions.append((text, label))
        seen.add(normalized)

    new_scams = sum(label == "scam" for _, label in additions)
    new_legitimate = sum(label == "legitimate" for _, label in additions)

    print("\nPROPOSED ADDITIONS")
    print("-" * 65)
    print("New scam examples:", new_scams)
    print("New legitimate examples:", new_legitimate)
    print("Total new examples:", len(additions))

    if not additions:
        print("\nNo new examples to add.")
        return

    print("\nReview the proposed additions before continuing.")
    confirmation = input("Type ADD to create backup and update dataset: ").strip()

    if confirmation != "ADD":
        print("\nCancelled. Dataset was not modified.")
        return

    # Create a unique backup before modifying the dataset.
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = BASE_DIR / f"dataset_backup_phase2_{timestamp}.csv"

    suffix = 1
    while backup_path.exists():
        backup_path = BASE_DIR / f"dataset_backup_phase2_{timestamp}_{suffix}.csv"
        suffix += 1

    shutil.copy2(DATASET_PATH, backup_path)

    print("\nBackup created:", backup_path.name)

    # Append examples without removing existing records.
    with open(DATASET_PATH, "a", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, delimiter="\t")
        writer.writerows(additions)

    # Verify the updated dataset.
    with open(DATASET_PATH, "r", encoding="utf-8", newline="") as file:
        updated_rows = list(
            csv.DictReader(file, delimiter="\t")
        )

    scam_count = sum(
        row["label"].strip().lower() == "scam"
        for row in updated_rows
    )

    legitimate_count = sum(
        row["label"].strip().lower() == "legitimate"
        for row in updated_rows
    )

    print("\n" + "=" * 65)
    print("PHASE 2 DATASET UPDATE COMPLETED")
    print("=" * 65)
    print("Total records:", len(updated_rows))
    print("Scam:", scam_count)
    print("Legitimate:", legitimate_count)
    print("New records added:", len(additions))
    print("Backup preserved:", backup_path.name)
    print("\nExisting dataset records were retained.")
    print("The trained model.json was not modified.")
    print("=" * 65)


if __name__ == "__main__":
    main()
