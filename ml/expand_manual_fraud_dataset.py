
import csv
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATASET_FILE = BASE_DIR / "manual_fraud_examples.csv"

FIELDS = [
    "text",
    "label",
    "category",
    "scenario",
    "source",
    "review_status",
]

# 40 additional scam and legitimate examples combined:
# 5 scam and 5 legitimate examples per category.

EXAMPLES = [
    # UPI & Payment Fraud
    ("A refund is waiting in your UPI account. Enter your UPI PIN to receive the money.", "scam", "UPI & Payment Fraud", "Fake UPI refund"),
    ("You must approve this collect request to receive your prize money.", "scam", "UPI & Payment Fraud", "Fraudulent collect request"),
    ("Send a small verification payment to unlock your UPI cashback reward.", "scam", "UPI & Payment Fraud", "Fake cashback verification"),
    ("Your UPI ID will be deactivated unless you verify your details through this link.", "scam", "UPI & Payment Fraud", "Fake UPI deactivation"),
    ("A caller claiming to be from support asked me to share my UPI PIN to reverse a payment.", "scam", "UPI & Payment Fraud", "UPI PIN theft"),
    ("I paid the electricity bill using UPI and received a transaction confirmation.", "legitimate", "UPI & Payment Fraud", "Normal bill payment"),
    ("Please send the remaining amount to my UPI ID after checking the invoice.", "legitimate", "UPI & Payment Fraud", "Normal payment request"),
    ("The payment is pending. I will check the transaction status in my bank application.", "legitimate", "UPI & Payment Fraud", "Pending payment update"),
    ("I received a UPI collect request from the shop for the amount shown on my bill.", "legitimate", "UPI & Payment Fraud", "Expected merchant payment"),
    ("The bank advises customers never to share their UPI PIN with anyone.", "legitimate", "UPI & Payment Fraud", "UPI safety advisory"),

    # Credential Theft
    ("Your email storage is full. Sign in through this link to prevent permanent account suspension.", "scam", "Credential Theft", "Fake storage warning"),
    ("Your password has expired. Reply with your current password to keep your account active.", "scam", "Credential Theft", "Password harvesting"),
    ("The security team needs your login credentials to complete an urgent account verification.", "scam", "Credential Theft", "Fake security verification"),
    ("Your account access is restricted. Confirm your username and password on this unofficial page.", "scam", "Credential Theft", "Fake login page"),
    ("A representative asked me to share my recovery code to restore access to my account.", "scam", "Credential Theft", "Recovery code theft"),
    ("I changed my password through the official website after receiving a security alert.", "legitimate", "Credential Theft", "Normal password update"),
    ("Use the password reset option on the official application if you cannot sign in.", "legitimate", "Credential Theft", "Password reset guidance"),
    ("Your two-factor authentication settings were successfully updated.", "legitimate", "Credential Theft", "Normal security update"),
    ("Never share your recovery codes, passwords or one-time verification codes with callers.", "legitimate", "Credential Theft", "Credential safety advisory"),
    ("I received a login notification and checked the device list in my account settings.", "legitimate", "Credential Theft", "Normal login review"),

    # Banking Fraud
    ("Your debit card will be blocked unless you update your KYC through this unknown website.", "scam", "Banking Fraud", "Fake KYC update"),
    ("A bank officer called and requested my card CVV to complete a refund.", "scam", "Banking Fraud", "Card information theft"),
    ("Your savings account has been selected for a security upgrade. Submit your ATM PIN now.", "scam", "Banking Fraud", "Fake banking upgrade"),
    ("Pay a small charge to release the bank reward credited to your account.", "scam", "Banking Fraud", "Fake bank reward"),
    ("Your bank account requires immediate verification through the link sent by this unknown number.", "scam", "Banking Fraud", "Suspicious account verification"),
    ("Your salary has been credited to your account. Please check your account statement.", "legitimate", "Banking Fraud", "Salary credit notification"),
    ("The bank branch will remain closed on Sunday due to a scheduled holiday.", "legitimate", "Banking Fraud", "Normal bank announcement"),
    ("I visited my bank branch to update the nominee details on my savings account.", "legitimate", "Banking Fraud", "Normal account service"),
    ("Your fixed deposit maturity date is approaching. Contact your branch for renewal details.", "legitimate", "Banking Fraud", "Deposit maturity reminder"),
    ("The bank's official application provides access to account statements and transaction history.", "legitimate", "Banking Fraud", "Normal banking information"),

    # Fake Job Scams
    ("Pay a refundable security deposit today to reserve your work from home position.", "scam", "Fake Job Scams", "Job reservation fee"),
    ("You are selected without an interview. Pay the onboarding fee to receive your appointment letter.", "scam", "Fake Job Scams", "Fake appointment offer"),
    ("An overseas employer guarantees a high salary but requires an advance visa processing payment to a personal account.", "scam", "Fake Job Scams", "Advance fee overseas job"),
    ("Purchase our mandatory training kit through this personal payment link before joining the company.", "scam", "Fake Job Scams", "Fake training purchase"),
    ("Your application is approved. Send your bank details and OTP to process your first salary.", "scam", "Fake Job Scams", "Salary credential theft"),
    ("The company has published a software developer vacancy on its official careers page.", "legitimate", "Fake Job Scams", "Official job announcement"),
    ("Shortlisted candidates will attend a technical interview followed by an HR discussion.", "legitimate", "Fake Job Scams", "Normal recruitment process"),
    ("Please upload your resume and portfolio through the company's official recruitment portal.", "legitimate", "Fake Job Scams", "Normal application process"),
    ("The internship includes a six-week training programme and a project evaluation.", "legitimate", "Fake Job Scams", "Normal internship details"),
    ("There is no application fee for this vacancy. Candidates can apply through the official website.", "legitimate", "Fake Job Scams", "Fee-free recruitment"),

    # Fake Shopping Scams
    ("This limited-time shopping offer requires an advance payment to a personal UPI account.", "scam", "Fake Shopping Scams", "Fake shopping advance"),
    ("Your refund cannot be processed until you provide your card CVV and OTP.", "scam", "Fake Shopping Scams", "Refund credential theft"),
    ("A seller is offering a branded phone at an unusually low price and demands full payment before showing the product.", "scam", "Fake Shopping Scams", "Suspicious online seller"),
    ("Your order is cancelled. Enter your banking details on this unknown page to claim compensation.", "scam", "Fake Shopping Scams", "Fake cancellation refund"),
    ("Pay an additional verification charge through this link to confirm your shopping account.", "scam", "Fake Shopping Scams", "Fake account charge"),
    ("I compared product prices before placing an order through the retailer's official application.", "legitimate", "Fake Shopping Scams", "Normal online shopping"),
    ("Your order invoice is available in the purchases section of your shopping account.", "legitimate", "Fake Shopping Scams", "Normal invoice notification"),
    ("The seller has dispatched the replacement product after approving my return request.", "legitimate", "Fake Shopping Scams", "Normal replacement update"),
    ("I received a refund notification and checked the credit in my bank statement.", "legitimate", "Fake Shopping Scams", "Normal refund confirmation"),
    ("The website displays its return policy, product details and customer support information.", "legitimate", "Fake Shopping Scams", "Normal shopping information"),

    # Phishing
    ("Your cloud account needs reactivation. Enter your login details on this unfamiliar page.", "scam", "Phishing", "Fake cloud login"),
    ("An unknown sender claims to have attached an important invoice and asks me to sign in through an external link.", "scam", "Phishing", "Suspicious invoice email"),
    ("Your mailbox will be permanently closed unless you confirm your identity using this link.", "scam", "Phishing", "Fake mailbox warning"),
    ("A message pretending to be from technical support asked me to download an unverified security tool.", "scam", "Phishing", "Fake technical support"),
    ("Your document is ready. Open this shortened link and enter your company credentials to view it.", "scam", "Phishing", "Credential harvesting link"),
    ("The meeting invitation includes the organiser's name, agenda and scheduled time.", "legitimate", "Phishing", "Normal meeting invitation"),
    ("I received a document link from my colleague and confirmed its authenticity before opening it.", "legitimate", "Phishing", "Verified document sharing"),
    ("The university sent a notice asking students to visit its official portal for examination updates.", "legitimate", "Phishing", "Official university notice"),
    ("Your subscription renewal receipt is available in your account's billing section.", "legitimate", "Phishing", "Normal subscription receipt"),
    ("I contacted customer support using the phone number listed on the company's official website.", "legitimate", "Phishing", "Verified customer support"),

    # Loan Scams
    ("Your loan is guaranteed without income proof. Transfer the approval fee to this personal account.", "scam", "Loan Scams", "Fake loan approval"),
    ("Pay insurance charges before the lender releases your approved loan amount.", "scam", "Loan Scams", "Advance fee loan"),
    ("A loan agent promises instant approval but asks for my ATM PIN to verify eligibility.", "scam", "Loan Scams", "Loan credential theft"),
    ("Your loan application is approved. Pay a processing fee through an unknown payment link.", "scam", "Loan Scams", "Suspicious loan processing"),
    ("A lender promises to erase all existing debt after receiving an advance service charge.", "scam", "Loan Scams", "Debt relief advance fee"),
    ("I checked the interest rate and repayment schedule before applying for a personal loan.", "legitimate", "Loan Scams", "Normal loan comparison"),
    ("Your loan application is under review. The lender may contact you for supporting documents.", "legitimate", "Loan Scams", "Normal application status"),
    ("The monthly instalment was debited according to my loan repayment schedule.", "legitimate", "Loan Scams", "Normal loan repayment"),
    ("Please read the loan agreement and applicable charges before accepting the offer.", "legitimate", "Loan Scams", "Normal loan agreement"),
    ("I downloaded my repayment statement from the lender's official customer portal.", "legitimate", "Loan Scams", "Normal loan statement"),

    # Delivery Scams
    ("Your parcel is stuck at customs. Pay the unexpected release charge through this unknown link.", "scam", "Delivery Scams", "Fake customs fee"),
    ("Your package could not be delivered. Enter your card details to schedule another attempt.", "scam", "Delivery Scams", "Fake redelivery payment"),
    ("A delivery agent requested an OTP over the phone before arriving with my parcel.", "scam", "Delivery Scams", "Suspicious delivery OTP request"),
    ("Your shipment address is incomplete. Submit your banking details to correct the delivery information.", "scam", "Delivery Scams", "Fake address correction"),
    ("Pay a small parcel insurance fee through this link to prevent your package from being returned.", "scam", "Delivery Scams", "Fake parcel insurance"),
    ("The courier company updated the estimated delivery date for my package.", "legitimate", "Delivery Scams", "Normal delivery update"),
    ("I checked the parcel tracking status using the courier company's official website.", "legitimate", "Delivery Scams", "Normal parcel tracking"),
    ("The delivery agent called to confirm whether I would be available at the delivery address.", "legitimate", "Delivery Scams", "Normal delivery coordination"),
    ("My package was delivered and the order status changed to completed.", "legitimate", "Delivery Scams", "Normal delivery confirmation"),
    ("The courier service sent a notification that my parcel has reached the local sorting centre.", "legitimate", "Delivery Scams", "Normal shipment update"),
]


def main():
    print("=" * 65)
    print("LINKSHIELD MANUAL DATASET EXPANSION")
    print("=" * 65)

    if not DATASET_FILE.exists():
        print("[ERROR] Original manual dataset not found.")
        return

    with DATASET_FILE.open(
        "r", encoding="utf-8-sig", newline=""
    ) as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != FIELDS:
            print("[ERROR] Unexpected dataset columns. No changes made.")
            return
        existing = list(reader)

    existing_texts = {row["text"].strip().casefold() for row in existing}

    new_texts = [item[0].strip().casefold() for item in EXAMPLES]

    if len(new_texts) != len(set(new_texts)):
        print("[ERROR] Duplicate examples found in expansion list.")
        return

    duplicates = [text for text in new_texts if text in existing_texts]

    if duplicates:
        print("[ERROR] Some examples already exist. No changes made.")
        print(f"Duplicates found: {len(duplicates)}")
        return

    scam_count = sum(1 for item in EXAMPLES if item[1] == "scam")
    legitimate_count = sum(1 for item in EXAMPLES if item[1] == "legitimate")

    if len(EXAMPLES) != 80 or scam_count != 40 or legitimate_count != 40:
        print("[ERROR] Expansion balance check failed. No changes made.")
        return

    with DATASET_FILE.open(
        "a", encoding="utf-8-sig", newline=""
    ) as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        for text, label, category, scenario in EXAMPLES:
            writer.writerow({
                "text": text,
                "label": label,
                "category": category,
                "scenario": scenario,
                "source": "Manually written - expansion",
                "review_status": "pending_review",
            })

    print(f"\nOriginal examples preserved: {len(existing)}")
    print(f"New examples added: {len(EXAMPLES)}")
    print(f"New scam examples: {scam_count}")
    print(f"New legitimate examples: {legitimate_count}")
    print(f"Total examples: {len(existing) + len(EXAMPLES)}")
    print("\nAll new examples marked pending_review.")
    print("Original models and database were not modified.")
    print("=" * 65)


if __name__ == "__main__":
    main()
