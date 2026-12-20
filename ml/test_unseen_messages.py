
from ml.predict import predict_message

test_messages = [
    # Scam messages
    ("Congratulations! Claim your free cash prize by sharing your OTP.", "Scam"),
    ("Pay a processing fee today to receive your guaranteed job offer.", "Scam"),
    ("Your bank account will be blocked. Click this link immediately.", "Scam"),
    ("You have won a lottery. Send your bank details to claim the reward.", "Scam"),
    ("Work from home and earn huge money. Pay a joining fee now.", "Scam"),

    # Legitimate messages
    ("Your monthly bank statement is now available in your account.", "Legitimate"),
    ("Your interview is scheduled for Monday at 10 AM. Please confirm.", "Legitimate"),
    ("Thank you for applying. Our recruitment team will contact you soon.", "Legitimate"),
    ("Your order has been shipped and will arrive tomorrow.", "Legitimate"),
    ("Your appointment has been confirmed. Thank you.", "Legitimate"),
]

correct = 0

print("=" * 60)
print("       LINKSHIELD UNSEEN MESSAGE TEST")
print("=" * 60)

for message, actual in test_messages:
    result = predict_message(message)

    predicted = result["prediction"]

    if predicted.lower() == actual.lower():
        correct += 1
        status = "CORRECT"
    else:
        status = "INCORRECT"

    print(f"\nMessage: {message}")
    print(f"Actual: {actual}")
    print(f"Predicted: {predicted}")
    print(f"Result: {status}")

print("\n" + "=" * 60)
print(f"Correct predictions: {correct}/10")
print(f"Test accuracy: {correct / 10 * 100:.2f}%")
print("=" * 60)
