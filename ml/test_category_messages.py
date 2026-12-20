
from ml.predict import predict_message

messages = [
    "Your monthly bank statement is now available in your account.",
    "Thank you for applying. Our recruitment team will contact you soon.",
    "Your bank account is blocked. Share your OTP immediately.",
    "Pay a registration fee to confirm your job selection."
]

print("=" * 60)
print("       LINKSHIELD CATEGORY PREDICTION TEST")
print("=" * 60)

for message in messages:
    result = predict_message(message)

    print("\nMessage:", message)
    print("Prediction:", result["prediction"])
    print("Scam Probability:", result["scam_probability"], "%")
    print("Legitimate Probability:", result["legitimate_probability"], "%")

print("\nTesting completed!")
