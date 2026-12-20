
import json
from pathlib import Path

import numpy as np

from ml.tfidf import TFIDFVectorizer


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.json"


def load_model():
    """Load the trained model parameters from model.json."""

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Trained model not found. Run python -m ml.train_model first."
        )

    with MODEL_PATH.open("r", encoding="utf-8") as file:
        model_data = json.load(file)

    vectorizer = TFIDFVectorizer()

    # Restore the vocabulary and IDF values.
    vectorizer.vocabulary = {
        word: int(index)
        for word, index in model_data["vocabulary"].items()
    }

    vectorizer.idf = {
        word: float(value)
        for word, value in model_data["idf"].items()
    }

    # Restore learned Logistic Regression parameters.
    weights = np.asarray(model_data["weights"], dtype=float)
    bias = float(model_data["bias"])

    if weights.shape[0] != len(vectorizer.vocabulary):
        raise ValueError("Model weights and vocabulary do not match.")

    return vectorizer, weights, bias


def predict_message(message):
    """Predict whether a message is scam or legitimate."""

    if not isinstance(message, str) or not message.strip():
        raise ValueError("Please enter a valid message.")

    vectorizer, weights, bias = load_model()

    # Convert message into TF-IDF features.
    features = vectorizer.transform([message])

    # Calculate Logistic Regression probability.
    z = float((features @ weights + bias).item())
    z = np.clip(z, -500, 500)

    scam_probability = 1 / (1 + np.exp(-z))

    # Classify using a 0.5 threshold.
    if scam_probability >= 0.5:
        prediction = "Scam"
    else:
        prediction = "Legitimate"

    return {
        "prediction": prediction,
        "scam_probability": round(float(scam_probability) * 100, 2),
        "legitimate_probability": round(
            (1 - float(scam_probability)) * 100, 2
        )
    }


if __name__ == "__main__":

    test_messages = [
        "Congratulations! You won a prize. Share your OTP now.",
        "Your bank statement is ready. Please check your account.",
        "Urgent! Pay a registration fee to get your guaranteed job.",
        "Thank you for attending the interview. We will contact you soon."
    ]

    print("=" * 50)
    print("       LINKSHIELD ML PREDICTION TEST")
    print("=" * 50)

    for message in test_messages:

        result = predict_message(message)

        print("\nMessage:", message)
        print("Prediction:", result["prediction"])
        print("Scam Probability:", result["scam_probability"], "%")
        print(
            "Legitimate Probability:",
            result["legitimate_probability"],
            "%"
        )

    print("\nPrediction testing completed!")
