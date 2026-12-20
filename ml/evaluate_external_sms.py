
from pathlib import Path

import numpy as np

from ml.predict import load_model


BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "external_test" / "SMSSpamCollection"


def load_external_dataset():
    """Read the UCI SMS Spam Collection without modifying the file."""

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}"
        )

    messages = []
    labels = []

    malformed = 0

    with DATASET_PATH.open("r", encoding="utf-8") as file:
        for line in file:
            line = line.rstrip("\r\n")

            if "\t" not in line:
                malformed += 1
                continue

            label, message = line.split("\t", 1)

            label = label.strip().lower()
            message = message.strip()

            if label not in ("ham", "spam") or not message:
                malformed += 1
                continue

            # ham = legitimate (0), spam = scam (1)
            labels.append(1 if label == "spam" else 0)
            messages.append(message)

    if not messages:
        raise ValueError("No valid SMS messages found.")

    return messages, np.asarray(labels, dtype=int), malformed


def calculate_metrics(actual, predicted):
    """Calculate classification metrics without scikit-learn."""

    true_positive = int(np.sum((actual == 1) & (predicted == 1)))
    true_negative = int(np.sum((actual == 0) & (predicted == 0)))
    false_positive = int(np.sum((actual == 0) & (predicted == 1)))
    false_negative = int(np.sum((actual == 1) & (predicted == 0)))

    accuracy = (
        (true_positive + true_negative) / len(actual)
    )

    scam_precision = (
        true_positive / (true_positive + false_positive)
        if true_positive + false_positive else 0
    )

    scam_recall = (
        true_positive / (true_positive + false_negative)
        if true_positive + false_negative else 0
    )

    scam_f1 = (
        2 * scam_precision * scam_recall /
        (scam_precision + scam_recall)
        if scam_precision + scam_recall else 0
    )

    legitimate_precision = (
        true_negative / (true_negative + false_negative)
        if true_negative + false_negative else 0
    )

    legitimate_recall = (
        true_negative / (true_negative + false_positive)
        if true_negative + false_positive else 0
    )

    legitimate_f1 = (
        2 * legitimate_precision * legitimate_recall /
        (legitimate_precision + legitimate_recall)
        if legitimate_precision + legitimate_recall else 0
    )

    macro_f1 = (scam_f1 + legitimate_f1) / 2

    return {
        "accuracy": accuracy,
        "scam_precision": scam_precision,
        "scam_recall": scam_recall,
        "scam_f1": scam_f1,
        "legitimate_precision": legitimate_precision,
        "legitimate_recall": legitimate_recall,
        "legitimate_f1": legitimate_f1,
        "macro_f1": macro_f1,
        "tp": true_positive,
        "tn": true_negative,
        "fp": false_positive,
        "fn": false_negative
    }


def evaluate():
    print("=" * 65)
    print("       LINKSHIELD - INDEPENDENT SMS BENCHMARK")
    print("=" * 65)

    # Load the external dataset.
    messages, actual, malformed = load_external_dataset()

    print("\nDATASET INFORMATION")
    print("-" * 65)
    print("Dataset: UCI SMS Spam Collection")
    print("Valid messages:", len(messages))
    print("Malformed records skipped:", malformed)
    print("Legitimate messages:", int(np.sum(actual == 0)))
    print("Spam messages:", int(np.sum(actual == 1)))

    # Load the existing production model ONCE.
    print("\nLoading existing LinkShield model...")

    vectorizer, weights, bias = load_model()

    print("Model loaded successfully.")
    print("Vocabulary size:", len(vectorizer.vocabulary))

    # Transform all messages using the saved vocabulary and IDF.
    print("\nRunning independent predictions...")

    features = vectorizer.transform(messages)

    # Use the existing Logistic Regression parameters.
    z = np.asarray(features @ weights + bias).reshape(-1)
    z = np.clip(z, -500, 500)

    probabilities = 1 / (1 + np.exp(-z))

    # Keep the production threshold at 0.5.
    predicted = (probabilities >= 0.5).astype(int)

    # Calculate evaluation metrics.
    results = calculate_metrics(actual, predicted)

    print("\n" + "=" * 65)
    print("                 EXTERNAL TEST RESULTS")
    print("=" * 65)

    print(f"\nAccuracy:              {results['accuracy'] * 100:.2f}%")

    print("\nSCAM CLASS (SPAM)")
    print("-" * 65)
    print(f"Precision:             {results['scam_precision'] * 100:.2f}%")
    print(f"Recall:                {results['scam_recall'] * 100:.2f}%")
    print(f"F1 Score:              {results['scam_f1'] * 100:.2f}%")

    print("\nLEGITIMATE CLASS (HAM)")
    print("-" * 65)
    print(
        f"Precision:             "
        f"{results['legitimate_precision'] * 100:.2f}%"
    )
    print(
        f"Recall:                "
        f"{results['legitimate_recall'] * 100:.2f}%"
    )
    print(
        f"F1 Score:              "
        f"{results['legitimate_f1'] * 100:.2f}%"
    )

    print(
        f"\nMacro F1 Score:        "
        f"{results['macro_f1'] * 100:.2f}%"
    )

    print("\nCONFUSION MATRIX")
    print("-" * 65)
    print("                         Predicted")
    print("                    Legitimate    Scam")
    print(
        f"Actual Legitimate     "
        f"{results['tn']:6d}       {results['fp']:6d}"
    )
    print(
        f"Actual Scam           "
        f"{results['fn']:6d}       {results['tp']:6d}"
    )

    print("\nERROR SUMMARY")
    print("-" * 65)
    print("False Positives:", results["fp"])
    print("False Negatives:", results["fn"])

    # Display a limited number of misclassified messages.
    errors = np.where(actual != predicted)[0]

    print("\nMISCLASSIFIED MESSAGES")
    print("-" * 65)

    if len(errors) == 0:
        print("No misclassified messages.")
    else:
        for index in errors[:20]:
            actual_label = (
                "Scam" if actual[index] == 1 else "Legitimate"
            )
            predicted_label = (
                "Scam" if predicted[index] == 1 else "Legitimate"
            )

            print(f"\nMessage: {messages[index]}")
            print("Actual:", actual_label)
            print("Predicted:", predicted_label)
            print(
                f"Scam probability: {probabilities[index] * 100:.2f}%"
            )

    print("\n" + "=" * 65)
    print("       EXTERNAL EVALUATION COMPLETED")
    print("=" * 65)

    print("\nIMPORTANT:")
    print(
        "This is an independent SMS spam benchmark. "
        "Its results do not guarantee performance on all real-world scams."
    )
    print(
        "The production model, training dataset and SQLite database "
        "were not modified by this evaluation."
    )


if __name__ == "__main__":
    evaluate()
