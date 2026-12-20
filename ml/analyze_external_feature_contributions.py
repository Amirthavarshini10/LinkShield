
import math
from pathlib import Path
from collections import Counter

import numpy as np

from ml.predict import load_model


BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "external_test" / "SMSSpamCollection"


def load_dataset():
    messages = []
    labels = []

    with DATASET_PATH.open("r", encoding="utf-8") as file:
        for line in file:
            line = line.rstrip("\r\n")

            if "\t" not in line:
                continue

            label, message = line.split("\t", 1)

            label = label.strip().lower()
            message = message.strip()

            if label not in ("ham", "spam") or not message:
                continue

            labels.append(1 if label == "spam" else 0)
            messages.append(message)

    return messages, np.asarray(labels, dtype=int)


def explain_message(message, vectorizer, weights, bias):
    """Reproduce the production TF-IDF and contribution calculations."""

    features = vectorizer._generate_features(message)
    counts = Counter(features)

    total_features = len(features)

    if total_features == 0:
        return None

    known_values = {}
    unknown_features = []

    for feature, count in counts.items():

        if feature not in vectorizer.vocabulary:
            unknown_features.append(feature)
            continue

        tf = count / total_features
        tfidf = tf * vectorizer.idf[feature]

        known_values[feature] = (
            vectorizer.vocabulary[feature],
            tfidf
        )

    norm = math.sqrt(
        sum(value ** 2 for _, value in known_values.values())
    )

    contributions = []

    if norm > 0:
        for feature, (index, value) in known_values.items():

            normalized_value = value / norm

            contribution = (
                normalized_value * float(weights[index])
            )

            contributions.append({
                "feature": feature,
                "contribution": contribution
            })

    logit = bias + sum(
        item["contribution"] for item in contributions
    )

    logit = max(-500, min(500, logit))

    probability = 1 / (1 + math.exp(-logit))

    return {
        "probability": probability,
        "logit": logit,
        "contributions": contributions,
        "unknown": unknown_features
    }


def print_explanation(title, index, message, result):

    print("\n" + "=" * 90)
    print(title)
    print("=" * 90)

    print("\nMESSAGE:")
    print(message)

    print("\nPREDICTION:")
    print("Actual: Legitimate")
    print("Predicted: Scam")
    print(f"Scam probability: {result['probability'] * 100:.2f}%")
    print(f"Logit: {result['logit']:+.6f}")

    positive = sorted(
        [
            item for item in result["contributions"]
            if item["contribution"] > 0
        ],
        key=lambda item: item["contribution"],
        reverse=True
    )

    negative = sorted(
        [
            item for item in result["contributions"]
            if item["contribution"] < 0
        ],
        key=lambda item: item["contribution"]
    )

    print("\nTOP FEATURES PUSHING TOWARDS SCAM")
    print("-" * 90)

    for item in positive[:15]:
        print(
            f"{item['feature']:40s} "
            f"{item['contribution']:+.6f}"
        )

    if not positive:
        print("No positive contributions.")

    print("\nTOP FEATURES PUSHING TOWARDS LEGITIMATE")
    print("-" * 90)

    for item in negative[:15]:
        print(
            f"{item['feature']:40s} "
            f"{item['contribution']:+.6f}"
        )

    if not negative:
        print("No negative contributions.")

    print("\nUNKNOWN FEATURES")
    print("-" * 90)

    print(
        ", ".join(result["unknown"][:30])
        if result["unknown"] else "None"
    )


def main():

    print("=" * 90)
    print("       LINKSHIELD - EXTERNAL FEATURE CONTRIBUTION ANALYSIS")
    print("=" * 90)

    if not DATASET_PATH.exists():
        raise FileNotFoundError(DATASET_PATH)

    messages, actual = load_dataset()

    print("\nLoading production model...")

    vectorizer, weights, bias = load_model()

    print("Model loaded.")
    print("Vocabulary size:", len(vectorizer.vocabulary))

    print("\nFinding external false positives...")

    features = vectorizer.transform(messages)

    z = np.asarray(features @ weights + bias).reshape(-1)
    z = np.clip(z, -500, 500)

    probabilities = 1 / (1 + np.exp(-z))
    predictions = (probabilities >= 0.5).astype(int)

    false_positive_indices = np.where(
        (actual == 0) & (predictions == 1)
    )[0]

    if len(false_positive_indices) == 0:
        print("No false positives found.")
        return

    print("False positives found:", len(false_positive_indices))

    # Sort from highest to lowest probability.
    ranked = sorted(
        false_positive_indices,
        key=lambda index: probabilities[index],
        reverse=True
    )

    # Select the most confident false positives.
    highest = ranked[:10]

    # Select messages closest to the 50% decision boundary.
    borderline = sorted(
        false_positive_indices,
        key=lambda index: abs(probabilities[index] - 0.5)
    )[:10]

    # Avoid analysing the same message twice.
    selected = []

    for index in highest + borderline:
        if index not in selected:
            selected.append(index)

    print("\nANALYSING", len(selected), "FALSE POSITIVES")

    for number, index in enumerate(selected, start=1):

        message = messages[index]

        result = explain_message(
            message,
            vectorizer,
            weights,
            bias
        )

        if result is None:
            continue

        category = (
            "HIGH-CONFIDENCE FALSE POSITIVE"
            if probabilities[index] > 0.60
            else "BORDERLINE FALSE POSITIVE"
        )

        print_explanation(
            f"CASE {number}: {category}",
            index,
            message,
            result
        )

    print("\n" + "=" * 90)
    print("       FEATURE CONTRIBUTION ANALYSIS COMPLETED")
    print("=" * 90)

    print(
        "\nNOTE: Contributions explain the model's mathematical "
        "decision, not the real-world meaning of a message."
    )

    print(
        "No production model, training dataset or database was modified."
    )


if __name__ == "__main__":
    main()
