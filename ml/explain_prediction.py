
import json
import math
from collections import Counter

from ml.tfidf import TFIDFVectorizer


MODEL_PATH = "ml/model.json"

# Latest false positives from evaluate_final_test.py
FALSE_POSITIVES = [
    "Your delivery executive will contact you before arrival",

    "Your bank has generated a transaction confirmation "
    "for your records",

    "The scheduled water supply maintenance work will be "
    "completed by this evening",

    "Your bank has generated a transaction confirmation "
    "for your records.",

    "The salary amount has been credited to your registered "
    "bank account"
]


def load_model():
    with open(MODEL_PATH, "r", encoding="utf-8") as file:
        model = json.load(file)

    vectorizer = TFIDFVectorizer()

    vectorizer.vocabulary = {
        feature: int(index)
        for feature, index in model["vocabulary"].items()
    }

    vectorizer.idf = {
        feature: float(value)
        for feature, value in model["idf"].items()
    }

    return model, vectorizer


def explain_prediction(message, model, vectorizer):

    weights = model["weights"]
    bias = float(model["bias"])

    features = vectorizer._generate_features(message)
    counts = Counter(features)
    total_features = len(features)

    if total_features == 0:
        print("No usable features found.")
        return

    known_values = {}

    for feature, count in counts.items():

        if feature not in vectorizer.vocabulary:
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

    if logit >= 0:
        probability = 1 / (1 + math.exp(-logit))
    else:
        exp_value = math.exp(logit)
        probability = exp_value / (1 + exp_value)

    prediction = (
        "Scam" if probability >= 0.5 else "Legitimate"
    )

    positive = sorted(
        [
            item for item in contributions
            if item["contribution"] > 0
        ],
        key=lambda item: item["contribution"],
        reverse=True
    )

    negative = sorted(
        [
            item for item in contributions
            if item["contribution"] < 0
        ],
        key=lambda item: item["contribution"]
    )

    unknown = [
        feature for feature in counts
        if feature not in vectorizer.vocabulary
    ]

    print("\n" + "=" * 70)
    print("LINKSHIELD FALSE POSITIVE FEATURE ANALYSIS")
    print("=" * 70)

    print("\nMESSAGE:")
    print(message)

    print("\nPREDICTION RESULTS")
    print("-" * 70)
    print("Prediction:", prediction)
    print(f"Scam probability: {probability * 100:.2f}%")
    print(f"Legitimate probability: {(1 - probability) * 100:.2f}%")
    print(f"Model bias: {bias:+.6f}")
    print(f"Final logit: {logit:+.6f}")

    print("\nFEATURES PUSHING TOWARDS SCAM")
    print("-" * 70)

    if positive:
        for item in positive[:15]:
            print(
                f'{item["feature"]:35} '
                f'{item["contribution"]:+.6f}'
            )
    else:
        print("No positive contributions.")

    print("\nFEATURES PUSHING TOWARDS LEGITIMATE")
    print("-" * 70)

    if negative:
        for item in negative[:15]:
            print(
                f'{item["feature"]:35} '
                f'{item["contribution"]:+.6f}'
            )
    else:
        print("No negative contributions.")

    print("\nUNKNOWN FEATURES")
    print("-" * 70)
    print(", ".join(unknown) if unknown else "None")

    print("\n" + "=" * 70)


def main():

    model, vectorizer = load_model()

    for index, message in enumerate(FALSE_POSITIVES, start=1):

        print(
            f"\n\nFALSE POSITIVE {index} "
            f"OF {len(FALSE_POSITIVES)}"
        )

        explain_prediction(
            message,
            model,
            vectorizer
        )

    print("\nALL FIVE MESSAGE ANALYSES COMPLETED.")
    print("No dataset or model files were modified.")


if __name__ == "__main__":
    main()
