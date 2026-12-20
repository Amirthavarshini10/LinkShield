
import numpy as np

from ml.evaluate_external_dataset import (
    load_external_dataset,
    load_candidate_model
)


def explain_message(index, messages, actual, probabilities, features,
                    weights, feature_names):

    row = features.getrow(index)

    contributions = []

    for feature_index, tfidf_value in zip(row.indices, row.data):
        contribution = float(
            tfidf_value * weights[feature_index]
        )

        contributions.append(
            (feature_names[feature_index], contribution)
        )

    positive = sorted(
        [item for item in contributions if item[1] > 0],
        key=lambda item: item[1],
        reverse=True
    )

    negative = sorted(
        [item for item in contributions if item[1] < 0],
        key=lambda item: item[1]
    )

    print("\n" + "=" * 75)
    print("MESSAGE:", messages[index])
    print("Actual:", "Scam" if actual[index] else "Legitimate")
    print("Scam probability:", round(probabilities[index] * 100, 2), "%")

    print("\nTOP FEATURES PUSHING TOWARD SCAM")

    if positive:
        for name, value in positive[:8]:
            print(f"{name}: +{value:.5f}")
    else:
        print("None")

    print("\nTOP FEATURES PUSHING TOWARD LEGITIMATE")

    if negative:
        for name, value in negative[:8]:
            print(f"{name}: {value:.5f}")
    else:
        print("None")


def main():

    print("=" * 75)
    print("LINKSHIELD EXTERNAL FEATURE CONTRIBUTION AUDIT")
    print("=" * 75)

    messages, actual, _ = load_external_dataset()

    vectorizer, weights, bias = load_candidate_model()

    features = vectorizer.transform(messages)

    logits = np.asarray(
        features @ weights
    ).reshape(-1) + bias

    logits = np.clip(logits, -500, 500)

    probabilities = 1 / (1 + np.exp(-logits))

    predicted = (probabilities >= 0.5).astype(int)

    feature_names = [None] * len(vectorizer.vocabulary)

    for name, index in vectorizer.vocabulary.items():
        feature_names[index] = name

    false_positives = np.where(
        (actual == 0) & (predicted == 1)
    )[0]

    false_negatives = np.where(
        (actual == 1) & (predicted == 0)
    )[0]

    # Highest-confidence false positives.
    false_positives = sorted(
        false_positives,
        key=lambda i: probabilities[i],
        reverse=True
    )

    # False negatives closest to the decision boundary first.
    false_negatives = sorted(
        false_negatives,
        key=lambda i: probabilities[i],
        reverse=True
    )

    print("\nFALSE POSITIVE FEATURE ANALYSIS")
    print("Showing 5 examples.")

    for index in false_positives[:5]:
        explain_message(
            index, messages, actual, probabilities,
            features, weights, feature_names
        )

    print("\n\nFALSE NEGATIVE FEATURE ANALYSIS")
    print("Showing 5 examples.")

    for index in false_negatives[:5]:
        explain_message(
            index, messages, actual, probabilities,
            features, weights, feature_names
        )

    print("\n" + "=" * 75)
    print("FEATURE CONTRIBUTION AUDIT COMPLETED")
    print("No model, dataset or database files were modified.")
    print("=" * 75)


if __name__ == "__main__":
    main()
