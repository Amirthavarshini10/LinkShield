
import numpy as np

from ml.evaluate_external_dataset import (
    load_external_dataset,
    load_candidate_model
)


def show_examples(title, messages, actual, predicted, probabilities, mask, limit=10):
    print("\n" + title)
    print("-" * 75)

    indices = np.where(mask)[0]

    if len(indices) == 0:
        print("No examples found.")
        return

    # Show the most confident errors first.
    indices = sorted(
        indices,
        key=lambda i: probabilities[i],
        reverse=True
    )

    for index in indices[:limit]:
        print(f"\nActual: {'Scam' if actual[index] else 'Legitimate'}")
        print(f"Predicted: {'Scam' if predicted[index] else 'Legitimate'}")
        print(f"Scam probability: {probabilities[index] * 100:.2f}%")
        print("Message:", messages[index][:500])


def main():
    print("=" * 75)
    print("LINKSHIELD EXTERNAL PREDICTION DIAGNOSTIC")
    print("=" * 75)

    messages, actual, invalid_rows = load_external_dataset()

    vectorizer, weights, bias = load_candidate_model()

    features = vectorizer.transform(messages)

    logits = np.asarray(features @ weights).reshape(-1) + bias
    logits = np.clip(logits, -500, 500)

    probabilities = 1 / (1 + np.exp(-logits))
    predicted = (probabilities >= 0.5).astype(int)

    active_features = np.asarray(
        features.getnnz(axis=1)
    ).reshape(-1)

    total = len(messages)

    true_negative = (actual == 0) & (predicted == 0)
    false_positive = (actual == 0) & (predicted == 1)
    false_negative = (actual == 1) & (predicted == 0)
    true_positive = (actual == 1) & (predicted == 1)

    print("\nDATASET SUMMARY")
    print("-" * 75)
    print("Total messages:", total)
    print("Invalid rows:", invalid_rows)
    print("Model vocabulary size:", len(vectorizer.vocabulary))

    print("\nPREDICTION DISTRIBUTION")
    print("-" * 75)

    predicted_legitimate = int(np.sum(predicted == 0))
    predicted_scam = int(np.sum(predicted == 1))

    print("Predicted legitimate:", predicted_legitimate)
    print("Predicted scam:", predicted_scam)

    print("\nERROR BREAKDOWN")
    print("-" * 75)
    print("True negatives:", int(np.sum(true_negative)))
    print("False positives:", int(np.sum(false_positive)))
    print("False negatives:", int(np.sum(false_negative)))
    print("True positives:", int(np.sum(true_positive)))

    print("\nFEATURE COVERAGE")
    print("-" * 75)

    zero_feature_messages = int(np.sum(active_features == 0))

    print("Messages with at least one known feature:",
          int(np.sum(active_features > 0)))

    print("Messages with zero known features:",
          zero_feature_messages)

    print("Average active features per message:",
          round(float(np.mean(active_features)), 2))

    print("Minimum active features:",
          int(np.min(active_features)))

    print("Maximum active features:",
          int(np.max(active_features)))

    print("\nSCAM PROBABILITY DISTRIBUTION")
    print("-" * 75)

    for percentile in [0, 10, 25, 50, 75, 90, 100]:
        value = float(np.percentile(probabilities, percentile))
        print(f"{percentile}th percentile: {value * 100:.2f}%")

    print("\nPREDICTION CONFIDENCE GROUPS")
    print("-" * 75)

    for lower, upper in [
        (0.50, 0.55),
        (0.55, 0.60),
        (0.60, 0.70),
        (0.70, 0.80),
        (0.80, 0.90),
        (0.90, 1.01)
    ]:
        count = int(np.sum(
            (probabilities >= lower) &
            (probabilities < upper)
        ))

        print(
            f"{lower * 100:.0f}% to below {min(upper, 1.0) * 100:.0f}%: "
            f"{count}"
        )

    show_examples(
        "FALSE POSITIVES - LEGITIMATE MESSAGES FLAGGED AS SCAM",
        messages, actual, predicted, probabilities,
        false_positive
    )

    show_examples(
        "FALSE NEGATIVES - SPAM MESSAGES MISSED",
        messages, actual, predicted, probabilities,
        false_negative,
        limit=15
    )

    print("\n" + "=" * 75)
    print("DIAGNOSTIC COMPLETED")
    print("No model, dataset or database files were modified.")
    print("=" * 75)


if __name__ == "__main__":
    main()
