
import math
from collections import Counter

from ml.train_model import load_dataset, calculate_metrics
from ml.tfidf import TFIDFVectorizer
from ml.logistic_regression import LogisticRegression
from ml.tune_class_weights import create_three_way_split


def explain_false_positive(message, model, vectorizer, number):

    weights = model.weights
    bias = float(model.bias)

    features = vectorizer._generate_features(message)
    counts = Counter(features)
    total_features = len(features)

    print("\n" + "=" * 70)
    print(f"FALSE POSITIVE {number} - FEATURE EXPLANATION")
    print("=" * 70)

    print("\nMESSAGE:")
    print(message)

    if total_features == 0:
        print("\nNo usable features found.")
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

    print("\nPREDICTION RESULTS")
    print("-" * 70)
    print("Prediction:", prediction)
    print(f"Scam probability: {probability * 100:.2f}%")
    print(
        f"Legitimate probability: "
        f"{(1 - probability) * 100:.2f}%"
    )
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


def main():

    texts, labels = load_dataset()

    (
        (train_texts, y_train),
        (validation_texts, y_validation),
        (test_texts, y_test)
    ) = create_three_way_split(texts, labels)

    print("=" * 70)
    print("LINKSHIELD FINAL TEST EVALUATION")
    print("=" * 70)

    print("\nDATASET SPLIT")
    print("-" * 70)
    print("Training samples:", len(train_texts))
    print("Validation samples:", len(validation_texts))
    print("Untouched test samples:", len(test_texts))

    vectorizer = TFIDFVectorizer()

    X_train = vectorizer.fit_transform(train_texts)
    X_test = vectorizer.transform(test_texts)

    model = LogisticRegression(
        learning_rate=0.1,
        epochs=2000,
        regularization=0.01,
        class_weight="balanced"
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    metrics = calculate_metrics(y_test, predictions)

    print("\nFINAL TEST RESULTS")
    print("-" * 70)

    for key, value in metrics.items():
        print(f"{key}: {value}")

    false_positives = []

    print("\nFALSE POSITIVES")
    print("-" * 70)

    for index, (actual, predicted) in enumerate(
        zip(y_test, predictions)
    ):

        if int(actual) == 0 and int(predicted) == 1:

            message = test_texts[index]
            false_positives.append(message)

            print(f"\nMessage {len(false_positives)}:")
            print(message)

    print("\nTotal false positives:", len(false_positives))

    if false_positives:

        print("\n\n")
        print("=" * 70)
        print("FALSE POSITIVE FEATURE ANALYSIS")
        print("=" * 70)

        for index, message in enumerate(
            false_positives,
            start=1
        ):

            explain_false_positive(
                message,
                model,
                vectorizer,
                index
            )

    else:
        print("\nNo false positives found.")

    print("\n" + "=" * 70)
    print("EVALUATION COMPLETED")
    print("=" * 70)
    print("Explanations use the same temporary evaluation model.")
    print("No model or dataset files were modified.")


if __name__ == "__main__":
    main()
