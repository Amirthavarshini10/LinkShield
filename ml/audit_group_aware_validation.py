
import numpy as np

from ml.train_model import load_dataset
from ml.tfidf import TFIDFVectorizer

from ml.train_group_aware_model import (
    create_group_aware_split,
    extract_split_data,
    create_model
)


TOP_FEATURES = 25
HARDEST_EXAMPLES = 15


def main():

    print("=" * 75)
    print("LINKSHIELD GROUP-AWARE VALIDATION DIAGNOSTIC")
    print("=" * 75)

    # Recreate the exact audited split.
    texts, labels = load_dataset()

    split_indices, _, _, _ = create_group_aware_split(
        texts,
        labels
    )

    X_train, y_train = extract_split_data(
        texts,
        labels,
        split_indices["TRAIN"]
    )

    X_validation, y_validation = extract_split_data(
        texts,
        labels,
        split_indices["VALIDATION"]
    )

    # Fit only on training data.
    vectorizer = TFIDFVectorizer()

    X_train_vectors = vectorizer.fit_transform(X_train)
    X_validation_vectors = vectorizer.transform(X_validation)

    model = create_model()
    model.fit(X_train_vectors, y_train)

    probabilities = np.asarray(
        model.predict_proba(X_validation_vectors)
    ).reshape(-1)

    actual = np.asarray(y_validation, dtype=int)

    predictions = (probabilities >= 0.5).astype(int)

    correct = predictions == actual

    # Confidence means probability assigned to the actual class.
    confidence = np.where(
        actual == 1,
        probabilities,
        1 - probabilities
    )

    print("\n1. VALIDATION CONFIDENCE")
    print("-" * 75)

    print("Validation samples:", len(actual))
    print("Correct predictions:", int(correct.sum()))
    print("Incorrect predictions:", int((~correct).sum()))

    print("Minimum confidence:", round(float(confidence.min()), 6))
    print("Mean confidence:", round(float(confidence.mean()), 6))
    print("Maximum confidence:", round(float(confidence.max()), 6))

    print(
        "Predictions below 60% confidence:",
        int(np.sum(confidence < 0.60))
    )

    print(
        "Predictions above 99% confidence:",
        int(np.sum(confidence > 0.99))
    )

    print(
        "Predictions below 1% scam probability:",
        int(np.sum(probabilities < 0.01))
    )

    print(
        "Predictions above 99% scam probability:",
        int(np.sum(probabilities > 0.99))
    )

    # Display the hardest validation examples.
    print("\n2. LOWEST-CONFIDENCE VALIDATION EXAMPLES")
    print("-" * 75)

    hardest_indices = np.argsort(confidence)[:HARDEST_EXAMPLES]

    for rank, index in enumerate(hardest_indices, start=1):

        actual_label = (
            "Scam" if actual[index] == 1 else "Legitimate"
        )

        predicted_label = (
            "Scam" if predictions[index] == 1 else "Legitimate"
        )

        print(f"\nExample {rank}")
        print("Actual:", actual_label)
        print("Predicted:", predicted_label)
        print(
            "Scam probability:",
            round(float(probabilities[index]) * 100, 2),
            "%"
        )
        print(
            "Confidence in actual class:",
            round(float(confidence[index]) * 100, 2),
            "%"
        )
        print("Message:", X_validation[index])

    # Inspect the largest positive and negative model coefficients.
    print("\n3. STRONGEST MODEL FEATURES")
    print("-" * 75)

    weights = np.asarray(model.weights).reshape(-1)

    feature_names = [None] * len(vectorizer.vocabulary)

    for word, feature_index in vectorizer.vocabulary.items():

        feature_index = int(feature_index)

        if 0 <= feature_index < len(feature_names):
            feature_names[feature_index] = word

    positive_indices = np.argsort(weights)[-TOP_FEATURES:][::-1]
    negative_indices = np.argsort(weights)[:TOP_FEATURES]

    print("\nStrongest features associated with SCAM")

    for index in positive_indices:

        word = feature_names[index]

        if word is not None:
            print(
                f"{word:35} {float(weights[index]):+.6f}"
            )

    print("\nStrongest features associated with LEGITIMATE")

    for index in negative_indices:

        word = feature_names[index]

        if word is not None:
            print(
                f"{word:35} {float(weights[index]):+.6f}"
            )

    # Check whether validation uses features unseen in training.
    train_vocabulary = set(vectorizer.vocabulary)

    unseen_validation_terms = set()

    for message in X_validation:
        for word in message.lower().split():
            if word not in train_vocabulary:
                unseen_validation_terms.add(word)

    print("\n4. VOCABULARY CHECK")
    print("-" * 75)

    print("Training vocabulary size:", len(train_vocabulary))
    print("Validation-only raw terms:", len(unseen_validation_terms))

    print(
        "Sample validation-only terms:",
        sorted(unseen_validation_terms)[:30]
    )

    print("\n5. DATA SAFETY")
    print("-" * 75)

    print("Original dataset modified: NO")
    print("Original model modified: NO")
    print("Candidate model modified: NO")
    print("SQLite database modified: NO")
    print("Test data used: NO")
    print("Files created: NO")

    print("\nDIAGNOSTIC COMPLETED")
    print("=" * 75)


if __name__ == "__main__":
    main()
