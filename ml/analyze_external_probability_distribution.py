
import numpy as np
from collections import Counter

from ml.train_model import load_dataset
from ml.tfidf import TFIDFVectorizer
from ml.logistic_regression import LogisticRegression
from ml.text_preprocessing import preprocess_text


DATASET_PATH = "ml/external_test/SMSSpamCollection"
THRESHOLD = 0.50

COMMON_UNIGRAMS = {
    "a", "an", "the", "to", "you", "your",
    "this", "that", "it", "is", "are", "was",
    "were", "has", "have", "had", "been",
    "be", "and", "or", "of", "for", "in",
    "on", "at", "by", "with", "from", "as",
    "we", "they", "he", "she", "i", "me",
    "my", "our", "their", "his", "her",
    "please"
}


class ExperimentalTFIDFVectorizer(TFIDFVectorizer):

    def _generate_features(self, document):

        tokens = preprocess_text(document).split()
        features = []

        min_n, max_n = self.ngram_range

        for n in range(min_n, max_n + 1):

            for index in range(len(tokens) - n + 1):

                feature_tokens = tokens[index:index + n]

                if (
                    n == 1
                    and feature_tokens[0] in COMMON_UNIGRAMS
                ):
                    continue

                features.append(" ".join(feature_tokens))

        return features


def load_external_dataset():

    messages = []
    labels = []

    with open(
        DATASET_PATH,
        "r",
        encoding="utf-8",
        errors="replace"
    ) as file:

        for line in file:

            line = line.rstrip("\r\n")

            if "\t" not in line:
                continue

            label, message = line.split("\t", 1)

            label = label.strip().lower()
            message = message.strip()

            if not message:
                continue

            if label == "spam":
                labels.append(1)

            elif label == "ham":
                labels.append(0)

            else:
                continue

            messages.append(message)

    if not messages:
        raise ValueError(
            "No valid external messages found. "
            "Check the dataset path."
        )

    return messages, np.asarray(labels, dtype=int)


def print_distribution(title, probabilities):

    print("\n" + title)
    print("-" * 85)

    ranges = [
        (0.00, 0.10),
        (0.10, 0.20),
        (0.20, 0.30),
        (0.30, 0.40),
        (0.40, 0.45),
        (0.45, 0.50),
        (0.50, 0.55),
        (0.55, 0.60),
        (0.60, 0.70),
        (0.70, 0.80),
        (0.80, 0.90),
        (0.90, 1.00)
    ]

    total = len(probabilities)

    print(
        f"{'Probability Range':<22}"
        f"{'Messages':<15}"
        f"{'Percentage':<15}"
    )

    for lower, upper in ranges:

        if upper == 1.00:
            mask = (
                (probabilities >= lower)
                & (probabilities <= upper)
            )
        else:
            mask = (
                (probabilities >= lower)
                & (probabilities < upper)
            )

        count = int(np.sum(mask))
        percentage = count / total * 100 if total else 0

        print(
            f"{lower:.2f} - {upper:.2f}"
            f"{'':<10}{count:<15}{percentage:.2f}%"
        )

    print("Total:", total)


def print_probability_summary(title, probabilities):

    print("\n" + title)
    print("-" * 85)

    if len(probabilities) == 0:
        print("No messages in this category.")
        return

    print("Count:", len(probabilities))
    print(f"Minimum: {np.min(probabilities) * 100:.2f}%")
    print(f"Maximum: {np.max(probabilities) * 100:.2f}%")
    print(f"Mean: {np.mean(probabilities) * 100:.2f}%")
    print(f"Median: {np.median(probabilities) * 100:.2f}%")
    print(
        f"Standard deviation: "
        f"{np.std(probabilities) * 100:.2f}%"
    )


def print_examples(title, messages, probabilities, indices):

    print("\n" + title)
    print("-" * 85)

    if len(indices) == 0:
        print("No examples found.")
        return

    for index in indices[:10]:

        print(
            f"\nProbability: {probabilities[index] * 100:.2f}%"
        )
        print("Message:", messages[index])


def main():

    print("=" * 85)
    print("LINKSHIELD - EXTERNAL PROBABILITY DISTRIBUTION ANALYSIS")
    print("=" * 85)

    # Load existing LinkShield training dataset.
    train_texts, train_labels = load_dataset()
    train_labels = np.asarray(train_labels, dtype=int)

    # Load independent external SMS dataset.
    external_texts, external_labels = load_external_dataset()

    print("\nDATASET SUMMARY")
    print("-" * 85)
    print("Training messages:", len(train_texts))
    print("External messages:", len(external_texts))
    print("Legitimate messages:", int(np.sum(external_labels == 0)))
    print("Spam messages:", int(np.sum(external_labels == 1)))

    # Train the same experimental model.
    print("\nTRAINING EXPERIMENTAL MODEL")
    print("-" * 85)

    vectorizer = ExperimentalTFIDFVectorizer()

    X_train = vectorizer.fit_transform(train_texts)
    X_external = vectorizer.transform(external_texts)

    model = LogisticRegression(
        learning_rate=0.1,
        epochs=2000,
        regularization=0.01,
        class_weight="balanced"
    )

    model.fit(X_train, train_labels)

    probabilities = model.predict_proba(X_external)

    predictions = (
        probabilities >= THRESHOLD
    ).astype(int)

    print("Vocabulary size:", len(vectorizer.vocabulary))
    print("Threshold:", THRESHOLD)
    print("Model training completed.")

    # Separate probabilities by actual class.
    legitimate_mask = external_labels == 0
    spam_mask = external_labels == 1

    legitimate_probabilities = probabilities[legitimate_mask]
    spam_probabilities = probabilities[spam_mask]

    # Separate correctly and incorrectly classified records.
    true_negative_mask = (
        (external_labels == 0) & (predictions == 0)
    )

    false_positive_mask = (
        (external_labels == 0) & (predictions == 1)
    )

    true_positive_mask = (
        (external_labels == 1) & (predictions == 1)
    )

    false_negative_mask = (
        (external_labels == 1) & (predictions == 0)
    )

    print("\nOVERALL PROBABILITY SUMMARY")
    print_probability_summary(
        "ALL EXTERNAL MESSAGES",
        probabilities
    )

    print_probability_summary(
        "LEGITIMATE MESSAGE PROBABILITIES",
        legitimate_probabilities
    )

    print_probability_summary(
        "SPAM MESSAGE PROBABILITIES",
        spam_probabilities
    )

    print_distribution(
        "LEGITIMATE MESSAGE DISTRIBUTION",
        legitimate_probabilities
    )

    print_distribution(
        "SPAM MESSAGE DISTRIBUTION",
        spam_probabilities
    )

    print("\nCLASSIFICATION GROUP SUMMARY")
    print("=" * 85)

    groups = [
        ("TRUE NEGATIVES", true_negative_mask),
        ("FALSE POSITIVES", false_positive_mask),
        ("TRUE POSITIVES", true_positive_mask),
        ("FALSE NEGATIVES", false_negative_mask)
    ]

    for name, mask in groups:

        group_probabilities = probabilities[mask]

        print_probability_summary(
            name,
            group_probabilities
        )

    # Show messages closest to the decision boundary.
    distance_from_threshold = np.abs(
        probabilities - THRESHOLD
    )

    boundary_indices = np.argsort(
        distance_from_threshold
    )[:15]

    print("\nMESSAGES CLOSEST TO THE 50% DECISION BOUNDARY")
    print("=" * 85)

    for index in boundary_indices:

        actual = (
            "SPAM"
            if external_labels[index] == 1
            else "LEGITIMATE"
        )

        predicted = (
            "SPAM"
            if predictions[index] == 1
            else "LEGITIMATE"
        )

        print("\nActual:", actual)
        print("Predicted:", predicted)
        print(
            f"Scam probability: {probabilities[index] * 100:.2f}%"
        )
        print("Message:", external_texts[index])

    # Show high-confidence false positives and false negatives.
    fp_indices = np.where(false_positive_mask)[0]
    fn_indices = np.where(false_negative_mask)[0]

    if len(fp_indices):
        fp_sorted = fp_indices[
            np.argsort(probabilities[fp_indices])[::-1]
        ]
    else:
        fp_sorted = fp_indices

    if len(fn_indices):
        fn_sorted = fn_indices[
            np.argsort(probabilities[fn_indices])
        ]
    else:
        fn_sorted = fn_indices

    print_examples(
        "HIGH-CONFIDENCE FALSE POSITIVES",
        external_texts,
        probabilities,
        fp_sorted
    )

    print_examples(
        "LOW-CONFIDENCE FALSE NEGATIVES",
        external_texts,
        probabilities,
        fn_sorted
    )

    print("\n" + "=" * 85)
    print("PROBABILITY DISTRIBUTION ANALYSIS COMPLETED")
    print("=" * 85)

    print("External data used for training: NO")
    print("Production model modified: NO")
    print("Training dataset modified: NO")
    print("SQLite database modified: NO")


if __name__ == "__main__":
    main()
