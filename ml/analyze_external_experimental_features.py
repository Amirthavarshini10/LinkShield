
import numpy as np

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


def explain_message(message, actual_label, vectorizer, model):

    features = vectorizer._generate_features(message)

    row = vectorizer.transform([message]).getrow(0)

    contributions = []

    for column, value in zip(row.indices, row.data):

        feature = next(
            (
                name for name, index in vectorizer.vocabulary.items()
                if index == column
            ),
            None
        )

        if feature is None:
            continue

        contribution = float(value * model.weights[column])

        contributions.append({
            "feature": feature,
            "contribution": contribution
        })

    logit = float((row @ model.weights).item() + model.bias)

    probability = model.sigmoid(
        np.asarray([logit])
    )[0]

    prediction = int(probability >= THRESHOLD)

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

    known_features = set(vectorizer.vocabulary)

    unknown = [
        feature for feature in features
        if feature not in known_features
    ]

    print("\n" + "=" * 90)
    print("MESSAGE FEATURE CONTRIBUTION ANALYSIS")
    print("=" * 90)

    print("\nMESSAGE:")
    print(message)

    print("\nCLASSIFICATION")
    print("-" * 90)
    print("Actual:", "SPAM" if actual_label == 1 else "LEGITIMATE")
    print("Predicted:", "SPAM" if prediction == 1 else "LEGITIMATE")
    print(f"Scam probability: {probability * 100:.2f}%")
    print(f"Legitimate probability: {(1 - probability) * 100:.2f}%")
    print(f"Model bias: {model.bias:+.6f}")
    print(f"Final logit: {logit:+.6f}")

    print("\nFEATURES PUSHING TOWARDS SCAM")
    print("-" * 90)

    if positive:

        for item in positive[:12]:
            print(
                f'{item["feature"]:35} '
                f'{item["contribution"]:+.6f}'
            )

    else:
        print("No positive feature contributions.")

    print("\nFEATURES PUSHING TOWARDS LEGITIMATE")
    print("-" * 90)

    if negative:

        for item in negative[:12]:
            print(
                f'{item["feature"]:35} '
                f'{item["contribution"]:+.6f}'
            )

    else:
        print("No negative feature contributions.")

    print("\nUNKNOWN FEATURES")
    print("-" * 90)

    if unknown:
        print(", ".join(unknown))
    else:
        print("None")


def select_examples(messages, labels, probabilities, predictions):

    false_positive_indices = np.where(
        (labels == 0) & (predictions == 1)
    )[0]

    false_negative_indices = np.where(
        (labels == 1) & (predictions == 0)
    )[0]

    # Strongest false positives first.
    false_positive_indices = sorted(
        false_positive_indices,
        key=lambda i: probabilities[i],
        reverse=True
    )

    # Strongest false negatives first: lowest scam probability.
    false_negative_indices = sorted(
        false_negative_indices,
        key=lambda i: probabilities[i]
    )

    # Also inspect borderline errors closest to 50%.
    borderline_fp = sorted(
        false_positive_indices,
        key=lambda i: abs(probabilities[i] - THRESHOLD)
    )

    borderline_fn = sorted(
        false_negative_indices,
        key=lambda i: abs(probabilities[i] - THRESHOLD)
    )

    selected = []
    used = set()

    groups = [
        ("HIGH-CONFIDENCE FALSE POSITIVES", false_positive_indices[:5]),
        ("BORDERLINE FALSE POSITIVES", borderline_fp[:5]),
        ("HIGH-CONFIDENCE FALSE NEGATIVES", false_negative_indices[:5]),
        ("BORDERLINE FALSE NEGATIVES", borderline_fn[:5])
    ]

    for title, indices in groups:

        print("\n" + "#" * 90)
        print(title)
        print("#" * 90)

        if not indices:
            print("No examples in this category.")
            continue

        for index in indices:

            print(
                f"\nSelected message probability: "
                f"{probabilities[index] * 100:.2f}%"
            )

            print(messages[index])

            if index not in used:
                selected.append(index)
                used.add(index)

    return selected


def main():

    print("=" * 90)
    print("LINKSHIELD - EXPERIMENTAL EXTERNAL FEATURE ANALYSIS")
    print("=" * 90)

    train_texts, train_labels = load_dataset()

    train_labels = np.asarray(
        train_labels,
        dtype=int
    )

    external_texts, external_labels = load_external_dataset()

    print("\nDATASET SUMMARY")
    print("-" * 90)
    print("Training messages:", len(train_texts))
    print("External messages:", len(external_texts))

    # Train temporary experimental model.
    print("\nTRAINING EXPERIMENTAL MODEL")
    print("-" * 90)

    vectorizer = ExperimentalTFIDFVectorizer()

    X_train = vectorizer.fit_transform(train_texts)

    model = LogisticRegression(
        learning_rate=0.1,
        epochs=2000,
        regularization=0.01,
        class_weight="balanced"
    )

    model.fit(X_train, train_labels)

    X_external = vectorizer.transform(external_texts)

    probabilities = model.predict_proba(X_external)

    predictions = (
        probabilities >= THRESHOLD
    ).astype(int)

    print("Vocabulary size:", len(vectorizer.vocabulary))
    print("Threshold:", THRESHOLD)
    print("Training completed.")

    selected_indices = select_examples(
        external_texts,
        external_labels,
        probabilities,
        predictions
    )

    for number, index in enumerate(selected_indices, start=1):

        print("\n\n")
        print("#" * 90)
        print(f"DETAILED EXPLANATION {number}")
        print("#" * 90)

        explain_message(
            external_texts[index],
            int(external_labels[index]),
            vectorizer,
            model
        )

    print("\n" + "=" * 90)
    print("EXPERIMENTAL FEATURE ANALYSIS COMPLETED")
    print("=" * 90)

    print("UCI data used for training: NO")
    print("Production model modified: NO")
    print("Training dataset modified: NO")
    print("External dataset modified: NO")
    print("SQLite database modified: NO")


if __name__ == "__main__":
    main()
