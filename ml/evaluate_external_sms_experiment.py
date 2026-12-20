
from collections import Counter

import numpy as np

from ml.train_model import load_dataset
from ml.tfidf import TFIDFVectorizer
from ml.logistic_regression import LogisticRegression

from ml.text_preprocessing import preprocess_text


DATASET_PATH = "ml/external_test/SMSSpamCollection"
THRESHOLD = 0.5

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

        for line_number, line in enumerate(file, start=1):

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
            "Check the dataset path and file format."
        )

    return messages, np.asarray(labels, dtype=int)


def calculate_metrics(y_true, y_pred):

    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))

    accuracy = (tp + tn) / len(y_true)

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0

    scam_f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    legitimate_precision = (
        tn / (tn + fn) if tn + fn else 0
    )

    legitimate_recall = (
        tn / (tn + fp) if tn + fp else 0
    )

    legitimate_f1 = (
        2 * legitimate_precision * legitimate_recall /
        (legitimate_precision + legitimate_recall)
        if legitimate_precision + legitimate_recall else 0
    )

    macro_f1 = (scam_f1 + legitimate_f1) / 2

    return {
        "accuracy": accuracy,
        "scam_precision": precision,
        "scam_recall": recall,
        "scam_f1_score": scam_f1,
        "legitimate_precision": legitimate_precision,
        "legitimate_recall": legitimate_recall,
        "legitimate_f1_score": legitimate_f1,
        "macro_f1_score": macro_f1,
        "confusion_matrix": {
            "true_negative": tn,
            "false_positive": fp,
            "false_negative": fn,
            "true_positive": tp
        }
    }


def train_and_evaluate(
    name,
    vectorizer,
    train_texts,
    train_labels,
    external_texts,
    external_labels
):

    print("\n" + "=" * 85)
    print(name)
    print("=" * 85)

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

    metrics = calculate_metrics(
        external_labels,
        predictions
    )

    print("\nMODEL DETAILS")
    print("-" * 85)
    print("Training records:", len(train_texts))
    print("External test records:", len(external_texts))
    print("Vocabulary size:", len(vectorizer.vocabulary))
    print("Threshold:", THRESHOLD)

    print("\nEXTERNAL TEST RESULTS")
    print("-" * 85)

    for key, value in metrics.items():
        if key != "confusion_matrix":
            print(f"{key}: {value * 100:.2f}%")

    print("\nCONFUSION MATRIX")
    print("-" * 85)

    for key, value in metrics["confusion_matrix"].items():
        print(f"{key}: {value}")

    false_positives = []
    false_negatives = []

    for index, (actual, predicted) in enumerate(
        zip(external_labels, predictions)
    ):

        if actual == 0 and predicted == 1:
            false_positives.append(
                (external_texts[index], probabilities[index])
            )

        elif actual == 1 and predicted == 0:
            false_negatives.append(
                (external_texts[index], probabilities[index])
            )

    print("\nFALSE POSITIVES:", len(false_positives))
    print("-" * 85)

    for message, probability in false_positives[:15]:
        print(f"{probability * 100:.2f}% | {message}")

    print("\nFALSE NEGATIVES:", len(false_negatives))
    print("-" * 85)

    for message, probability in false_negatives[:15]:
        print(f"{probability * 100:.2f}% | {message}")

    return metrics


def main():

    print("=" * 85)
    print("LINKSHIELD - EXTERNAL SMS EXPERIMENT")
    print("=" * 85)

    # Load the existing LinkShield training dataset.
    train_texts, train_labels = load_dataset()

    train_labels = np.asarray(train_labels, dtype=int)

    # Load the independent UCI benchmark.
    external_texts, external_labels = load_external_dataset()

    print("\nDATASET SUMMARY")
    print("-" * 85)
    print("Training dataset:", len(train_texts))
    print("External dataset:", len(external_texts))
    print(
        "External legitimate:",
        int(np.sum(external_labels == 0))
    )
    print(
        "External spam:",
        int(np.sum(external_labels == 1))
    )

    print("\nIMPORTANT")
    print("-" * 85)
    print("UCI messages are used only for external evaluation.")
    print("No UCI messages are used for model training.")
    print("Both models use the same training records.")

    # Model 1: Original TF-IDF.
    baseline_metrics = train_and_evaluate(
        "MODEL 1 - ORIGINAL TF-IDF",
        TFIDFVectorizer(),
        train_texts,
        train_labels,
        external_texts,
        external_labels
    )

    # Model 2: Exclude selected standalone unigrams.
    experimental_metrics = train_and_evaluate(
        "MODEL 2 - COMMON UNIGRAMS EXCLUDED",
        ExperimentalTFIDFVectorizer(),
        train_texts,
        train_labels,
        external_texts,
        external_labels
    )

    print("\n" + "=" * 85)
    print("FINAL EXTERNAL MODEL COMPARISON")
    print("=" * 85)

    print("\nBASELINE MODEL")
    for key, value in baseline_metrics.items():
        print(f"{key}: {value}")

    print("\nEXPERIMENTAL MODEL")
    for key, value in experimental_metrics.items():
        print(f"{key}: {value}")

    print("\n" + "=" * 85)
    print("EXTERNAL EXPERIMENT COMPLETED")
    print("=" * 85)

    print("Production model modified: NO")
    print("Training dataset modified: NO")
    print("External dataset modified: NO")
    print("SQLite database modified: NO")


if __name__ == "__main__":
    main()
