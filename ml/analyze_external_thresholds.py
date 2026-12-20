

import numpy as np

from ml.train_model import load_dataset
from ml.logistic_regression import LogisticRegression
from ml.text_preprocessing import preprocess_text
from ml.tfidf import TFIDFVectorizer


DATASET_PATH = "ml/external_test/SMSSpamCollection"

THRESHOLDS = [0.30, 0.35, 0.40, 0.45, 0.50]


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


def calculate_metrics(y_true, y_pred):

    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))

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

    accuracy = (tp + tn) / len(y_true)
    macro_f1 = (scam_f1 + legitimate_f1) / 2

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "scam_f1": scam_f1,
        "legitimate_recall": legitimate_recall,
        "macro_f1": macro_f1,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp
    }


def main():

    print("=" * 95)
    print("LINKSHIELD - EXPERIMENTAL MODEL THRESHOLD ANALYSIS")
    print("=" * 95)

    # Load existing LinkShield training data.
    train_texts, train_labels = load_dataset()
    train_labels = np.asarray(train_labels, dtype=int)

    # Load independent UCI SMS data.
    external_texts, external_labels = load_external_dataset()

    print("\nDATASET SUMMARY")
    print("-" * 95)
    print("Training messages:", len(train_texts))
    print("External messages:", len(external_texts))
    print("External legitimate:", int(np.sum(external_labels == 0)))
    print("External spam:", int(np.sum(external_labels == 1)))

    # Train the experimental model once.
    print("\nTRAINING EXPERIMENTAL MODEL")
    print("-" * 95)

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

    # Calculate probabilities once. Only the decision threshold changes.
    probabilities = model.predict_proba(X_external)

    print("Vocabulary size:", len(vectorizer.vocabulary))
    print("Model training completed.")

    results = []

    print("\nTHRESHOLD COMPARISON")
    print("=" * 95)

    print(
        f"{'Threshold':<12}"
        f"{'Accuracy':<12}"
        f"{'Precision':<12}"
        f"{'Recall':<12}"
        f"{'Scam F1':<12}"
        f"{'Macro F1':<12}"
        f"{'FP':<10}"
        f"{'FN':<10}"
    )

    print("-" * 95)

    for threshold in THRESHOLDS:

        predictions = (
            probabilities >= threshold
        ).astype(int)

        metrics = calculate_metrics(
            external_labels,
            predictions
        )

        results.append((threshold, metrics))

        print(
            f"{threshold:<12.2f}"
            f"{metrics['accuracy'] * 100:<12.2f}"
            f"{metrics['precision'] * 100:<12.2f}"
            f"{metrics['recall'] * 100:<12.2f}"
            f"{metrics['scam_f1'] * 100:<12.2f}"
            f"{metrics['macro_f1'] * 100:<12.2f}"
            f"{metrics['fp']:<10}"
            f"{metrics['fn']:<10}"
        )

    print("\nDETAILED CONFUSION MATRICES")
    print("=" * 95)

    for threshold, metrics in results:

        print(f"\nTHRESHOLD: {threshold:.2f}")
        print("-" * 95)
        print("True negatives:", metrics["tn"])
        print("False positives:", metrics["fp"])
        print("False negatives:", metrics["fn"])
        print("True positives:", metrics["tp"])
        print(
            "Scam recall:",
            f"{metrics['recall'] * 100:.2f}%"
        )
        print(
            "Legitimate recall:",
            f"{metrics['legitimate_recall'] * 100:.2f}%"
        )
        print(
            "Macro F1:",
            f"{metrics['macro_f1'] * 100:.2f}%"
        )

    # Diagnostic only: highlight thresholds with at least 85% scam recall.
    eligible = [
        (threshold, metrics)
        for threshold, metrics in results
        if metrics["recall"] >= 0.85
    ]

    print("\nTHRESHOLD OBSERVATIONS")
    print("=" * 95)

    if eligible:

        best = max(
            eligible,
            key=lambda item: item[1]["macro_f1"]
        )

        print("Thresholds with at least 85% scam recall:")

        for threshold, metrics in eligible:
            print(
                f"Threshold {threshold:.2f} | "
                f"Scam recall {metrics['recall'] * 100:.2f}% | "
                f"Macro F1 {metrics['macro_f1'] * 100:.2f}% | "
                f"FP {metrics['fp']} | FN {metrics['fn']}"
            )

        print("\nHighest macro F1 among eligible thresholds:")
        print("Threshold:", best[0])
        print(
            "Macro F1:",
            f"{best[1]['macro_f1'] * 100:.2f}%"
        )

    else:
        print(
            "None of the tested thresholds achieved "
            "at least 85% scam recall."
        )

    print("\n" + "=" * 95)
    print("THRESHOLD ANALYSIS COMPLETED")
    print("=" * 95)

    print("UCI data used for training: NO")
    print("Production model modified: NO")
    print("Training dataset modified: NO")
    print("SQLite database modified: NO")
    print("Threshold changes applied to production: NO")


if __name__ == "__main__":
    main()
