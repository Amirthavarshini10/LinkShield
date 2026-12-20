import csv
import random
import math
from pathlib import Path

from ml.tfidf import TFIDFVectorizer
from ml.logistic_regression import LogisticRegression


BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "dataset.csv"


def load_dataset():
    """Load labelled messages from CSV or TSV."""

    texts = []
    labels = []

    with DATASET_PATH.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        first_line = file.readline()
        file.seek(0)

        delimiter = "\t" if "\t" in first_line else ","

        reader = csv.DictReader(file, delimiter=delimiter)

        if not reader.fieldnames or not {"text", "label"}.issubset(
            {name.strip() for name in reader.fieldnames if name}
        ):
            raise ValueError(
                "Dataset must contain text and label columns."
            )

        for row in reader:
            text = (row.get("text") or "").strip()
            label = (row.get("label") or "").strip().lower()

            if not text:
                continue

            if label == "scam":
                labels.append(1)
                texts.append(text)

            elif label == "legitimate":
                labels.append(0)
                texts.append(text)

    if not texts:
        raise ValueError("No valid dataset records found.")

    if len(set(labels)) != 2:
        raise ValueError(
            "Dataset must contain both Scam and Legitimate classes."
        )

    print("Dataset loaded successfully.")
    print("Scam records:", labels.count(1))
    print("Legitimate records:", labels.count(0))

    return texts, labels


def stratified_split(texts, labels, test_ratio=0.25):
    """Split data while preserving both classes."""

    rng = random.Random(21)

    scam_indices = [
        i for i, label in enumerate(labels) if label == 1
    ]

    legitimate_indices = [
        i for i, label in enumerate(labels) if label == 0
    ]

    if len(scam_indices) < 2 or len(legitimate_indices) < 2:
        raise ValueError("Not enough samples in each class.")

    test_indices = []

    for indices in (scam_indices, legitimate_indices):
        indices = indices.copy()
        rng.shuffle(indices)

        test_count = max(
            1,
            math.ceil(len(indices) * test_ratio)
        )

        test_indices.extend(indices[:test_count])

    test_set = set(test_indices)

    train_indices = [
        i for i in range(len(texts))
        if i not in test_set
    ]

    rng.shuffle(train_indices)
    rng.shuffle(test_indices)

    X_train = [texts[i] for i in train_indices]
    y_train = [labels[i] for i in train_indices]

    X_test = [texts[i] for i in test_indices]
    y_test = [labels[i] for i in test_indices]

    return X_train, X_test, y_train, y_test


def calculate_metrics(y_true, y_pred):
    """Calculate binary classification metrics."""

    tp = sum(
        1 for actual, predicted in zip(y_true, y_pred)
        if actual == 1 and predicted == 1
    )

    tn = sum(
        1 for actual, predicted in zip(y_true, y_pred)
        if actual == 0 and predicted == 0
    )

    fp = sum(
        1 for actual, predicted in zip(y_true, y_pred)
        if actual == 0 and predicted == 1
    )

    fn = sum(
        1 for actual, predicted in zip(y_true, y_pred)
        if actual == 1 and predicted == 0
    )

    total = len(y_true)

    accuracy = (tp + tn) / total if total else 0
    precision = tp / (tp + fp) if (tp + fp) else 0
    recall = tp / (tp + fn) if (tp + fn) else 0

    f1_score = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) else 0
    )

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1_score,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn
    }


def evaluate():
    texts, labels = load_dataset()

    X_train, X_test, y_train, y_test = stratified_split(
        texts, labels
    )

    # Fit TF-IDF only on training data to prevent data leakage.
    vectorizer = TFIDFVectorizer()

    X_train_features = vectorizer.fit_transform(X_train)
    X_test_features = vectorizer.transform(X_test)

    # Use the same class weighting as the training script.
    model = LogisticRegression(
        learning_rate=0.1,
        epochs=2000,
        regularization=0.01,
        class_weight="balanced"
    )

    model.fit(X_train_features, y_train)

    predictions = model.predict(X_test_features)

    metrics = calculate_metrics(y_test, predictions)

    print("\n" + "=" * 50)
    print("       LINKSHIELD ML MODEL EVALUATION")
    print("=" * 50)

    print("Total samples:", len(texts))
    print("Training samples:", len(X_train))
    print("Testing samples:", len(X_test))

    print("\nMODEL PERFORMANCE")
    print("-" * 35)

    print(f"Accuracy : {metrics['accuracy'] * 100:.2f}%")
    print(f"Precision: {metrics['precision'] * 100:.2f}%")
    print(f"Recall   : {metrics['recall'] * 100:.2f}%")
    print(f"F1-score : {metrics['f1_score'] * 100:.2f}%")

    print("\nCONFUSION MATRIX")
    print("-" * 35)
    print("                 Predicted")
    print("                 Legit  Scam")
    print(f"Actual Legit     {metrics['tn']:5} {metrics['fp']:5}")
    print(f"Actual Scam      {metrics['fn']:5} {metrics['tp']:5}")

    print("\nEvaluation completed!")
    print("The saved model.json was not modified.")
    print("=" * 50)


if __name__ == "__main__":
    evaluate()
