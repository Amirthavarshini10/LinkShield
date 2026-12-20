
import csv
import json
import random
from pathlib import Path

import numpy as np

from ml.tfidf import TFIDFVectorizer
from ml.logistic_regression import LogisticRegression


BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "dataset.csv"
MODEL_PATH = BASE_DIR / "model.json"

TEST_SIZE = 0.20
RANDOM_SEED = 42


def load_dataset():
    """Load labelled messages from CSV or TSV."""

    texts = []
    labels = []

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}"
        )

    with DATASET_PATH.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        first_line = file.readline()
        file.seek(0)

        delimiter = "\t" if "\t" in first_line else ","

        reader = csv.DictReader(file, delimiter=delimiter)

        if not reader.fieldnames:
            raise ValueError("Dataset header is missing.")

        reader.fieldnames = [
            name.strip() for name in reader.fieldnames
        ]

        if not {"text", "label"}.issubset(reader.fieldnames):
            raise ValueError(
                "Dataset must contain text and label columns."
            )

        for row in reader:

            text = (row.get("text") or "").strip()
            label = (row.get("label") or "").strip().lower()

            if not text or label not in {"scam", "legitimate"}:
                continue

            texts.append(text)
            labels.append(1 if label == "scam" else 0)

    if not texts:
        raise ValueError("No valid training samples found.")

    if len(set(labels)) != 2:
        raise ValueError("Dataset must contain both classes.")

    if labels.count(0) < 2 or labels.count(1) < 2:
        raise ValueError(
            "Each class must contain at least two samples."
        )

    return texts, labels


def stratified_split(texts, labels):
    """Create a reproducible stratified train/test split."""

    rng = random.Random(RANDOM_SEED)

    class_indices = {
        0: [],
        1: []
    }

    for index, label in enumerate(labels):
        class_indices[label].append(index)

    train_indices = []
    test_indices = []

    for label in [0, 1]:

        indices = class_indices[label].copy()
        rng.shuffle(indices)

        test_count = max(
            1,
            round(len(indices) * TEST_SIZE)
        )

        test_count = min(test_count, len(indices) - 1)

        test_indices.extend(indices[:test_count])
        train_indices.extend(indices[test_count:])

    rng.shuffle(train_indices)
    rng.shuffle(test_indices)

    X_train = [texts[i] for i in train_indices]
    y_train = [labels[i] for i in train_indices]

    X_test = [texts[i] for i in test_indices]
    y_test = [labels[i] for i in test_indices]

    return X_train, X_test, y_train, y_test


def calculate_metrics(actual, predicted):
    """Calculate binary classification evaluation metrics."""

    actual = np.asarray(actual, dtype=int)
    predicted = np.asarray(predicted, dtype=int)

    tp = int(np.sum((actual == 1) & (predicted == 1)))
    tn = int(np.sum((actual == 0) & (predicted == 0)))
    fp = int(np.sum((actual == 0) & (predicted == 1)))
    fn = int(np.sum((actual == 1) & (predicted == 0)))

    accuracy = (tp + tn) / len(actual)

    precision = (
        tp / (tp + fp)
        if (tp + fp) > 0 else 0.0
    )

    recall = (
        tp / (tp + fn)
        if (tp + fn) > 0 else 0.0
    )

    f1_score = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0 else 0.0
    )

    legitimate_precision = (
        tn / (tn + fn)
        if (tn + fn) > 0 else 0.0
    )

    legitimate_recall = (
        tn / (tn + fp)
        if (tn + fp) > 0 else 0.0
    )

    legitimate_f1 = (
        2 * legitimate_precision * legitimate_recall /
        (legitimate_precision + legitimate_recall)
        if (legitimate_precision + legitimate_recall) > 0
        else 0.0
    )

    macro_f1 = (f1_score + legitimate_f1) / 2

    return {
        "accuracy": round(float(accuracy), 4),
        "scam_precision": round(float(precision), 4),
        "scam_recall": round(float(recall), 4),
        "scam_f1_score": round(float(f1_score), 4),
        "legitimate_precision": round(
            float(legitimate_precision), 4
        ),
        "legitimate_recall": round(
            float(legitimate_recall), 4
        ),
        "legitimate_f1_score": round(
            float(legitimate_f1), 4
        ),
        "macro_f1_score": round(float(macro_f1), 4),
        "confusion_matrix": {
            "labels": ["legitimate", "scam"],
            "actual_legitimate": {
                "predicted_legitimate": tn,
                "predicted_scam": fp
            },
            "actual_scam": {
                "predicted_legitimate": fn,
                "predicted_scam": tp
            }
        }
    }


def create_model():
    """Create a fresh class-weighted Logistic Regression model."""

    return LogisticRegression(
        learning_rate=0.1,
        epochs=2000,
        regularization=0.01,
        class_weight="balanced"
    )


def evaluate_model(X_train, X_test, y_train, y_test):
    """Train on training data and evaluate on unseen test data."""

    vectorizer = TFIDFVectorizer()

    X_train_vectors = vectorizer.fit_transform(X_train)
    X_test_vectors = vectorizer.transform(X_test)

    model = create_model()
    model.fit(X_train_vectors, y_train)

    predictions = model.predict(X_test_vectors)

    return calculate_metrics(y_test, predictions)


def train_final_model(texts, labels, evaluation_metrics):
    """Train the deployment model using the complete dataset."""

    vectorizer = TFIDFVectorizer()

    X = vectorizer.fit_transform(texts)

    model = create_model()
    model.fit(X, labels)

    scam_count = labels.count(1)
    legitimate_count = labels.count(0)

    model_data = {
        "model_type": "Logistic Regression",
        "algorithm": "TF-IDF + Class-Weighted Logistic Regression",

        "classes": {
            "0": "legitimate",
            "1": "scam"
        },

        "class_weight": "balanced",

        "vocabulary": vectorizer.vocabulary,
        "idf": vectorizer.idf,

        "weights": model.weights.tolist(),
        "bias": float(model.bias),

        "training_samples": len(texts),
        "scam_samples": scam_count,
        "legitimate_samples": legitimate_count,

        "feature_count": len(vectorizer.vocabulary),
        "epochs": model.epochs,

        "evaluation": {
            "method": "Stratified 80/20 train-test split",
            "random_seed": RANDOM_SEED,
            "test_size": TEST_SIZE,
            "metrics": evaluation_metrics
        }
    }

    with MODEL_PATH.open("w", encoding="utf-8") as file:
        json.dump(model_data, file, indent=4)

    return model_data


def train():
    """Evaluate the model and train the final deployment model."""

    texts, labels = load_dataset()

    scam_count = labels.count(1)
    legitimate_count = labels.count(0)

    print("=" * 55)
    print("             LINKSHIELD ML TRAINING")
    print("=" * 55)

    print("\nDATASET INFORMATION")
    print("-" * 55)

    print("Total samples:", len(texts))
    print("Scam samples:", scam_count)
    print("Legitimate samples:", legitimate_count)

    print(
        "Scam percentage:",
        round(scam_count / len(texts) * 100, 2), "%"
    )

    print(
        "Legitimate percentage:",
        round(legitimate_count / len(texts) * 100, 2), "%"
    )

    # STEP 1: CREATE STRATIFIED TRAIN/TEST SPLIT

    X_train, X_test, y_train, y_test = stratified_split(
        texts,
        labels
    )

    print("\nTRAIN / TEST SPLIT")
    print("-" * 55)

    print("Training samples:", len(X_train))
    print("Testing samples:", len(X_test))

    print(
        "Training scam samples:", y_train.count(1)
    )

    print(
        "Training legitimate samples:", y_train.count(0)
    )

    print(
        "Testing scam samples:", y_test.count(1)
    )

    print(
        "Testing legitimate samples:", y_test.count(0)
    )

    # STEP 2: EVALUATE USING UNSEEN TEST DATA

    print("\nMODEL EVALUATION")
    print("-" * 55)

    evaluation_metrics = evaluate_model(
        X_train,
        X_test,
        y_train,
        y_test
    )

    print(
        "Accuracy:",
        evaluation_metrics["accuracy"] * 100, "%"
    )

    print(
        "Scam Precision:",
        evaluation_metrics["scam_precision"]
    )

    print(
        "Scam Recall:",
        evaluation_metrics["scam_recall"]
    )

    print(
        "Scam F1-Score:",
        evaluation_metrics["scam_f1_score"]
    )

    print(
        "Legitimate F1-Score:",
        evaluation_metrics["legitimate_f1_score"]
    )

    print(
        "Macro F1-Score:",
        evaluation_metrics["macro_f1_score"]
    )

    print("\nCONFUSION MATRIX")
    print("-" * 55)

    matrix = evaluation_metrics["confusion_matrix"]

    print("Actual Legitimate:")
    print(
        "  Predicted Legitimate:",
        matrix["actual_legitimate"]["predicted_legitimate"]
    )
    print(
        "  Predicted Scam:",
        matrix["actual_legitimate"]["predicted_scam"]
    )

    print("Actual Scam:")
    print(
        "  Predicted Legitimate:",
        matrix["actual_scam"]["predicted_legitimate"]
    )
    print(
        "  Predicted Scam:",
        matrix["actual_scam"]["predicted_scam"]
    )

    # STEP 3: TRAIN FINAL MODEL USING ALL DATA

    print("\nFINAL MODEL TRAINING")
    print("-" * 55)

    model_data = train_final_model(
        texts,
        labels,
        evaluation_metrics
    )

    print("Final training samples:", model_data["training_samples"])
    print("Features:", model_data["feature_count"])
    print("Class weighting:", model_data["class_weight"])
    print("Algorithm:", model_data["algorithm"])
    print("Model saved:", MODEL_PATH)

    print("\nTraining and evaluation completed successfully!")
    print("=" * 55)


if __name__ == "__main__":
    train()
