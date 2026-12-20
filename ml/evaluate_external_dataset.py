
import json
from pathlib import Path

import numpy as np

from ml.tfidf import TFIDFVectorizer


BASE_DIR = Path(__file__).resolve().parent

DATASET_PATH = BASE_DIR / "external_data" / "SMSSpamCollection"

MODEL_PATH = BASE_DIR / "model_group_aware_candidate.json"

REPORT_PATH = BASE_DIR / "model_group_aware_external_evaluation.json"


def load_external_dataset():
    """Load the external SMS Spam Collection dataset."""

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"External dataset not found: {DATASET_PATH}"
        )

    messages = []
    labels = []

    invalid_rows = 0

    with DATASET_PATH.open(
        "r",
        encoding="utf-8",
        errors="replace"
    ) as file:

        for line in file:

            line = line.strip()

            if not line:
                continue

            parts = line.split("\t", 1)

            if len(parts) != 2:
                invalid_rows += 1
                continue

            label = parts[0].strip().lower()
            message = parts[1].strip()

            if label not in ("ham", "spam") or not message:
                invalid_rows += 1
                continue

            # ham = legitimate (0)
            # spam = scam (1)
            labels.append(1 if label == "spam" else 0)
            messages.append(message)

    if not messages:
        raise ValueError(
            "No valid messages were found in the external dataset."
        )

    return messages, np.asarray(labels, dtype=int), invalid_rows


def load_candidate_model():
    """Load the saved group-aware candidate without retraining."""

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Group-aware candidate model not found: "
            f"{MODEL_PATH}"
        )

    with MODEL_PATH.open("r", encoding="utf-8") as file:
        model_data = json.load(file)

    vectorizer = TFIDFVectorizer()

    vectorizer.vocabulary = {
        word: int(index)
        for word, index in model_data["vocabulary"].items()
    }

    vectorizer.idf = {
        word: float(value)
        for word, value in model_data["idf"].items()
    }

    weights = np.asarray(
        model_data["weights"],
        dtype=float
    )

    bias = float(model_data["bias"])

    if weights.ndim != 1:
        raise ValueError("Candidate model weights must be one-dimensional.")

    if weights.shape[0] != len(vectorizer.vocabulary):
        raise ValueError(
            "Candidate model weights and vocabulary do not match."
        )

    if len(vectorizer.idf) != len(vectorizer.vocabulary):
        raise ValueError(
            "Candidate model IDF values and vocabulary do not match."
        )

    return vectorizer, weights, bias


def calculate_metrics(actual, predicted):
    """Calculate binary classification metrics."""

    true_negative = int(
        np.sum((actual == 0) & (predicted == 0))
    )

    false_positive = int(
        np.sum((actual == 0) & (predicted == 1))
    )

    false_negative = int(
        np.sum((actual == 1) & (predicted == 0))
    )

    true_positive = int(
        np.sum((actual == 1) & (predicted == 1))
    )

    total = len(actual)

    accuracy = (
        (true_positive + true_negative) / total
        if total else 0
    )

    scam_precision = (
        true_positive / (true_positive + false_positive)
        if true_positive + false_positive else 0
    )

    scam_recall = (
        true_positive / (true_positive + false_negative)
        if true_positive + false_negative else 0
    )

    legitimate_precision = (
        true_negative / (true_negative + false_negative)
        if true_negative + false_negative else 0
    )

    legitimate_recall = (
        true_negative / (true_negative + false_positive)
        if true_negative + false_positive else 0
    )

    scam_f1 = (
        2 * scam_precision * scam_recall
        / (scam_precision + scam_recall)
        if scam_precision + scam_recall else 0
    )

    legitimate_f1 = (
        2 * legitimate_precision * legitimate_recall
        / (legitimate_precision + legitimate_recall)
        if legitimate_precision + legitimate_recall else 0
    )

    macro_f1 = (scam_f1 + legitimate_f1) / 2

    return {
        "accuracy": round(accuracy, 4),
        "scam_precision": round(scam_precision, 4),
        "scam_recall": round(scam_recall, 4),
        "scam_f1_score": round(scam_f1, 4),
        "legitimate_precision": round(legitimate_precision, 4),
        "legitimate_recall": round(legitimate_recall, 4),
        "legitimate_f1_score": round(legitimate_f1, 4),
        "macro_f1_score": round(macro_f1, 4),
        "confusion_matrix": {
            "labels": ["legitimate", "scam"],
            "actual_legitimate": {
                "predicted_legitimate": true_negative,
                "predicted_scam": false_positive
            },
            "actual_scam": {
                "predicted_legitimate": false_negative,
                "predicted_scam": true_positive
            }
        }
    }


def evaluate_external_dataset():
    """Evaluate the candidate model on unseen external messages."""

    print("=" * 75)
    print("LINKSHIELD INDEPENDENT EXTERNAL DATASET EVALUATION")
    print("=" * 75)

    if REPORT_PATH.exists():
        raise FileExistsError(
            "An external evaluation report already exists:\n"
            f"{REPORT_PATH}\n"
            "The existing report will not be overwritten."
        )

    print("\nLoading external SMS dataset...")

    messages, actual_labels, invalid_rows = load_external_dataset()

    legitimate_count = int(np.sum(actual_labels == 0))
    scam_count = int(np.sum(actual_labels == 1))

    print("\nEXTERNAL DATASET")
    print("-" * 75)
    print("Total valid messages:", len(messages))
    print("Legitimate messages:", legitimate_count)
    print("Spam messages:", scam_count)
    print("Invalid rows skipped:", invalid_rows)

    print("\nLoading group-aware candidate model...")

    vectorizer, weights, bias = load_candidate_model()

    print("Model: TF-IDF + Class-Weighted Logistic Regression")
    print("Model features:", len(vectorizer.vocabulary))
    print("Model bias:", round(bias, 6))

    print("\nTransforming external messages...")

    features = vectorizer.transform(messages)

    if features.shape[1] != len(weights):
        raise ValueError(
            "External feature matrix does not match model weights."
        )

    print("External samples:", features.shape[0])
    print("Feature count:", features.shape[1])

    print("\nGenerating predictions...")

    logits = np.asarray(
        features @ weights
    ).reshape(-1) + bias

    logits = np.clip(logits, -500, 500)

    scam_probabilities = 1 / (1 + np.exp(-logits))

    predicted_labels = (
        scam_probabilities >= 0.5
    ).astype(int)

    confidence = np.maximum(
        scam_probabilities,
        1 - scam_probabilities
    )

    print("\nEXTERNAL EVALUATION RESULTS")
    print("-" * 75)

    metrics = calculate_metrics(
        actual_labels,
        predicted_labels
    )

    for metric, value in metrics.items():
        if metric != "confusion_matrix":
            print(f"{metric}: {value}")

    print("\nCONFUSION MATRIX")
    print("-" * 75)

    matrix = metrics["confusion_matrix"]

    print(
        "True Negatives:",
        matrix["actual_legitimate"]["predicted_legitimate"]
    )

    print(
        "False Positives:",
        matrix["actual_legitimate"]["predicted_scam"]
    )

    print(
        "False Negatives:",
        matrix["actual_scam"]["predicted_legitimate"]
    )

    print(
        "True Positives:",
        matrix["actual_scam"]["predicted_scam"]
    )

    print("\nCONFIDENCE ANALYSIS")
    print("-" * 75)

    mean_confidence = float(np.mean(confidence))
    minimum_confidence = float(np.min(confidence))

    below_60 = int(np.sum(confidence < 0.60))
    below_70 = int(np.sum(confidence < 0.70))

    print("Mean confidence:", round(mean_confidence * 100, 2), "%")
    print("Minimum confidence:", round(minimum_confidence * 100, 2), "%")
    print("Predictions below 60%:", below_60)
    print("Predictions below 70%:", below_70)

    report = {
        "evaluation_type": "Independent external dataset evaluation",
        "dataset": "SMS Spam Collection",
        "total_messages": len(messages),
        "legitimate_messages": legitimate_count,
        "spam_messages": scam_count,
        "invalid_rows_skipped": invalid_rows,
        "model_file": MODEL_PATH.name,
        "algorithm": "TF-IDF + Class-Weighted Logistic Regression",
        "model_feature_count": len(vectorizer.vocabulary),
        "decision_threshold": 0.5,
        "metrics": metrics,
        "confidence": {
            "mean": round(mean_confidence, 4),
            "minimum": round(minimum_confidence, 4),
            "below_60_percent": below_60,
            "below_70_percent": below_70
        },
        "training_performed": False,
        "model_modified": False,
        "original_model_modified": False,
        "original_dataset_modified": False,
        "sqlite_database_modified": False
    }

    with REPORT_PATH.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\n" + "=" * 75)
    print("EXTERNAL EVALUATION COMPLETED")
    print("=" * 75)

    print("Training performed: NO")
    print("Candidate model modified: NO")
    print("Original model modified: NO")
    print("Original dataset modified: NO")
    print("SQLite database modified: NO")

    print("\nEvaluation report saved:")
    print(REPORT_PATH)

    print("=" * 75)


if __name__ == "__main__":
    evaluate_external_dataset()
