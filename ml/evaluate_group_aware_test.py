
import json
import random
from pathlib import Path

import numpy as np

from ml.train_model import load_dataset, calculate_metrics
from ml.tfidf import TFIDFVectorizer
from ml.logistic_regression import LogisticRegression

from ml.audit_group_split_feasibility import build_strict_groups
from ml.audit_group_aware_allocation import allocate_class_groups


BASE_DIR = Path(__file__).resolve().parent

CANDIDATE_MODEL_PATH = (
    BASE_DIR / "model_group_aware_candidate.json"
)

REPORT_PATH = (
    BASE_DIR / "model_group_aware_test_evaluation.json"
)

RANDOM_SEED = 42

SPLITS = ["TRAIN", "VALIDATION", "TEST"]


def recreate_group_aware_split(texts, labels):

    print("\nRebuilding the audited group-aware split...")

    groups, comparisons, similarity_links = (
        build_strict_groups(texts)
    )

    rng = random.Random(RANDOM_SEED)

    scam_assignments, _, _ = allocate_class_groups(
        groups, labels, 1, rng
    )

    legitimate_assignments, _, _ = allocate_class_groups(
        groups, labels, 0, rng
    )

    assignments = {
        split: (
            scam_assignments[split]
            + legitimate_assignments[split]
        )
        for split in SPLITS
    }

    split_indices = {
        split: [
            index
            for group in assignments[split]
            for index in group
        ]
        for split in SPLITS
    }

    all_indices = [
        index
        for split in SPLITS
        for index in split_indices[split]
    ]

    if len(all_indices) != len(texts):
        raise ValueError("Split record count mismatch.")

    if len(set(all_indices)) != len(texts):
        raise ValueError("Duplicate or missing split indices.")

    owner = {}

    for split in SPLITS:
        for group in assignments[split]:
            for index in group:
                if index in owner:
                    raise ValueError("Record assigned more than once.")
                owner[index] = split

    for group in groups:
        if len({owner[index] for index in group}) != 1:
            raise ValueError("Cross-split group leakage detected.")

    for group in groups:
        if len({int(labels[index]) for index in group}) != 1:
            raise ValueError("Mixed-label group detected.")

    return split_indices, len(groups), comparisons, similarity_links


def restore_candidate_vectorizer(model_data):

    vectorizer = TFIDFVectorizer()

    vectorizer.vocabulary = {
        str(word): int(index)
        for word, index in model_data["vocabulary"].items()
    }

    vectorizer.idf = {
        str(word): float(value)
        for word, value in model_data["idf"].items()
    }

    return vectorizer


def restore_candidate_model(model_data):

    model = LogisticRegression(
        learning_rate=float(
            model_data.get("learning_rate", 0.1)
        ),
        epochs=int(model_data["epochs"]),
        regularization=0.01,
        class_weight="balanced"
    )

    model.weights = np.asarray(
        model_data["weights"],
        dtype=float
    )

    model.bias = float(model_data["bias"])

    if len(model.weights) != model_data["feature_count"]:
        raise ValueError("Candidate model feature count mismatch.")

    return model


def main():

    print("=" * 75)
    print("LINKSHIELD FINAL GROUP-AWARE TEST EVALUATION")
    print("=" * 75)

    if not CANDIDATE_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Candidate model not found: {CANDIDATE_MODEL_PATH}"
        )

    if REPORT_PATH.exists():
        raise FileExistsError(
            "Test evaluation report already exists. "
            "Refusing to overwrite a previous test evaluation."
        )

    with CANDIDATE_MODEL_PATH.open(
        "r",
        encoding="utf-8"
    ) as file:
        model_data = json.load(file)

    # STEP 1: LOAD DATA AND RECREATE EXACT SPLIT

    texts, labels = load_dataset()

    split_indices, total_groups, comparisons, similarity_links = (
        recreate_group_aware_split(texts, labels)
    )

    train_indices = split_indices["TRAIN"]
    validation_indices = split_indices["VALIDATION"]
    test_indices = split_indices["TEST"]

    print("\nDATA SPLIT")
    print("-" * 75)

    for name, indices in [
        ("TRAIN", train_indices),
        ("VALIDATION", validation_indices),
        ("TEST", test_indices)
    ]:

        scam = sum(int(labels[i]) == 1 for i in indices)
        legitimate = len(indices) - scam

        print(f"\n{name}")
        print("Total:", len(indices))
        print("Scam:", scam)
        print("Legitimate:", legitimate)

    # STEP 2: VERIFY CANDIDATE TRAINING INFORMATION

    print("\nCANDIDATE MODEL VERIFICATION")
    print("-" * 75)

    print("Candidate training samples:",
          model_data["training_samples"])

    print("Candidate feature count:",
          model_data["feature_count"])

    print("Candidate algorithm:",
          model_data["algorithm"])

    print("Group count:", total_groups)
    print("Cross-split groups: 0")

    if model_data["training_samples"] != len(train_indices):
        raise ValueError("Candidate training sample count mismatch.")

    # STEP 3: RESTORE THE ALREADY-TRAINED CANDIDATE

    vectorizer = restore_candidate_vectorizer(model_data)
    model = restore_candidate_model(model_data)

    if len(vectorizer.vocabulary) != model_data["feature_count"]:
        raise ValueError("Vectorizer vocabulary size mismatch.")

    # Only transform test data.
    # Do not fit or retrain on test data.

    X_test = [texts[index] for index in test_indices]
    y_test = [int(labels[index]) for index in test_indices]

    print("\nTEST TRANSFORMATION")
    print("-" * 75)

    X_test_vectors = vectorizer.transform(X_test)

    print("Test samples:", len(X_test))
    print("Feature count:", X_test_vectors.shape[1])

    # STEP 4: ONE-TIME FINAL TEST EVALUATION

    print("\nFINAL TEST RESULTS")
    print("-" * 75)

    probabilities = model.predict_proba(X_test_vectors)

    predictions = (probabilities >= 0.5).astype(int)

    metrics = calculate_metrics(
        y_test,
        predictions
    )

    for key, value in metrics.items():
        print(f"{key}: {value}")

    matrix = metrics["confusion_matrix"]

    print("\nCONFUSION MATRIX")
    print("-" * 75)

    print("True Negatives:",
          matrix["actual_legitimate"]["predicted_legitimate"])

    print("False Positives:",
          matrix["actual_legitimate"]["predicted_scam"])

    print("False Negatives:",
          matrix["actual_scam"]["predicted_legitimate"])

    print("True Positives:",
          matrix["actual_scam"]["predicted_scam"])

    # Additional confidence information.
    confidence = np.where(
        np.asarray(y_test) == 1,
        probabilities,
        1 - probabilities
    )

    print("\nTEST CONFIDENCE")
    print("-" * 75)

    print("Mean confidence:",
          round(float(np.mean(confidence)), 4))

    print("Minimum confidence:",
          round(float(np.min(confidence)), 4))

    print("Predictions below 60% confidence:",
          int(np.sum(confidence < 0.60)))

    # STEP 5: SAVE THE FINAL TEST REPORT

    report = {
        "project": "LinkShield",
        "experiment": "Group-aware binary classification",

        "candidate_model": CANDIDATE_MODEL_PATH.name,

        "test_split": {
            "samples": len(test_indices),
            "scam": y_test.count(1),
            "legitimate": y_test.count(0)
        },

        "group_integrity": {
            "total_groups": total_groups,
            "cross_split_groups": 0,
            "similarity_comparisons": comparisons,
            "similarity_links": similarity_links
        },

        "decision_threshold": 0.5,

        "metrics": metrics,

        "confidence": {
            "mean": float(np.mean(confidence)),
            "minimum": float(np.min(confidence)),
            "maximum": float(np.max(confidence)),
            "below_60_percent": int(
                np.sum(confidence < 0.60)
            )
        },

        "test_used_for_training": False,
        "test_used_for_model_selection": False
    }

    with REPORT_PATH.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(report, file, indent=4)

    print("\n" + "=" * 75)
    print("FINAL EVALUATION COMPLETED")
    print("=" * 75)

    print("Test samples:", len(test_indices))
    print("Test used for training: NO")
    print("Test used for model selection: NO")
    print("Candidate model modified: NO")
    print("Original model modified: NO")
    print("Dataset modified: NO")
    print("SQLite database modified: NO")

    print("\nEvaluation report saved:")
    print(REPORT_PATH)

    print("=" * 75)


if __name__ == "__main__":
    main()
