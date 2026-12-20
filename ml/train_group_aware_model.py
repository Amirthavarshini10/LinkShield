
import json
import random
from pathlib import Path

from ml.train_model import load_dataset, calculate_metrics
from ml.tfidf import TFIDFVectorizer
from ml.logistic_regression import LogisticRegression

from ml.audit_group_split_feasibility import build_strict_groups
from ml.audit_group_aware_allocation import allocate_class_groups


BASE_DIR = Path(__file__).resolve().parent

CANDIDATE_MODEL_PATH = (
    BASE_DIR / "model_group_aware_candidate.json"
)

EVALUATION_PATH = (
    BASE_DIR / "model_group_aware_candidate_evaluation.json"
)

RANDOM_SEED = 42

SPLITS = ["TRAIN", "VALIDATION", "TEST"]


def create_group_aware_split(texts, labels):
    """
    Recreate the audited group-aware allocation.

    Every strict similarity group must belong to exactly one split.
    """

    print("\nBuilding strict similarity groups...")

    groups, comparisons, similarity_links = (
        build_strict_groups(texts)
    )

    rng = random.Random(RANDOM_SEED)

    scam_assignments, _, _ = allocate_class_groups(
        groups,
        labels,
        1,
        rng
    )

    legitimate_assignments, _, _ = allocate_class_groups(
        groups,
        labels,
        0,
        rng
    )

    assignments = {
        split: (
            scam_assignments[split]
            + legitimate_assignments[split]
        )
        for split in SPLITS
    }

    split_indices = {}

    for split in SPLITS:

        split_indices[split] = [
            index
            for group in assignments[split]
            for index in group
        ]

    # Validate that every record appears exactly once.
    all_indices = [
        index
        for split in SPLITS
        for index in split_indices[split]
    ]

    if len(all_indices) != len(texts):
        raise ValueError(
            "Split integrity failed: record count mismatch."
        )

    if len(set(all_indices)) != len(texts):
        raise ValueError(
            "Split integrity failed: duplicate or missing records."
        )

    # Validate that every original group belongs to one split.
    group_owner = {}

    for split in SPLITS:

        for group in assignments[split]:

            for index in group:

                if index in group_owner:
                    raise ValueError(
                        f"Record {index} assigned more than once."
                    )

                group_owner[index] = split

    for group in groups:

        owners = {
            group_owner[index]
            for index in group
        }

        if len(owners) != 1:
            raise ValueError(
                "Group leakage detected across splits."
            )

    # Validate that all groups have consistent labels.
    for group in groups:

        group_labels = {
            int(labels[index])
            for index in group
        }

        if len(group_labels) != 1:
            raise ValueError(
                "Mixed-label similarity group detected."
            )

    return split_indices, len(groups), comparisons, similarity_links


def extract_split_data(texts, labels, indices):

    return (
        [texts[index] for index in indices],
        [int(labels[index]) for index in indices]
    )


def create_model():

    return LogisticRegression(
        learning_rate=0.1,
        epochs=2000,
        regularization=0.01,
        class_weight="balanced"
    )


def save_candidate_model(
    vectorizer,
    model,
    training_labels,
    validation_metrics,
    split_information
):
    """Save a separate candidate model in the existing JSON format."""

    scam_count = training_labels.count(1)
    legitimate_count = training_labels.count(0)

    model_data = {
        "model_type": "Logistic Regression",
        "algorithm": "TF-IDF + Class-Weighted Logistic Regression",

        "classes": {
            "0": "legitimate",
            "1": "scam"
        },

        "class_weight": "balanced",

        "vocabulary": {
            str(word): int(index)
            for word, index in vectorizer.vocabulary.items()
        },

        "idf": {
            str(word): float(value)
            for word, value in vectorizer.idf.items()
        },

        "weights": model.weights.tolist(),
        "bias": float(model.bias),

        "training_samples": len(training_labels),
        "scam_samples": scam_count,
        "legitimate_samples": legitimate_count,

        "feature_count": len(vectorizer.vocabulary),
        "epochs": model.epochs,

        "evaluation": {
            "method": (
                "Group-aware 70/15/15 split; "
                "training-only fitting and validation evaluation"
            ),
            "random_seed": RANDOM_SEED,
            "split_information": split_information,
            "validation_metrics": validation_metrics
        }
    }

    with CANDIDATE_MODEL_PATH.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(model_data, file, indent=4)

    return model_data


def save_evaluation_report(
    metrics,
    split_information,
    group_information,
    model_information
):

    report = {
        "project": "LinkShield",
        "experiment": "Group-aware binary classification",

        "split_information": split_information,

        "group_information": group_information,

        "model_information": model_information,

        "validation_metrics": metrics,

        "test_evaluation": {
            "performed": False,
            "reason": (
                "Test data is reserved for final evaluation "
                "after model selection."
            )
        }
    }

    with EVALUATION_PATH.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(report, file, indent=4)


def main():

    print("=" * 75)
    print("LINKSHIELD GROUP-AWARE MODEL TRAINING")
    print("=" * 75)

    # STEP 1: LOAD DATASET

    texts, labels = load_dataset()

    print("\nDATASET INFORMATION")
    print("-" * 75)

    print("Total messages:", len(texts))
    print("Scam messages:", labels.count(1))
    print("Legitimate messages:", labels.count(0))

    # STEP 2: CREATE GROUP-AWARE SPLIT

    split_indices, total_groups, comparisons, similarity_links = (
        create_group_aware_split(texts, labels)
    )

    X_train, y_train = extract_split_data(
        texts, labels, split_indices["TRAIN"]
    )

    X_validation, y_validation = extract_split_data(
        texts, labels, split_indices["VALIDATION"]
    )

    # Test records are deliberately not extracted or evaluated.

    print("\nGROUP-AWARE DATA SPLIT")
    print("-" * 75)

    for split in SPLITS:

        indices = split_indices[split]

        scam = sum(
            int(labels[index]) == 1
            for index in indices
        )

        legitimate = len(indices) - scam

        print(f"\n{split}")
        print("Total:", len(indices))
        print("Scam:", scam)
        print("Legitimate:", legitimate)

    print("\nGROUP INFORMATION")
    print("-" * 75)

    print("Total groups:", total_groups)
    print("Similarity comparisons:", comparisons)
    print("Similarity links:", similarity_links)
    print("Cross-split groups: 0")
    print("Group integrity: PASSED")

    # STEP 3: BUILD TF-IDF FEATURES USING TRAINING DATA ONLY

    print("\nBUILDING TF-IDF FEATURES")
    print("-" * 75)

    vectorizer = TFIDFVectorizer()

    X_train_vectors = vectorizer.fit_transform(X_train)

    X_validation_vectors = vectorizer.transform(
        X_validation
    )

    print("Training samples:", X_train_vectors.shape[0])
    print("Validation samples:", X_validation_vectors.shape[0])
    print("Feature count:", X_train_vectors.shape[1])
    print("Matrix type:", type(X_train_vectors).__name__)

    # STEP 4: TRAIN MODEL

    print("\nTRAINING CANDIDATE MODEL")
    print("-" * 75)

    model = create_model()

    model.fit(
        X_train_vectors,
        y_train
    )

    print("Algorithm: Logistic Regression")
    print("Learning rate:", model.learning_rate)
    print("Epochs:", model.epochs)
    print("Regularization:", model.regularization)
    print("Class weighting: balanced")

    # STEP 5: VALIDATION EVALUATION

    print("\nVALIDATION EVALUATION")
    print("-" * 75)

    predictions = model.predict(
        X_validation_vectors
    )

    metrics = calculate_metrics(
        y_validation,
        predictions
    )

    for key, value in metrics.items():
        print(f"{key}: {value}")

    matrix = metrics["confusion_matrix"]

    print("\nCONFUSION MATRIX")
    print("-" * 75)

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

    # STEP 6: SAVE CANDIDATE SEPARATELY

    split_information = {
        split: {
            "total": len(split_indices[split]),
            "scam": sum(
                int(labels[index]) == 1
                for index in split_indices[split]
            ),
            "legitimate": sum(
                int(labels[index]) == 0
                for index in split_indices[split]
            )
        }
        for split in SPLITS
    }

    group_information = {
        "total_groups": total_groups,
        "similarity_comparisons": comparisons,
        "similarity_links": similarity_links,
        "cross_split_groups": 0,
        "group_integrity": "passed"
    }

    model_information = {
        "algorithm": "TF-IDF + Logistic Regression",
        "learning_rate": model.learning_rate,
        "epochs": model.epochs,
        "regularization": model.regularization,
        "class_weight": "balanced",
        "decision_threshold": 0.5
    }

    model_data = save_candidate_model(
        vectorizer,
        model,
        y_train,
        metrics,
        split_information
    )

    save_evaluation_report(
        metrics,
        split_information,
        group_information,
        model_information
    )

    # STEP 7: FINAL STATUS

    print("\n" + "=" * 75)
    print("GROUP-AWARE TRAINING COMPLETED")
    print("=" * 75)

    print("Training samples:", model_data["training_samples"])
    print("Feature count:", model_data["feature_count"])

    print("\nCANDIDATE FILES")
    print("-" * 75)

    print("Model:", CANDIDATE_MODEL_PATH)
    print("Evaluation report:", EVALUATION_PATH)

    print("\nTEST SET STATUS")
    print("-" * 75)
    print("Test records used for training: NO")
    print("Test records used for validation: NO")
    print("Test metrics calculated: NO")
    print("Test data reserved for final evaluation: YES")

    print("\nDATA SAFETY")
    print("-" * 75)
    print("Original dataset modified: NO")
    print("Original model.json modified: NO")
    print("Original category model modified: NO")
    print("SQLite database modified: NO")

    print("\nTraining experiment completed successfully!")
    print("=" * 75)


if __name__ == "__main__":
    main()
