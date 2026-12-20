
import csv
import json
from pathlib import Path

import numpy as np

from ml.tfidf import TFIDFVectorizer
from ml.logistic_regression import LogisticRegression


# ==========================================================
# LINKSHIELD - IMPROVED MULTI-LABEL CATEGORY TRAINING
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent

DATASET_PATH = BASE_DIR / "category_training_dataset.csv"

# IMPORTANT: Save candidate separately.
MODEL_PATH = BASE_DIR / "category_model_candidate.json"
REPORT_PATH = BASE_DIR / "category_model_candidate_evaluation.json"

TEST_SIZE = 0.20
RANDOM_SEED = 42
THRESHOLD = 0.50
EPOCHS = 2000

EXPECTED_CATEGORIES = 27
EXPECTED_RECORDS = 360


# ==========================================================
# LOAD DATASET
# ==========================================================

def load_dataset():

    if not DATASET_PATH.exists():
        raise FileNotFoundError(DATASET_PATH)

    with DATASET_PATH.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        sample = file.read(4096)
        file.seek(0)

        first_line = sample.splitlines()[0]

        delimiter = (
            "\t"
            if first_line.count("\t") > first_line.count(",")
            else ","
        )

        reader = csv.DictReader(file, delimiter=delimiter)

        if not reader.fieldnames:
            raise ValueError("Dataset headers are missing.")

        columns = [
            name.strip()
            for name in reader.fieldnames
        ]

        required = {
            "dataset_row",
            "text",
            "category_labels"
        }

        if not required.issubset(columns):
            raise ValueError("Required dataset columns are missing.")

        categories = columns[3:]

        if len(categories) != EXPECTED_CATEGORIES:
            raise ValueError(
                f"Expected {EXPECTED_CATEGORIES} categories, "
                f"found {len(categories)}."
            )

        texts = []
        labels = []

        for row in reader:

            text = (row.get("text") or "").strip()

            if not text:
                raise ValueError("Empty message found.")

            category_values = []

            for category in categories:

                value = (row.get(category) or "").strip()

                if value not in {"0", "1"}:
                    raise ValueError(
                        f"Invalid value for {category}: {value}"
                    )

                category_values.append(int(value))

            if sum(category_values) == 0:
                raise ValueError(
                    f"No category assigned to: {text}"
                )

            texts.append(text)
            labels.append(category_values)

    X = np.asarray(texts, dtype=object)
    Y = np.asarray(labels, dtype=int)

    if len(X) != EXPECTED_RECORDS:
        raise ValueError(
            f"Expected {EXPECTED_RECORDS} records, found {len(X)}."
        )

    if len(set(categories)) != len(categories):
        raise ValueError("Duplicate category names found.")

    print("Dataset loaded successfully.")
    print("Messages:", len(X))
    print("Categories:", len(categories))

    return X, Y, categories


# ==========================================================
# BALANCED MULTI-LABEL TRAIN / TEST SPLIT
# ==========================================================

def create_train_test_split(X, Y):

    rng = np.random.default_rng(RANDOM_SEED)

    total_samples = len(Y)
    total_categories = Y.shape[1]

    test_count = round(total_samples * TEST_SIZE)

    category_support = Y.sum(axis=0)

    # Keep singleton category records in training.
    singleton_categories = np.where(
        category_support == 1
    )[0]

    protected_indices = set()

    for category_index in singleton_categories:

        samples = np.where(
            Y[:, category_index] == 1
        )[0]

        protected_indices.update(
            int(index) for index in samples
        )

    # Allocate test examples for categories with at least
    # two positive samples.
    target_test = np.array([
        min(
            support - 1,
            max(1, round(support * TEST_SIZE))
        )
        if support >= 2 else 0
        for support in category_support
    ])

    test_indices = []

    test_category_counts = np.zeros(
        total_categories,
        dtype=int
    )

    remaining = (
        set(range(total_samples)) - protected_indices
    )

    while len(test_indices) < test_count:

        remaining_indices = np.array(
            sorted(remaining),
            dtype=int
        )

        if len(remaining_indices) == 0:
            break

        remaining_counts = Y[remaining_indices].sum(axis=0)

        deficits = target_test - test_category_counts

        eligible = np.where(
            (deficits > 0) & (remaining_counts > 0)
        )[0]

        if len(eligible) == 0:
            break

        # Prioritize the rarest category still needing
        # test representation.
        rarest_count = min(
            remaining_counts[index]
            for index in eligible
        )

        rarest_categories = [
            index
            for index in eligible
            if remaining_counts[index] == rarest_count
        ]

        selected_category = int(
            rng.choice(rarest_categories)
        )

        candidates = remaining_indices[
            Y[remaining_indices, selected_category] == 1
        ]

        # Prefer records covering multiple categories
        # that still need test examples.
        weights = (
            np.maximum(deficits, 0)
            / np.maximum(target_test, 1)
        )

        scores = Y[candidates] @ weights

        best_score = np.max(scores)

        best_candidates = candidates[
            np.isclose(scores, best_score)
        ]

        selected_sample = int(
            rng.choice(best_candidates)
        )

        test_indices.append(selected_sample)

        remaining.remove(selected_sample)

        test_category_counts += Y[selected_sample]

    # Fill remaining test slots without using protected
    # singleton-category records.
    if len(test_indices) < test_count:

        remaining_indices = np.array(
            sorted(remaining),
            dtype=int
        )

        extra_count = test_count - len(test_indices)

        if extra_count > len(remaining_indices):
            raise ValueError(
                "Not enough records to complete test split."
            )

        extra_indices = rng.choice(
            remaining_indices,
            size=extra_count,
            replace=False
        )

        test_indices.extend(
            int(index) for index in extra_indices
        )

    test_indices = np.array(
        test_indices,
        dtype=int
    )

    train_indices = np.array(
        sorted(
            set(range(total_samples)) - set(test_indices)
        ),
        dtype=int
    )

    # Validate split sizes.
    if len(train_indices) != total_samples - test_count:
        raise ValueError("Incorrect training split size.")

    if len(test_indices) != test_count:
        raise ValueError("Incorrect testing split size.")

    Y_train = Y[train_indices]
    Y_test = Y[test_indices]

    # Every category must have a positive training example.
    if np.any(Y_train.sum(axis=0) == 0):
        raise ValueError(
            "At least one category has no training examples."
        )

    # Every category with multiple examples should have
    # at least one positive test example.
    for index, support in enumerate(category_support):

        if support >= 2 and Y_test[:, index].sum() == 0:
            raise ValueError(
                "Missing test coverage for category index "
                f"{index}."
            )

    # Singleton categories must remain in training.
    for index in singleton_categories:

        if Y_test[:, index].sum() != 0:
            raise ValueError(
                "A singleton category entered the test set."
            )

        if Y_train[:, index].sum() != 1:
            raise ValueError(
                "A singleton category is missing from training."
            )

    print("\nBalanced split validation passed.")

    return (
        X[train_indices],
        X[test_indices],
        Y_train,
        Y_test
    )


# ==========================================================
# TRAIN 27 INDEPENDENT BINARY CLASSIFIERS
# ==========================================================

def train_category_classifiers(X_vectors, Y, categories):

    classifiers = {}

    print("\nTRAINING CATEGORY CLASSIFIERS")
    print("-" * 65)

    for index, category in enumerate(categories):

        print(
            f"[{index + 1}/{len(categories)}] Training: {category}",
            flush=True
        )

        labels = Y[:, index]

        positive_count = int(np.sum(labels == 1))
        negative_count = int(np.sum(labels == 0))

        if positive_count == 0 or negative_count == 0:
            raise ValueError(
                f"Category {category} needs both positive "
                "and negative training examples."
            )

        classifier = LogisticRegression(
            learning_rate=0.1,
            epochs=EPOCHS,
            regularization=0.01,
            class_weight="balanced"
        )

        classifier.fit(X_vectors, labels)

        classifiers[category] = {
            "weights": classifier.weights.tolist(),
            "bias": float(classifier.bias),
            "positive_training_samples": positive_count,
            "negative_training_samples": negative_count
        }

    return classifiers


# ==========================================================
# PREDICT CATEGORY PROBABILITIES
# ==========================================================

def predict_probabilities(
    X_vectors,
    classifiers,
    categories
):

    probabilities = []

    for category in categories:

        saved = classifiers[category]

        classifier = LogisticRegression(
            class_weight=None
        )

        classifier.weights = np.asarray(
            saved["weights"],
            dtype=float
        )

        classifier.bias = float(saved["bias"])

        category_probabilities = (
            classifier.predict_proba(X_vectors)
        )

        probabilities.append(category_probabilities)

    return np.column_stack(probabilities)


# ==========================================================
# CALCULATE EVALUATION METRICS
# ==========================================================

def calculate_metrics(Y_true, probabilities, categories):

    predictions = (
        probabilities >= THRESHOLD
    ).astype(int)

    true_positive = int(
        np.sum((Y_true == 1) & (predictions == 1))
    )

    false_positive = int(
        np.sum((Y_true == 0) & (predictions == 1))
    )

    false_negative = int(
        np.sum((Y_true == 1) & (predictions == 0))
    )

    precision = (
        true_positive / (true_positive + false_positive)
        if true_positive + false_positive else 0.0
    )

    recall = (
        true_positive / (true_positive + false_negative)
        if true_positive + false_negative else 0.0
    )

    micro_f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    category_report = {}
    category_f1_scores = []

    for index, category in enumerate(categories):

        actual = Y_true[:, index]
        predicted = predictions[:, index]

        tp = int(np.sum((actual == 1) & (predicted == 1)))
        fp = int(np.sum((actual == 0) & (predicted == 1)))
        fn = int(np.sum((actual == 1) & (predicted == 0)))

        category_precision = (
            tp / (tp + fp)
            if tp + fp else 0.0
        )

        category_recall = (
            tp / (tp + fn)
            if tp + fn else 0.0
        )

        f1 = (
            2 * category_precision * category_recall /
            (category_precision + category_recall)
            if category_precision + category_recall else 0.0
        )

        support = int(np.sum(actual))

        category_report[category] = {
            "test_positive_samples": support,
            "predicted_positive_samples": int(
                np.sum(predicted)
            ),
            "true_positive": tp,
            "false_positive": fp,
            "false_negative": fn,
            "precision": round(category_precision, 4),
            "recall": round(category_recall, 4),
            "f1_score": round(f1, 4),
            "evaluation_note": (
                "No positive test examples; performance cannot "
                "be assessed."
                if support == 0
                else "Evaluated on held-out positive examples."
            )
        }

        if support > 0:
            category_f1_scores.append(f1)

    macro_f1 = (
        float(np.mean(category_f1_scores))
        if category_f1_scores else 0.0
    )

    subset_accuracy = float(
        np.mean(np.all(Y_true == predictions, axis=1))
    )

    metrics = {
        "subset_accuracy": round(subset_accuracy, 4),
        "micro_precision": round(precision, 4),
        "micro_recall": round(recall, 4),
        "micro_f1": round(micro_f1, 4),
        "macro_f1_evaluable_categories": round(macro_f1, 4),
        "categories_with_positive_test_support": len(
            category_f1_scores
        ),
        "threshold": THRESHOLD
    }

    return metrics, category_report


# ==========================================================
# SAVE CANDIDATE MODEL
# ==========================================================

def save_candidate_model(X, Y, categories):

    print("\nTRAINING CANDIDATE MODEL USING ALL RECORDS")
    print("-" * 65)

    vectorizer = TFIDFVectorizer(
        ngram_range=(1, 2)
    )

    X_vectors = vectorizer.fit_transform(
        X.tolist()
    )

    classifiers = train_category_classifiers(
        X_vectors,
        Y,
        categories
    )

    model_data = {
        "model_name": "LinkShield Improved Multi-Label Category Classifier",
        "algorithm": "TF-IDF + One-vs-Rest Logistic Regression",
        "training_samples": len(X),
        "category_count": len(categories),
        "threshold": THRESHOLD,
        "ngram_range": [1, 2],
        "vocabulary": vectorizer.vocabulary,
        "idf": vectorizer.idf,
        "classifiers": classifiers
    }

    # Save only to candidate path.
    with MODEL_PATH.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            model_data,
            file,
            indent=2
        )

    return model_data


# ==========================================================
# DISPLAY RESULTS
# ==========================================================

def display_results(
    X,
    X_train,
    X_test,
    Y_train,
    Y_test,
    categories,
    metrics,
    category_report
):

    print("\n" + "=" * 75)
    print("       LINKSHIELD IMPROVED CATEGORY MODEL REPORT")
    print("=" * 75)

    print("\nDATASET INFORMATION")
    print("-" * 75)

    print("Total messages:", len(X))
    print("Total categories:", len(categories))
    print("Training messages:", len(X_train))
    print("Testing messages:", len(X_test))

    print("\nCATEGORY DISTRIBUTION")
    print("-" * 75)

    for index, category in enumerate(categories):

        train_count = int(Y_train[:, index].sum())
        test_count = int(Y_test[:, index].sum())

        print(
            f"{category:<43} "
            f"Train: {train_count:<4} "
            f"Test: {test_count}"
        )

    print("\nMODEL EVALUATION")
    print("-" * 75)

    for name, value in metrics.items():
        print(f"{name}: {value}")

    print("\nCATEGORY-WISE EVALUATION")
    print("-" * 75)

    for category, result in category_report.items():

        print(
            f"{category:<43} "
            f"F1: {result['f1_score']:<7} "
            f"Test positives: {result['test_positive_samples']}"
        )

        if result["test_positive_samples"] == 0:
            print("  WARNING:", result["evaluation_note"])

    print("\nCANDIDATE MODEL FILES")
    print("-" * 75)

    print("Candidate model:", MODEL_PATH)
    print("Candidate evaluation:", REPORT_PATH)

    print("\nExisting category_model.json was not modified.")


# ==========================================================
# MAIN
# ==========================================================

def main():

    print("\nStarting LinkShield Improved Category Model Training...")

    X, Y, categories = load_dataset()

    (
        X_train,
        X_test,
        Y_train,
        Y_test
    ) = create_train_test_split(X, Y)

    # ------------------------------------------------------
    # EVALUATION TRAINING
    # ------------------------------------------------------

    print("\nTraining evaluation models...")

    evaluation_vectorizer = TFIDFVectorizer(
        ngram_range=(1, 2)
    )

    # Fit vectorizer only on training messages.
    X_train_vectors = evaluation_vectorizer.fit_transform(
        X_train.tolist()
    )

    evaluation_classifiers = train_category_classifiers(
        X_train_vectors,
        Y_train,
        categories
    )

    X_test_vectors = evaluation_vectorizer.transform(
        X_test.tolist()
    )

    probabilities = predict_probabilities(
        X_test_vectors,
        evaluation_classifiers,
        categories
    )

    metrics, category_report = calculate_metrics(
        Y_test,
        probabilities,
        categories
    )

    singleton_categories = [
        categories[index]
        for index in range(len(categories))
        if Y[:, index].sum() == 1
    ]

    evaluation_data = {
        "dataset_samples": len(X),
        "training_samples": len(X_train),
        "testing_samples": len(X_test),
        "random_seed": RANDOM_SEED,
        "split_method": "Greedy balanced multi-label split",
        "singleton_categories_kept_in_training": singleton_categories,
        "metrics": metrics,
        "category_report": category_report
    }

    with REPORT_PATH.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            evaluation_data,
            file,
            indent=4
        )

    display_results(
        X,
        X_train,
        X_test,
        Y_train,
        Y_test,
        categories,
        metrics,
        category_report
    )

    # ------------------------------------------------------
    # TRAIN CANDIDATE MODEL USING ALL 360 RECORDS
    # ------------------------------------------------------

    model_data = save_candidate_model(
        X,
        Y,
        categories
    )

    print("\nCANDIDATE MODEL TRAINING COMPLETED")
    print("-" * 65)

    print("Training samples:", model_data["training_samples"])
    print("Categories:", model_data["category_count"])
    print("Model saved:", MODEL_PATH)

    print("\nExisting production model remains untouched.")
    print("LinkShield candidate model created successfully!")


if __name__ == "__main__":
    main()
