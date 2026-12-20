
import numpy as np

from ml.train_model import load_dataset
from ml.logistic_regression import LogisticRegression

from ml.analyze_counterexample_prediction_changes import (
    ExperimentVectorizer,
    LEGITIMATE_COUNTEREXAMPLES,
    SCAM_COUNTEREXAMPLES,
    load_external_dataset
)


RANDOM_SEED = 42
THRESHOLD = 0.50

THRESHOLDS = [
    0.40, 0.45, 0.48, 0.50, 0.52, 0.55, 0.60
]


def load_internal_dataset():

    texts, raw_labels = load_dataset()

    labels = np.asarray([
        1 if str(label).strip().lower()
        in {"1", "scam", "spam", "fraud"}
        else 0
        for label in raw_labels
    ], dtype=int)

    return texts, labels


def stratified_split(labels):

    rng = np.random.default_rng(RANDOM_SEED)

    train_indices = []
    validation_indices = []
    test_indices = []

    for class_label in np.unique(labels):

        indices = np.where(labels == class_label)[0].copy()

        rng.shuffle(indices)

        total = len(indices)

        train_end = int(total * 0.70)
        validation_end = int(total * 0.85)

        train_indices.extend(indices[:train_end])

        validation_indices.extend(
            indices[train_end:validation_end]
        )

        test_indices.extend(
            indices[validation_end:]
        )

    return (
        np.asarray(train_indices, dtype=int),
        np.asarray(validation_indices, dtype=int),
        np.asarray(test_indices, dtype=int)
    )


def train_model(texts, labels, name):

    print("\nTraining:", name)

    vectorizer = ExperimentVectorizer()

    X = vectorizer.fit_transform(texts)

    model = LogisticRegression(
        learning_rate=0.1,
        epochs=2000,
        regularization=0.01,
        class_weight="balanced"
    )

    model.fit(X, labels)

    print("Training messages:", len(texts))
    print("Vocabulary size:", len(vectorizer.vocabulary))

    return vectorizer, model


def get_probabilities(vectorizer, model, texts):

    X = vectorizer.transform(texts)

    probabilities = np.asarray(
        model.predict_proba(X)
    ).reshape(-1)

    return probabilities


def calculate_logits(probabilities):

    # Convert probabilities back to log-odds.
    # Clip values to avoid logarithm of zero.

    probabilities = np.clip(
        probabilities,
        1e-12,
        1 - 1e-12
    )

    return np.log(
        probabilities / (1 - probabilities)
    )


def calculate_auc(actual, scores):

    actual = np.asarray(actual, dtype=int)
    scores = np.asarray(scores, dtype=float)

    positives = np.sum(actual == 1)
    negatives = np.sum(actual == 0)

    if positives == 0 or negatives == 0:
        return float("nan")

    order = np.argsort(scores, kind="mergesort")

    sorted_scores = scores[order]

    ranks = np.empty(len(scores), dtype=float)

    start = 0

    while start < len(scores):

        end = start + 1

        while (
            end < len(scores)
            and sorted_scores[end] == sorted_scores[start]
        ):
            end += 1

        average_rank = (start + 1 + end) / 2

        ranks[order[start:end]] = average_rank

        start = end

    positive_rank_sum = np.sum(
        ranks[actual == 1]
    )

    auc = (
        positive_rank_sum
        - positives * (positives + 1) / 2
    ) / (positives * negatives)

    return float(auc)


def calculate_average_precision(actual, scores):

    actual = np.asarray(actual, dtype=int)
    scores = np.asarray(scores, dtype=float)

    positives = np.sum(actual == 1)

    if positives == 0:
        return float("nan")

    order = np.argsort(-scores, kind="mergesort")

    sorted_actual = actual[order]

    cumulative_tp = np.cumsum(sorted_actual)

    precision_at_rank = (
        cumulative_tp
        / np.arange(1, len(actual) + 1)
    )

    average_precision = np.sum(
        precision_at_rank * sorted_actual
    ) / positives

    return float(average_precision)


def calculate_metrics(actual, probabilities, threshold=0.50):

    actual = np.asarray(actual, dtype=int)

    predicted = (
        probabilities >= threshold
    ).astype(int)

    tp = int(np.sum((actual == 1) & (predicted == 1)))
    tn = int(np.sum((actual == 0) & (predicted == 0)))
    fp = int(np.sum((actual == 0) & (predicted == 1)))
    fn = int(np.sum((actual == 1) & (predicted == 0)))

    accuracy = (tp + tn) / max(len(actual), 1)

    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)

    scam_f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    legitimate_precision = tn / max(tn + fn, 1)
    legitimate_recall = tn / max(tn + fp, 1)

    legitimate_f1 = (
        2 * legitimate_precision * legitimate_recall
        / (legitimate_precision + legitimate_recall)
        if legitimate_precision + legitimate_recall else 0
    )

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "scam_f1": scam_f1,
        "legitimate_f1": legitimate_f1,
        "macro_f1": (scam_f1 + legitimate_f1) / 2,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp
    }


def print_probability_distribution(actual, probabilities, name):

    print("\n" + "=" * 95)
    print(name, "- PROBABILITY DISTRIBUTION")
    print("=" * 95)

    for class_label, class_name in [
        (0, "LEGITIMATE"),
        (1, "SCAM")
    ]:

        values = probabilities[actual == class_label]

        if len(values) == 0:
            continue

        print("\n", class_name)
        print("-" * 60)

        print("Count:", len(values))
        print(f"Minimum: {values.min() * 100:.2f}%")
        print(f"Maximum: {values.max() * 100:.2f}%")
        print(f"Mean: {values.mean() * 100:.2f}%")
        print(f"Median: {np.median(values) * 100:.2f}%")
        print(f"Standard deviation: {values.std() * 100:.2f}%")

        bins = [
            (0.00, 0.40),
            (0.40, 0.45),
            (0.45, 0.48),
            (0.48, 0.50),
            (0.50, 0.52),
            (0.52, 0.55),
            (0.55, 0.60),
            (0.60, 1.01)
        ]

        print("\nProbability ranges:")

        for lower, upper in bins:

            count = np.sum(
                (values >= lower)
                & (values < upper)
            )

            percentage = count / len(values) * 100

            print(
                f"{lower * 100:5.1f}% - {upper * 100:5.1f}%:"
                f" {count:5} ({percentage:6.2f}%)"
            )


def print_separation_metrics(actual, probabilities, name):

    logits = calculate_logits(probabilities)

    roc_auc = calculate_auc(actual, probabilities)

    pr_auc = calculate_average_precision(
        actual,
        probabilities
    )

    metrics = calculate_metrics(
        actual,
        probabilities,
        THRESHOLD
    )

    print("\n" + "=" * 95)
    print(name, "- MODEL SEPARATION")
    print("=" * 95)

    print(f"ROC-AUC: {roc_auc:.6f}")
    print(f"PR-AUC (Average Precision): {pr_auc:.6f}")

    print(f"Mean logit: {logits.mean():.6f}")
    print(f"Median logit: {np.median(logits):.6f}")
    print(f"Logit standard deviation: {logits.std():.6f}")

    print("\nClassification at 50% threshold")

    print(f"Accuracy: {metrics['accuracy'] * 100:.2f}%")
    print(f"Scam precision: {metrics['precision'] * 100:.2f}%")
    print(f"Scam recall: {metrics['recall'] * 100:.2f}%")
    print(f"Scam F1: {metrics['scam_f1'] * 100:.2f}%")
    print(f"Legitimate F1: {metrics['legitimate_f1'] * 100:.2f}%")
    print(f"Macro F1: {metrics['macro_f1'] * 100:.2f}%")

    print("\nConfusion Matrix")
    print("TN:", metrics["tn"])
    print("FP:", metrics["fp"])
    print("FN:", metrics["fn"])
    print("TP:", metrics["tp"])

    return {
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        **metrics
    }


def print_threshold_analysis(actual, probabilities, name):

    print("\n" + "=" * 95)
    print(name, "- THRESHOLD ANALYSIS")
    print("=" * 95)

    print(
        f"{'Threshold':12}"
        f"{'Accuracy':12}"
        f"{'Precision':12}"
        f"{'Recall':12}"
        f"{'Macro F1':12}"
        f"{'FP':10}"
        f"{'FN':10}"
    )

    for threshold in THRESHOLDS:

        metrics = calculate_metrics(
            actual,
            probabilities,
            threshold
        )

        print(
            f"{threshold * 100:9.0f}%   "
            f"{metrics['accuracy'] * 100:8.2f}%   "
            f"{metrics['precision'] * 100:8.2f}%   "
            f"{metrics['recall'] * 100:8.2f}%   "
            f"{metrics['macro_f1'] * 100:8.2f}%   "
            f"{metrics['fp']:6}   "
            f"{metrics['fn']:6}"
        )


def print_model_comparison(results):

    print("\n" + "=" * 105)
    print("BASELINE VS COUNTEREXAMPLE MODEL COMPARISON")
    print("=" * 105)

    for dataset_name, models in results.items():

        print("\nDATASET:", dataset_name)

        print(
            f"{'Metric':25}"
            f"{'Baseline':18}"
            f"{'Counterexample':20}"
        )

        print("-" * 70)

        for metric in [
            "roc_auc",
            "pr_auc",
            "accuracy",
            "precision",
            "recall",
            "scam_f1",
            "legitimate_f1",
            "macro_f1"
        ]:

            old = models["baseline"][metric]
            new = models["counterexample"][metric]

            print(
                f"{metric:25}"
                f"{old:16.4f}"
                f"{new:18.4f}"
            )


def main():

    print("=" * 100)
    print("LINKSHIELD - MODEL SEPARATION AND CALIBRATION ANALYSIS")
    print("=" * 100)

    texts, labels = load_internal_dataset()

    train_indices, validation_indices, test_indices = (
        stratified_split(labels)
    )

    train_texts = [texts[i] for i in train_indices]
    train_labels = labels[train_indices]

    validation_texts = [texts[i] for i in validation_indices]
    validation_labels = labels[validation_indices]

    test_texts = [texts[i] for i in test_indices]
    test_labels = labels[test_indices]

    external_texts, external_labels = load_external_dataset()

    print("\nDATASET INFORMATION")
    print("-" * 75)

    print("Original internal records:", len(texts))
    print("Training records:", len(train_texts))
    print("Validation records:", len(validation_texts))
    print("Internal test records:", len(test_texts))
    print("External UCI records:", len(external_texts))

    # Baseline model
    baseline_vectorizer, baseline_model = train_model(
        train_texts,
        train_labels,
        "BASELINE MODEL"
    )

    # Counterexample model
    augmented_texts = (
        train_texts
        + LEGITIMATE_COUNTEREXAMPLES
        + SCAM_COUNTEREXAMPLES
    )

    augmented_labels = np.concatenate([
        train_labels,
        np.zeros(len(LEGITIMATE_COUNTEREXAMPLES), dtype=int),
        np.ones(len(SCAM_COUNTEREXAMPLES), dtype=int)
    ])

    augmented_vectorizer, augmented_model = train_model(
        augmented_texts,
        augmented_labels,
        "COUNTEREXAMPLE MODEL"
    )

    datasets = {
        "VALIDATION": (
            validation_texts,
            validation_labels
        ),
        "INTERNAL TEST": (
            test_texts,
            test_labels
        ),
        "EXTERNAL UCI": (
            external_texts,
            external_labels
        )
    }

    results = {}

    for dataset_name, (dataset_texts, dataset_labels) in datasets.items():

        print("\n\n" + "#" * 100)
        print("DATASET:", dataset_name)
        print("#" * 100)

        baseline_probabilities = get_probabilities(
            baseline_vectorizer,
            baseline_model,
            dataset_texts
        )

        augmented_probabilities = get_probabilities(
            augmented_vectorizer,
            augmented_model,
            dataset_texts
        )

        results[dataset_name] = {}

        results[dataset_name]["baseline"] = (
            print_separation_metrics(
                dataset_labels,
                baseline_probabilities,
                dataset_name + " - BASELINE"
            )
        )

        results[dataset_name]["counterexample"] = (
            print_separation_metrics(
                dataset_labels,
                augmented_probabilities,
                dataset_name + " - COUNTEREXAMPLE"
            )
        )

        print_probability_distribution(
            dataset_labels,
            baseline_probabilities,
            dataset_name + " - BASELINE"
        )

        print_probability_distribution(
            dataset_labels,
            augmented_probabilities,
            dataset_name + " - COUNTEREXAMPLE"
        )

        print_threshold_analysis(
            dataset_labels,
            baseline_probabilities,
            dataset_name + " - BASELINE"
        )

        print_threshold_analysis(
            dataset_labels,
            augmented_probabilities,
            dataset_name + " - COUNTEREXAMPLE"
        )

    print_model_comparison(results)

    print("\n" + "=" * 100)
    print("MODEL SEPARATION ANALYSIS COMPLETED")
    print("=" * 100)

    print("Production model modified: NO")
    print("Training dataset modified: NO")
    print("External dataset modified: NO")
    print("SQLite database modified: NO")

    print(
        "\nPR-AUC is reported as Average Precision. "
        "It is not the trapezoidal area under an interpolated PR curve."
    )


if __name__ == "__main__":
    main()
