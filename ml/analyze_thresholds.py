
from ml.train_model import load_dataset
from ml.tfidf import TFIDFVectorizer
from ml.logistic_regression import LogisticRegression
from ml.tune_class_weights import create_three_way_split


THRESHOLDS = [
    0.40, 0.45, 0.48, 0.50, 0.52,
    0.55, 0.58, 0.60, 0.65, 0.70
]


def evaluate_threshold(y_true, probabilities, threshold):

    tp = tn = fp = fn = 0

    for actual, probability in zip(y_true, probabilities):

        predicted = 1 if probability >= threshold else 0

        if int(actual) == 1 and predicted == 1:
            tp += 1
        elif int(actual) == 0 and predicted == 0:
            tn += 1
        elif int(actual) == 0 and predicted == 1:
            fp += 1
        elif int(actual) == 1 and predicted == 0:
            fn += 1

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    accuracy = (
        (tp + tn) / (tp + tn + fp + fn)
        if tp + tn + fp + fn else 0
    )

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn
    }


def main():

    texts, labels = load_dataset()

    (
        (train_texts, y_train),
        (validation_texts, y_validation),
        (test_texts, y_test)
    ) = create_three_way_split(texts, labels)

    print("=" * 85)
    print("LINKSHIELD THRESHOLD CALIBRATION")
    print("=" * 85)

    print("\nDATA SPLIT")
    print("-" * 85)
    print("Training samples:", len(train_texts))
    print("Validation samples:", len(validation_texts))
    print("Reserved test samples:", len(test_texts))

    print("\nTraining temporary balanced model...")

    vectorizer = TFIDFVectorizer()

    X_train = vectorizer.fit_transform(train_texts)
    X_validation = vectorizer.transform(validation_texts)

    model = LogisticRegression(
        learning_rate=0.1,
        epochs=2000,
        regularization=0.01,
        class_weight="balanced"
    )

    model.fit(X_train, y_train)

    probabilities = model.predict_proba(X_validation)

    results = []

    print("\nVALIDATION THRESHOLD COMPARISON")
    print("=" * 85)

    print(
        f"{'Threshold':<12}"
        f"{'Accuracy':<12}"
        f"{'Precision':<12}"
        f"{'Recall':<12}"
        f"{'F1':<12}"
        f"{'FP':<8}"
        f"{'FN':<8}"
    )

    print("-" * 85)

    for threshold in THRESHOLDS:

        metrics = evaluate_threshold(
            y_validation,
            probabilities,
            threshold
        )

        results.append((threshold, metrics))

        print(
            f"{threshold * 100:<12.0f}"
            f"{metrics['accuracy']:<12.4f}"
            f"{metrics['precision']:<12.4f}"
            f"{metrics['recall']:<12.4f}"
            f"{metrics['f1']:<12.4f}"
            f"{metrics['fp']:<8}"
            f"{metrics['fn']:<8}"
        )

    print("\nDETAILED CONFUSION COUNTS")
    print("=" * 85)

    for threshold, metrics in results:

        print(f"\nThreshold: {threshold * 100:.0f}%")
        print("True positives:", metrics["tp"])
        print("True negatives:", metrics["tn"])
        print("False positives:", metrics["fp"])
        print("False negatives:", metrics["fn"])

    perfect_recall_results = [
        (threshold, metrics)
        for threshold, metrics in results
        if metrics["recall"] == 1.0
    ]

    print("\nRECOMMENDATION ANALYSIS")
    print("=" * 85)

    if perfect_recall_results:

        best_threshold, best_metrics = min(
            perfect_recall_results,
            key=lambda item: (
                item[1]["fp"],
                -item[1]["precision"],
                -item[1]["f1"]
            )
        )

        print(
            "Best tested threshold with 100% scam recall:",
            f"{best_threshold * 100:.0f}%"
        )

        print("False positives:", best_metrics["fp"])
        print("False negatives:", best_metrics["fn"])
        print("Scam precision:", best_metrics["precision"])
        print("Scam F1:", best_metrics["f1"])

        print(
            "\nThis is a validation-based candidate, "
            "not an approved production threshold."
        )

    else:
        print("No tested threshold achieved 100% scam recall.")
        print("Review the recall and false-negative trade-off.")

    print("\n" + "=" * 85)
    print("THRESHOLD ANALYSIS COMPLETED")
    print("=" * 85)

    print("Validation data used for threshold comparison.")
    print("Reserved test data was not evaluated.")
    print("No dataset or model files were modified.")


if __name__ == "__main__":
    main()
