
from ml.train_model import (
    load_dataset,
    stratified_split,
    calculate_metrics
)

from ml.tfidf import TFIDFVectorizer
from ml.logistic_regression import LogisticRegression


TEST_MESSAGE = (
    "Thank you for attending the interview. "
    "We will contact you soon."
)


def run_experiment(X_train, X_test, y_train, y_test,
                   class_weight, experiment_name):

    print("\n" + "=" * 60)
    print(experiment_name)
    print("=" * 60)

    model = LogisticRegression(
        learning_rate=0.1,
        epochs=2000,
        regularization=0.01,
        class_weight=class_weight
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    metrics = calculate_metrics(
        y_test,
        predictions
    )

    interview_vector = vectorizer.transform(
        [TEST_MESSAGE]
    )

    probability = model.predict_proba(
        interview_vector
    )[0]

    print("\nEvaluation metrics:")
    print("Accuracy:", metrics["accuracy"])
    print("Scam precision:", metrics["scam_precision"])
    print("Scam recall:", metrics["scam_recall"])
    print("Scam F1:", metrics["scam_f1_score"])
    print("Legitimate F1:", metrics["legitimate_f1_score"])
    print("Macro F1:", metrics["macro_f1_score"])

    print("\nConfusion matrix:")
    print(metrics["confusion_matrix"])

    print("\nInterview message:")
    print("Scam probability:", round(probability * 100, 2), "%")
    print(
        "Legitimate probability:",
        round((1 - probability) * 100, 2),
        "%"
    )

    print(
        "Prediction:",
        "Scam" if probability >= 0.5 else "Legitimate"
    )

    return metrics, float(probability)


def main():
    global vectorizer

    texts, labels = load_dataset()

    X_train, X_test, y_train, y_test = stratified_split(
        texts,
        labels
    )

    print("\nLINKSHIELD CLASS WEIGHT COMPARISON")
    print("Training samples:", len(X_train))
    print("Testing samples:", len(X_test))

    vectorizer = TFIDFVectorizer()

    X_train_vectors = vectorizer.fit_transform(X_train)
    X_test_vectors = vectorizer.transform(X_test)

    print("Features:", X_train_vectors.shape[1])

    balanced_metrics, balanced_probability = run_experiment(
        X_train_vectors,
        X_test_vectors,
        y_train,
        y_test,
        "balanced",
        "EXPERIMENT A - BALANCED CLASS WEIGHTS"
    )

    normal_metrics, normal_probability = run_experiment(
        X_train_vectors,
        X_test_vectors,
        y_train,
        y_test,
        None,
        "EXPERIMENT B - EQUAL CLASS WEIGHTS"
    )

    print("\n" + "=" * 60)
    print("FINAL COMPARISON")
    print("=" * 60)

    print(
        f"{'Metric':25}"
        f"{'Balanced':>15}"
        f"{'Equal':>15}"
    )

    comparisons = [
        ("Accuracy", "accuracy"),
        ("Scam precision", "scam_precision"),
        ("Scam recall", "scam_recall"),
        ("Scam F1", "scam_f1_score"),
        ("Legitimate F1", "legitimate_f1_score"),
        ("Macro F1", "macro_f1_score")
    ]

    for label, key in comparisons:
        print(
            f"{label:25}"
            f"{balanced_metrics[key]:>15.4f}"
            f"{normal_metrics[key]:>15.4f}"
        )

    print("\nInterview Scam Probability:")
    print("Balanced:", round(balanced_probability * 100, 2), "%")
    print("Equal:", round(normal_probability * 100, 2), "%")

    print("\nComparison completed.")
    print("No model or dataset files were modified.")


if __name__ == "__main__":
    main()
