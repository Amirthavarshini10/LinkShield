
import random

from ml.train_model import load_dataset, calculate_metrics
from ml.tfidf import TFIDFVectorizer
from ml.logistic_regression import LogisticRegression


RANDOM_SEED = 42

INTERVIEW_MESSAGE = (
    "Thank you for attending the interview. "
    "We will contact you soon."
)

CONFIGURATIONS = [
    ("No weighting", None),
    ("Scam weight 2", {0: 1.0, 1: 2.0}),
    ("Scam weight 4", {0: 1.0, 1: 4.0}),
    ("Scam weight 6", {0: 1.0, 1: 6.0}),
    ("Scam weight 7", {0: 1.0, 1: 7.0}),
    ("Scam weight 9", {0: 1.0, 1: 9.0}),
    ("Balanced", "balanced"),
]


def create_three_way_split(texts, labels):
    """Create stratified 70/15/15 train, validation and test sets."""

    rng = random.Random(RANDOM_SEED)

    class_indices = {0: [], 1: []}

    for index, label in enumerate(labels):
        class_indices[int(label)].append(index)

    train_indices = []
    validation_indices = []
    test_indices = []

    for label in [0, 1]:

        indices = class_indices[label].copy()
        rng.shuffle(indices)

        total = len(indices)

        train_count = int(total * 0.70)
        validation_count = int(total * 0.15)

        train_indices.extend(indices[:train_count])

        validation_indices.extend(
            indices[train_count:train_count + validation_count]
        )

        test_indices.extend(
            indices[train_count + validation_count:]
        )

    rng.shuffle(train_indices)
    rng.shuffle(validation_indices)
    rng.shuffle(test_indices)

    def select(indices):
        return (
            [texts[i] for i in indices],
            [labels[i] for i in indices]
        )

    return (
        select(train_indices),
        select(validation_indices),
        select(test_indices)
    )


def main():

    texts, labels = load_dataset()

    (
        (train_texts, y_train),
        (validation_texts, y_validation),
        (test_texts, y_test)
    ) = create_three_way_split(texts, labels)

    print("=" * 75)
    print("LINKSHIELD CLASS WEIGHT EXPERIMENT")
    print("=" * 75)

    print("\nDATA SPLIT")
    print("-" * 75)
    print("Training samples:", len(train_texts))
    print("Validation samples:", len(validation_texts))
    print("Untouched test samples:", len(test_texts))

    print("\nTRAINING FEATURES")
    print("-" * 75)

    vectorizer = TFIDFVectorizer()

    X_train = vectorizer.fit_transform(train_texts)
    X_validation = vectorizer.transform(validation_texts)

    interview_vector = vectorizer.transform(
        [INTERVIEW_MESSAGE]
    )

    print("Features:", X_train.shape[1])
    print("Sparse matrix:", type(X_train).__name__)

    results = []

    for name, class_weight in CONFIGURATIONS:

        print("\n" + "=" * 75)
        print("EXPERIMENT:", name)
        print("=" * 75)

        model = LogisticRegression(
            learning_rate=0.1,
            epochs=2000,
            regularization=0.01,
            class_weight=class_weight
        )

        model.fit(X_train, y_train)

        predictions = model.predict(X_validation)

        metrics = calculate_metrics(
            y_validation,
            predictions
        )

        interview_probability = float(
            model.predict_proba(interview_vector)[0]
        )

        confusion = metrics["confusion_matrix"]

        false_positives = confusion[
            "actual_legitimate"
        ]["predicted_scam"]

        false_negatives = confusion[
            "actual_scam"
        ]["predicted_legitimate"]

        print("\nVALIDATION RESULTS")
        print("-" * 75)

        for key, value in metrics.items():
            print(f"{key}: {value}")

        print("\nERROR ANALYSIS")
        print("-" * 75)
        print("False positives:", false_positives)
        print("False negatives:", false_negatives)

        print("\nINTERVIEW MESSAGE")
        print("-" * 75)

        print(
            "Scam probability:",
            round(interview_probability * 100, 2),
            "%"
        )

        print(
            "Prediction:",
            "Scam" if interview_probability >= 0.5
            else "Legitimate"
        )

        results.append({
            "name": name,
            "metrics": metrics,
            "false_positives": false_positives,
            "false_negatives": false_negatives,
            "interview_probability": interview_probability
        })

    print("\n" + "=" * 100)
    print("FINAL VALIDATION COMPARISON")
    print("=" * 100)

    print(
        f"{'Configuration':20}"
        f"{'Accuracy':>11}"
        f"{'Scam Prec.':>12}"
        f"{'Scam Recall':>13}"
        f"{'Scam F1':>11}"
        f"{'Macro F1':>11}"
        f"{'FP':>7}"
        f"{'FN':>7}"
        f"{'Interview':>12}"
    )

    for result in results:

        metrics = result["metrics"]

        print(
            f"{result['name']:20}"
            f"{metrics['accuracy']:11.4f}"
            f"{metrics['scam_precision']:12.4f}"
            f"{metrics['scam_recall']:13.4f}"
            f"{metrics['scam_f1_score']:11.4f}"
            f"{metrics['macro_f1_score']:11.4f}"
            f"{result['false_positives']:7}"
            f"{result['false_negatives']:7}"
            f"{result['interview_probability'] * 100:11.2f}%"
        )

    print("\n" + "=" * 75)
    print("EXPERIMENT COMPLETED")
    print("=" * 75)

    print("Validation data was used for comparison.")
    print("Untouched test samples:", len(test_texts))
    print("Test data was not used for model selection.")
    print("No dataset or model files were modified.")


if __name__ == "__main__":
    main()
