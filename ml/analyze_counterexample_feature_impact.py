
import numpy as np

from ml.analyze_counterexample_prediction_changes import (
    ExperimentVectorizer,
    load_external_dataset,
    stratified_split,
    LEGITIMATE_COUNTEREXAMPLES,
    SCAM_COUNTEREXAMPLES
)

from ml.train_model import load_dataset
from ml.logistic_regression import LogisticRegression


RANDOM_SEED = 42
THRESHOLD = 0.50

TOP_FEATURES = 8
TOP_WEIGHT_CHANGES = 30

IMPORTANT_WORDS = {
    "pay", "send", "get", "will", "fee",
    "otp", "account", "claim", "receive",
    "password", "link", "share", "money",
    "bank", "verify", "urgent", "prize",
    "free", "service", "delivery",
    "internship", "application"
}


def load_training_data():

    texts, raw_labels = load_dataset()

    labels = np.asarray([
        1 if str(label).strip().lower()
        in {"1", "scam", "spam", "fraud"}
        else 0
        for label in raw_labels
    ], dtype=int)

    train_indices = stratified_split(labels)

    train_texts = [texts[i] for i in train_indices]
    train_labels = labels[train_indices]

    return train_texts, train_labels


def train_models():

    train_texts, train_labels = load_training_data()

    print("Training messages:", len(train_texts))

    # Baseline model
    baseline_vectorizer = ExperimentVectorizer()

    baseline_X = baseline_vectorizer.fit_transform(train_texts)

    baseline_model = LogisticRegression(
        learning_rate=0.1,
        epochs=2000,
        regularization=0.01,
        class_weight="balanced"
    )

    baseline_model.fit(baseline_X, train_labels)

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

    augmented_vectorizer = ExperimentVectorizer()

    augmented_X = augmented_vectorizer.fit_transform(
        augmented_texts
    )

    augmented_model = LogisticRegression(
        learning_rate=0.1,
        epochs=2000,
        regularization=0.01,
        class_weight="balanced"
    )

    augmented_model.fit(augmented_X, augmented_labels)

    print("Baseline vocabulary:", len(baseline_vectorizer.vocabulary))
    print("Counterexample vocabulary:", len(augmented_vectorizer.vocabulary))

    return (
        baseline_vectorizer,
        baseline_model,
        augmented_vectorizer,
        augmented_model
    )


def get_feature_names(vectorizer):

    return {
        index: feature
        for feature, index in vectorizer.vocabulary.items()
    }


def get_probability(vectorizer, model, message):

    matrix = vectorizer.transform([message])

    probability = float(
        np.asarray(model.predict_proba(matrix)).reshape(-1)[0]
    )

    return probability


def get_feature_contributions(vectorizer, model, message):

    matrix = vectorizer.transform([message])

    row = matrix.getrow(0)

    feature_names = get_feature_names(vectorizer)

    weights = np.asarray(model.weights).reshape(-1)

    contributions = []

    for index, value in zip(row.indices, row.data):

        if index >= len(weights):
            continue

        feature = feature_names.get(index, "UNKNOWN")

        contribution = float(value * weights[index])

        contributions.append({
            "feature": feature,
            "contribution": contribution
        })

    return contributions


def print_contributions(title, contributions):

    print("\n" + title)
    print("-" * 85)

    if not contributions:
        print("No known features.")
        return

    positive = sorted(
        [
            item for item in contributions
            if item["contribution"] > 0
        ],
        key=lambda item: item["contribution"],
        reverse=True
    )

    negative = sorted(
        [
            item for item in contributions
            if item["contribution"] < 0
        ],
        key=lambda item: item["contribution"]
    )

    print("\nFeatures pushing toward SCAM:")

    if not positive:
        print("None")

    for item in positive[:TOP_FEATURES]:

        print(
            f"{item['feature']:30}"
            f"{item['contribution']:+.6f}"
        )

    print("\nFeatures pushing toward LEGITIMATE:")

    if not negative:
        print("None")

    for item in negative[:TOP_FEATURES]:

        print(
            f"{item['feature']:30}"
            f"{item['contribution']:+.6f}"
        )


def analyze_message(
    index,
    category,
    messages,
    actual,
    old_prob,
    new_prob,
    baseline_vectorizer,
    baseline_model,
    augmented_vectorizer,
    augmented_model
):

    message = messages[index]

    actual_label = (
        "SCAM" if actual[index] == 1 else "LEGITIMATE"
    )

    print("\n" + "=" * 100)
    print(f"{category} | MESSAGE {index + 1}")
    print("=" * 100)

    print("Actual label:", actual_label)
    print("Message:", message)

    print(
        f"\nBaseline probability:      {old_prob[index] * 100:.4f}%"
    )

    print(
        f"Counterexample probability: {new_prob[index] * 100:.4f}%"
    )

    old_contributions = get_feature_contributions(
        baseline_vectorizer,
        baseline_model,
        message
    )

    new_contributions = get_feature_contributions(
        augmented_vectorizer,
        augmented_model,
        message
    )

    print_contributions(
        "BASELINE FEATURE CONTRIBUTIONS",
        old_contributions
    )

    print_contributions(
        "COUNTEREXAMPLE FEATURE CONTRIBUTIONS",
        new_contributions
    )

    old_features = {
        item["feature"]: item["contribution"]
        for item in old_contributions
    }

    new_features = {
        item["feature"]: item["contribution"]
        for item in new_contributions
    }

    common_features = set(old_features) & set(new_features)

    changes = []

    for feature in common_features:

        difference = (
            new_features[feature] - old_features[feature]
        )

        changes.append((feature, difference))

    changes.sort(
        key=lambda item: abs(item[1]),
        reverse=True
    )

    print("\nLARGEST COMMON-FEATURE CONTRIBUTION CHANGES")
    print("-" * 85)

    for feature, difference in changes[:10]:

        print(f"{feature:30}{difference:+.6f}")


def analyze_weight_changes(
    baseline_vectorizer,
    baseline_model,
    augmented_vectorizer,
    augmented_model
):

    print("\n" + "=" * 100)
    print("MODEL WEIGHT CHANGE ANALYSIS")
    print("=" * 100)

    old_names = get_feature_names(baseline_vectorizer)
    new_names = get_feature_names(augmented_vectorizer)

    old_weights = np.asarray(
        baseline_model.weights
    ).reshape(-1)

    new_weights = np.asarray(
        augmented_model.weights
    ).reshape(-1)

    old_mapping = {
        feature: old_weights[index]
        for index, feature in old_names.items()
        if index < len(old_weights)
    }

    new_mapping = {
        feature: new_weights[index]
        for index, feature in new_names.items()
        if index < len(new_weights)
    }

    common_features = set(old_mapping) & set(new_mapping)

    changes = []

    for feature in common_features:

        old_weight = float(old_mapping[feature])
        new_weight = float(new_mapping[feature])

        difference = new_weight - old_weight

        changes.append({
            "feature": feature,
            "old": old_weight,
            "new": new_weight,
            "difference": difference
        })

    changes.sort(
        key=lambda item: abs(item["difference"]),
        reverse=True
    )

    print("Common vocabulary features:", len(common_features))

    print("\nLargest absolute weight changes:")

    for item in changes[:TOP_WEIGHT_CHANGES]:

        print(
            f"{item['feature']:30}"
            f"{item['old']:+.6f}  "
            f"{item['new']:+.6f}  "
            f"{item['difference']:+.6f}"
        )

    print("\nIMPORTANT FEATURE CHECK")
    print("-" * 85)

    for feature in sorted(IMPORTANT_WORDS):

        if feature not in old_mapping:
            print(f"{feature:20} Not present in baseline")
            continue

        if feature not in new_mapping:
            print(f"{feature:20} Not present in counterexample model")
            continue

        old = float(old_mapping[feature])
        new = float(new_mapping[feature])

        print(
            f"{feature:20}"
            f"{old:+.6f}  "
            f"{new:+.6f}  "
            f"{new - old:+.6f}"
        )


def main():

    print("=" * 100)
    print("LINKSHIELD - COUNTEREXAMPLE FEATURE IMPACT ANALYSIS")
    print("=" * 100)

    messages, actual = load_external_dataset()

    (
        baseline_vectorizer,
        baseline_model,
        augmented_vectorizer,
        augmented_model
    ) = train_models()

    old_prob = np.asarray([
        get_probability(
            baseline_vectorizer,
            baseline_model,
            message
        )
        for message in messages
    ])

    new_prob = np.asarray([
        get_probability(
            augmented_vectorizer,
            augmented_model,
            message
        )
        for message in messages
    ])

    old_pred = (old_prob >= THRESHOLD).astype(int)
    new_pred = (new_prob >= THRESHOLD).astype(int)

    fp_to_tn = np.where(
        (actual == 0)
        & (old_pred == 1)
        & (new_pred == 0)
    )[0]

    tp_to_fn = np.where(
        (actual == 1)
        & (old_pred == 1)
        & (new_pred == 0)
    )[0]

    tn_to_fp = np.where(
        (actual == 0)
        & (old_pred == 0)
        & (new_pred == 1)
    )[0]

    fn_to_tp = np.where(
        (actual == 1)
        & (old_pred == 0)
        & (new_pred == 1)
    )[0]

    print("\nPREDICTION CHANGE COUNTS")
    print("-" * 85)

    print("FP -> TN:", len(fp_to_tn))
    print("TN -> FP:", len(tn_to_fp))
    print("TP -> FN:", len(tp_to_fn))
    print("FN -> TP:", len(fn_to_tp))

    analyze_weight_changes(
        baseline_vectorizer,
        baseline_model,
        augmented_vectorizer,
        augmented_model
    )

    # Analyze representative messages from both important categories.
    selected_fp_to_tn = fp_to_tn[:5]
    selected_tp_to_fn = tp_to_fn[:5]

    for index in selected_fp_to_tn:

        analyze_message(
            index,
            "FALSE POSITIVE -> TRUE NEGATIVE",
            messages,
            actual,
            old_prob,
            new_prob,
            baseline_vectorizer,
            baseline_model,
            augmented_vectorizer,
            augmented_model
        )

    for index in selected_tp_to_fn:

        analyze_message(
            index,
            "TRUE POSITIVE -> FALSE NEGATIVE",
            messages,
            actual,
            old_prob,
            new_prob,
            baseline_vectorizer,
            baseline_model,
            augmented_vectorizer,
            augmented_model
        )

    print("\n" + "=" * 100)
    print("FEATURE IMPACT ANALYSIS COMPLETED")
    print("=" * 100)

    print("Production model modified: NO")
    print("Training dataset modified: NO")
    print("External dataset modified: NO")
    print("SQLite database modified: NO")

    print(
        "\nNote: Weight changes are not identical to prediction "
        "contribution changes because the TF-IDF vocabulary and "
        "IDF values are refitted for the augmented model."
    )


if __name__ == "__main__":
    main()
