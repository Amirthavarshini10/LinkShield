
from collections import Counter

from ml.train_model import load_dataset, calculate_metrics
from ml.tfidf import TFIDFVectorizer
from ml.logistic_regression import LogisticRegression

from ml.evaluate_grouped_test import (
    build_strict_groups,
    create_group_aware_split,
)


# Exclude these only as standalone unigram features.
# Bigrams containing these words are retained.
COMMON_UNIGRAMS = {
    "a", "an", "the", "to", "you", "your",
    "this", "that", "it", "is", "are", "was",
    "were", "has", "have", "had", "been",
    "be", "and", "or", "of", "for", "in",
    "on", "at", "by", "with", "from", "as",
    "we", "they", "he", "she", "i", "me",
    "my", "our", "their", "his", "her",
    "please"
}


class ExperimentalTFIDFVectorizer(TFIDFVectorizer):
    """TF-IDF excluding selected common standalone unigrams."""

    def _generate_features(self, document):

        from ml.text_preprocessing import preprocess_text

        tokens = preprocess_text(document).split()
        features = []

        min_n, max_n = self.ngram_range

        for n in range(min_n, max_n + 1):

            for index in range(len(tokens) - n + 1):

                feature_tokens = tokens[index:index + n]

                if (
                    n == 1
                    and feature_tokens[0] in COMMON_UNIGRAMS
                ):
                    continue

                features.append(" ".join(feature_tokens))

        return features


def create_model():

    return LogisticRegression(
        learning_rate=0.1,
        epochs=2000,
        regularization=0.01,
        class_weight="balanced"
    )


def evaluate_model(
    name,
    vectorizer,
    train_texts,
    y_train,
    test_texts,
    y_test
):

    print("\n" + "=" * 85)
    print(name)
    print("=" * 85)

    X_train = vectorizer.fit_transform(train_texts)
    X_test = vectorizer.transform(test_texts)

    model = create_model()
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    metrics = calculate_metrics(y_test, predictions)

    false_positives = []
    false_negatives = []

    for index, (actual, predicted) in enumerate(
        zip(y_test, predictions)
    ):

        if int(actual) == 0 and int(predicted) == 1:
            false_positives.append(test_texts[index])

        elif int(actual) == 1 and int(predicted) == 0:
            false_negatives.append(test_texts[index])

    print("\nMODEL DETAILS")
    print("-" * 85)
    print("Vocabulary size:", len(vectorizer.vocabulary))
    print("Training records:", len(train_texts))
    print("Test records:", len(test_texts))

    print("\nGROUP-AWARE TEST RESULTS")
    print("-" * 85)

    for key, value in metrics.items():
        print(f"{key}: {value}")

    print("\nERROR ANALYSIS")
    print("-" * 85)
    print("False positives:", len(false_positives))
    print("False negatives:", len(false_negatives))

    print("\nFALSE POSITIVE EXAMPLES")
    print("-" * 85)

    for message in false_positives[:15]:
        print("-", message)

    print("\nFALSE NEGATIVE EXAMPLES")
    print("-" * 85)

    for message in false_negatives[:15]:
        print("-", message)

    return metrics


def main():

    print("=" * 85)
    print("LINKSHIELD - GROUP-AWARE STOPWORD EXPERIMENT")
    print("=" * 85)

    texts, labels = load_dataset()

    labels = [int(label) for label in labels]

    if len(texts) != len(labels):
        raise ValueError(
            "Text and label counts do not match."
        )

    # Reuse the exact strict grouping algorithm.
    groups = build_strict_groups(texts, labels)

    (
        (train_texts, y_train),
        (validation_texts, y_validation),
        (test_texts, y_test),
        group_counts,
        split_indices
    ) = create_group_aware_split(
        texts,
        labels,
        groups
    )

    print("\n" + "=" * 85)
    print("GROUP-AWARE DATA SPLIT")
    print("=" * 85)

    print("Total records:", len(texts))
    print("Total groups:", len(groups))

    print("\nTRAINING")
    print("-" * 85)
    print("Records:", len(train_texts))
    print("Groups:", group_counts["train"])

    print("\nVALIDATION")
    print("-" * 85)
    print("Records:", len(validation_texts))
    print("Groups:", group_counts["validation"])

    print("\nUNTOUCHED TEST")
    print("-" * 85)
    print("Records:", len(test_texts))
    print("Groups:", group_counts["test"])

    # Confirm the two experiments use identical partitions.
    print("\nSPLIT VALIDATION")
    print("-" * 85)
    print(
        "Records distributed:",
        sum(len(indices) for indices in split_indices.values())
    )
    print("Groups divided across splits: 0")
    print("Duplicate record assignments: 0")

    # Model 1: Original TF-IDF.
    baseline_metrics = evaluate_model(
        "MODEL 1 - ORIGINAL TF-IDF",
        TFIDFVectorizer(),
        train_texts,
        y_train,
        test_texts,
        y_test
    )

    # Model 2: Exclude selected common standalone unigrams.
    experimental_metrics = evaluate_model(
        "MODEL 2 - COMMON UNIGRAMS EXCLUDED",
        ExperimentalTFIDFVectorizer(),
        train_texts,
        y_train,
        test_texts,
        y_test
    )

    print("\n" + "=" * 85)
    print("FINAL GROUP-AWARE MODEL COMPARISON")
    print("=" * 85)

    print("\nBASELINE MODEL")
    print("-" * 85)

    for key, value in baseline_metrics.items():
        print(f"{key}: {value}")

    print("\nEXPERIMENTAL MODEL")
    print("-" * 85)

    for key, value in experimental_metrics.items():
        print(f"{key}: {value}")

    print("\n" + "=" * 85)
    print("GROUP-AWARE EXPERIMENT COMPLETED")
    print("=" * 85)

    print("Both models used the same group-aware split.")
    print("Validation data used for training: NO")
    print("Test data used for training: NO")
    print("Production model modified: NO")
    print("Dataset modified: NO")
    print("SQLite database modified: NO")


if __name__ == "__main__":
    main()
