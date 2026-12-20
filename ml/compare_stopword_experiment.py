
from collections import Counter

from ml.train_model import load_dataset, calculate_metrics
from ml.tfidf import TFIDFVectorizer
from ml.logistic_regression import LogisticRegression
from ml.tune_class_weights import create_three_way_split


# Only standalone unigram features are excluded.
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
    """TF-IDF that excludes selected standalone common words."""

    def _generate_features(self, document):

        tokens = self._tokenize(document)
        features = []

        min_n, max_n = self.ngram_range

        for n in range(min_n, max_n + 1):

            for index in range(len(tokens) - n + 1):

                feature_tokens = tokens[index:index + n]

                # Exclude selected standalone unigrams only.
                if n == 1 and feature_tokens[0] in COMMON_UNIGRAMS:
                    continue

                # Keep all bigrams, even if they contain common words.
                features.append(" ".join(feature_tokens))

        return features

    def _tokenize(self, document):
        from ml.text_preprocessing import preprocess_text
        return preprocess_text(document).split()


def create_model():
    return LogisticRegression(
        learning_rate=0.1,
        epochs=2000,
        regularization=0.01,
        class_weight="balanced"
    )


def evaluate_model(name, vectorizer, train_texts, y_train, test_texts, y_test):

    print("\n" + "=" * 85)
    print(name)
    print("=" * 85)

    X_train = vectorizer.fit_transform(train_texts)
    X_test = vectorizer.transform(test_texts)

    model = create_model()
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    metrics = calculate_metrics(y_test, predictions)

    print("\nVocabulary size:", len(vectorizer.vocabulary))

    print("\nTEST RESULTS")
    print("-" * 85)

    for key, value in metrics.items():
        print(f"{key}: {value}")

    false_positives = []
    false_negatives = []

    for index, (actual, predicted) in enumerate(
        zip(y_test, predictions)
    ):

        if int(actual) == 0 and int(predicted) == 1:
            false_positives.append(test_texts[index])

        elif int(actual) == 1 and int(predicted) == 0:
            false_negatives.append(test_texts[index])

    print("\nFalse positives:", len(false_positives))
    print("False negatives:", len(false_negatives))

    print("\nFALSE POSITIVE EXAMPLES")
    print("-" * 85)

    for message in false_positives[:10]:
        print("-", message)

    print("\nFALSE NEGATIVE EXAMPLES")
    print("-" * 85)

    for message in false_negatives[:10]:
        print("-", message)

    return metrics


def main():

    print("=" * 85)
    print("LINKSHIELD - CONTROLLED STOPWORD FEATURE EXPERIMENT")
    print("=" * 85)

    texts, labels = load_dataset()

    (
        (train_texts, y_train),
        (validation_texts, y_validation),
        (test_texts, y_test)
    ) = create_three_way_split(texts, labels)

    print("\nDATASET SPLIT")
    print("-" * 85)
    print("Training:", len(train_texts))
    print("Validation:", len(validation_texts))
    print("Test:", len(test_texts))

    print("\nThe same split is used for both models.")
    print("The validation set is not used for training.")

    baseline_metrics = evaluate_model(
        "MODEL 1 - ORIGINAL TF-IDF",
        TFIDFVectorizer(),
        train_texts,
        y_train,
        test_texts,
        y_test
    )

    experimental_metrics = evaluate_model(
        "MODEL 2 - COMMON UNIGRAMS EXCLUDED",
        ExperimentalTFIDFVectorizer(),
        train_texts,
        y_train,
        test_texts,
        y_test
    )

    print("\n" + "=" * 85)
    print("FINAL MODEL COMPARISON")
    print("=" * 85)

    print("\nBASELINE:")
    for key, value in baseline_metrics.items():
        print(f"{key}: {value}")

    print("\nEXPERIMENTAL:")
    for key, value in experimental_metrics.items():
        print(f"{key}: {value}")

    print("\n" + "=" * 85)
    print("EXPERIMENT COMPLETED")
    print("=" * 85)

    print("No production model was modified.")
    print("No dataset records were modified.")
    print("No SQLite database records were modified.")
    print("No external benchmark data was used.")


if __name__ == "__main__":
    main()
