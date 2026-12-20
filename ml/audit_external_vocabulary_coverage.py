
from collections import Counter
import numpy as np

from ml.train_model import load_dataset
from ml.tfidf import TFIDFVectorizer
from ml.text_preprocessing import preprocess_text


DATASET_PATH = "ml/external_test/SMSSpamCollection"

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

    def _generate_features(self, document):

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


def load_external_dataset():

    messages = []
    labels = []

    with open(
        DATASET_PATH,
        "r",
        encoding="utf-8",
        errors="replace"
    ) as file:

        for line in file:

            line = line.rstrip("\r\n")

            if "\t" not in line:
                continue

            label, message = line.split("\t", 1)

            label = label.strip().lower()
            message = message.strip()

            if not message:
                continue

            if label == "spam":
                labels.append(1)

            elif label == "ham":
                labels.append(0)

            else:
                continue

            messages.append(message)

    if not messages:
        raise ValueError("No valid external messages found.")

    return messages, np.asarray(labels, dtype=int)


def analyze_class(class_name, messages, vocabulary):

    all_features = Counter()
    unknown_features = Counter()

    total_features = 0
    known_features = 0

    total_unigrams = 0
    known_unigrams = 0

    total_bigrams = 0
    known_bigrams = 0

    messages_with_no_known_features = 0
    message_coverage_values = []

    for message in messages:

        features = ExperimentalTFIDFVectorizer()._generate_features(
            message
        )

        message_known = 0

        for feature in features:

            total_features += 1
            all_features[feature] += 1

            is_known = feature in vocabulary

            if is_known:
                known_features += 1
                message_known += 1
            else:
                unknown_features[feature] += 1

            if " " in feature:

                total_bigrams += 1

                if is_known:
                    known_bigrams += 1

            else:

                total_unigrams += 1

                if is_known:
                    known_unigrams += 1

        if features:

            coverage = message_known / len(features)
            message_coverage_values.append(coverage)

        else:
            coverage = 0.0
            message_coverage_values.append(coverage)

        if message_known == 0:
            messages_with_no_known_features += 1

    unknown_count = total_features - known_features

    print("\n" + "=" * 85)
    print(f"{class_name} VOCABULARY COVERAGE")
    print("=" * 85)

    print("Messages:", len(messages))
    print("Total feature occurrences:", total_features)
    print("Known feature occurrences:", known_features)
    print("Unknown feature occurrences:", unknown_count)

    if total_features:

        print(
            f"Overall feature coverage: "
            f"{known_features / total_features * 100:.2f}%"
        )

        print(
            f"Overall unknown rate: "
            f"{unknown_count / total_features * 100:.2f}%"
        )

    print("\nUNIGRAM COVERAGE")
    print("-" * 85)

    if total_unigrams:

        print("Total unigrams:", total_unigrams)
        print("Known unigrams:", known_unigrams)
        print(
            f"Coverage: "
            f"{known_unigrams / total_unigrams * 100:.2f}%"
        )

    print("\nBIGRAM COVERAGE")
    print("-" * 85)

    if total_bigrams:

        print("Total bigrams:", total_bigrams)
        print("Known bigrams:", known_bigrams)
        print(
            f"Coverage: "
            f"{known_bigrams / total_bigrams * 100:.2f}%"
        )

    print("\nMESSAGE-LEVEL COVERAGE")
    print("-" * 85)

    print(
        "Average message coverage:",
        f"{np.mean(message_coverage_values) * 100:.2f}%"
    )

    print(
        "Messages with zero known features:",
        messages_with_no_known_features
    )

    print(
        "Percentage with zero known features:",
        f"{messages_with_no_known_features / len(messages) * 100:.2f}%"
    )

    print("\nTOP 25 UNKNOWN FEATURES")
    print("-" * 85)

    for feature, count in unknown_features.most_common(25):

        print(f"{feature:35} {count}")

    print("\nTOP 15 KNOWN FEATURES")
    print("-" * 85)

    known_counts = Counter({
        feature: count
        for feature, count in all_features.items()
        if feature in vocabulary
    })

    for feature, count in known_counts.most_common(15):

        print(f"{feature:35} {count}")

    return {
        "class": class_name,
        "messages": len(messages),
        "total": total_features,
        "known": known_features,
        "unknown": unknown_count,
        "coverage": (
            known_features / total_features * 100
            if total_features else 0
        ),
        "zero_known": messages_with_no_known_features,
        "unknown_features": unknown_features
    }


def main():

    print("=" * 85)
    print("LINKSHIELD - EXTERNAL VOCABULARY COVERAGE AUDIT")
    print("=" * 85)

    print("\nLoading internal training dataset...")

    train_texts, train_labels = load_dataset()

    train_labels = np.asarray(train_labels, dtype=int)

    print("Training messages:", len(train_texts))

    print("\nLoading external SMS dataset...")

    external_messages, external_labels = load_external_dataset()

    print("External messages:", len(external_messages))

    print("\nFitting experimental vocabulary...")

    vectorizer = ExperimentalTFIDFVectorizer()

    vectorizer.fit_transform(train_texts)

    vocabulary = vectorizer.vocabulary

    print("Experimental vocabulary size:", len(vocabulary))

    legitimate_messages = [
        message
        for message, label in zip(
            external_messages,
            external_labels
        )
        if label == 0
    ]

    spam_messages = [
        message
        for message, label in zip(
            external_messages,
            external_labels
        )
        if label == 1
    ]

    legitimate_result = analyze_class(
        "LEGITIMATE (HAM)",
        legitimate_messages,
        vocabulary
    )

    spam_result = analyze_class(
        "SPAM",
        spam_messages,
        vocabulary
    )

    print("\n" + "=" * 85)
    print("FINAL COVERAGE COMPARISON")
    print("=" * 85)

    print(
        f"{'Metric':35}"
        f"{'Legitimate':20}"
        f"{'Spam':20}"
    )

    print("-" * 85)

    print(
        f"{'Messages':35}"
        f"{legitimate_result['messages']:<20}"
        f"{spam_result['messages']:<20}"
    )

    print(
        f"{'Feature coverage (%)':35}"
        f"{legitimate_result['coverage']:<20.2f}"
        f"{spam_result['coverage']:<20.2f}"
    )

    legitimate_zero = (
        legitimate_result["zero_known"]
        / legitimate_result["messages"] * 100
    )

    spam_zero = (
        spam_result["zero_known"]
        / spam_result["messages"] * 100
    )

    print(
        f"{'Zero-known-feature messages (%)':35}"
        f"{legitimate_zero:<20.2f}"
        f"{spam_zero:<20.2f}"
    )

    print("\n" + "=" * 85)
    print("AUDIT COMPLETED")
    print("=" * 85)

    print("Production model modified: NO")
    print("Training dataset modified: NO")
    print("External dataset modified: NO")
    print("SQLite database modified: NO")


if __name__ == "__main__":
    main()
