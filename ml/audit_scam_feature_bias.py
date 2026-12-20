
from collections import Counter, defaultdict
import numpy as np

from ml.train_model import load_dataset
from ml.tfidf import TFIDFVectorizer
from ml.logistic_regression import LogisticRegression
from ml.text_preprocessing import preprocess_text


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

IMPORTANT_FEATURES = [
    "pay", "send", "get", "will", "fee",
    "otp", "account", "claim", "free",
    "receive", "password", "link", "share",
    "money", "bank", "verify", "urgent",
    "prize", "call", "stop", "work",
    "service", "delivery", "internship",
    "application", "official", "scheduled"
]


class AuditVectorizer(TFIDFVectorizer):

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


def normalize_labels(labels):

    normalized = []

    for label in labels:

        value = str(label).strip().lower()

        if value in {"1", "scam", "spam", "fraud"}:
            normalized.append(1)

        elif value in {"0", "legitimate", "ham", "genuine"}:
            normalized.append(0)

        else:
            raise ValueError(
                f"Unknown dataset label: {label}"
            )

    return np.asarray(normalized, dtype=int)


def collect_document_frequencies(texts, labels):

    scam_frequency = Counter()
    legitimate_frequency = Counter()

    scam_documents = 0
    legitimate_documents = 0

    for text, label in zip(texts, labels):

        features = set(
            AuditVectorizer()._generate_features(text)
        )

        if label == 1:

            scam_documents += 1
            scam_frequency.update(features)

        else:

            legitimate_documents += 1
            legitimate_frequency.update(features)

    return (
        scam_frequency,
        legitimate_frequency,
        scam_documents,
        legitimate_documents
    )


def calculate_association(
    scam_count,
    legitimate_count,
    scam_total,
    legitimate_total
):

    scam_rate = scam_count / max(scam_total, 1)
    legitimate_rate = legitimate_count / max(
        legitimate_total, 1
    )

    difference = (scam_rate - legitimate_rate) * 100

    # Smoothed log odds ratio.
    scam_odds = (
        (scam_count + 0.5)
        / (scam_total - scam_count + 0.5)
    )

    legitimate_odds = (
        (legitimate_count + 0.5)
        / (legitimate_total - legitimate_count + 0.5)
    )

    log_odds = np.log(
        scam_odds / legitimate_odds
    )

    return scam_rate, legitimate_rate, difference, log_odds


def print_feature_details(
    feature,
    scam_frequency,
    legitimate_frequency,
    scam_total,
    legitimate_total,
    model_weight=None
):

    scam_count = scam_frequency.get(feature, 0)
    legitimate_count = legitimate_frequency.get(
        feature, 0
    )

    scam_rate, legitimate_rate, difference, log_odds = (
        calculate_association(
            scam_count,
            legitimate_count,
            scam_total,
            legitimate_total
        )
    )

    if scam_count == 0 and legitimate_count == 0:
        association = "NOT FOUND"
    elif difference > 0:
        association = "SCAM-ASSOCIATED"
    elif difference < 0:
        association = "LEGITIMATE-ASSOCIATED"
    else:
        association = "EQUAL FREQUENCY"

    print(f"\nFeature: {feature}")

    print(
        f"Scam documents: {scam_count}/{scam_total} "
        f"({scam_rate * 100:.2f}%)"
    )

    print(
        f"Legitimate documents: "
        f"{legitimate_count}/{legitimate_total} "
        f"({legitimate_rate * 100:.2f}%)"
    )

    print(f"Frequency difference: {difference:+.2f} percentage points")
    print(f"Smoothed log odds: {log_odds:+.4f}")
    print("Association:", association)

    if model_weight is not None:
        print(f"Learned model weight: {model_weight:+.6f}")


def print_top_features(
    title,
    frequency,
    total_documents,
    other_frequency,
    other_total,
    model_weights,
    vocabulary,
    scam_features=True
):

    results = []

    for feature, count in frequency.items():

        if feature not in vocabulary:
            continue

        other_count = other_frequency.get(feature, 0)

        _, _, difference, log_odds = calculate_association(
            count,
            other_count,
            total_documents,
            other_total
        )

        weight = float(
            model_weights[vocabulary[feature]]
        )

        results.append(
            (
                feature,
                count,
                difference,
                log_odds,
                weight
            )
        )

    if scam_features:

        results.sort(
            key=lambda item: item[3],
            reverse=True
        )

    else:

        results.sort(
            key=lambda item: item[3]
        )

    print("\n" + "=" * 100)
    print(title)
    print("=" * 100)

    print(
        f"{'Feature':30}"
        f"{'Count':10}"
        f"{'Rate diff':15}"
        f"{'Log odds':15}"
        f"{'Model weight':15}"
    )

    print("-" * 100)

    for feature, count, difference, log_odds, weight in results[:25]:

        print(
            f"{feature[:29]:30}"
            f"{count:<10}"
            f"{difference:+.2f}%{'':5}"
            f"{log_odds:+.4f}{'':5}"
            f"{weight:+.6f}"
        )


def main():

    print("=" * 100)
    print("LINKSHIELD - SCAM FEATURE BIAS AUDIT")
    print("=" * 100)

    texts, raw_labels = load_dataset()

    labels = normalize_labels(raw_labels)

    scam_total = int(np.sum(labels == 1))
    legitimate_total = int(np.sum(labels == 0))

    print("\nDATASET SUMMARY")
    print("-" * 100)

    print("Total messages:", len(texts))
    print("Scam messages:", scam_total)
    print("Legitimate messages:", legitimate_total)

    print(
        "Scam percentage:",
        f"{scam_total / len(labels) * 100:.2f}%"
    )

    (
        scam_frequency,
        legitimate_frequency,
        scam_documents,
        legitimate_documents
    ) = collect_document_frequencies(texts, labels)

    print("\nTRAINING TEMPORARY AUDIT MODEL")
    print("-" * 100)

    vectorizer = AuditVectorizer()

    X = vectorizer.fit_transform(texts)

    model = LogisticRegression(
        learning_rate=0.1,
        epochs=2000,
        regularization=0.01,
        class_weight="balanced"
    )

    model.fit(X, labels)

    vocabulary = vectorizer.vocabulary

    print("Vocabulary size:", len(vocabulary))
    print("Temporary model training completed.")

    print("\n" + "=" * 100)
    print("IMPORTANT FEATURE ASSOCIATION ANALYSIS")
    print("=" * 100)

    for feature in IMPORTANT_FEATURES:

        print_feature_details(
            feature,
            scam_frequency,
            legitimate_frequency,
            scam_documents,
            legitimate_documents,
            model.weights[vocabulary[feature]]
            if feature in vocabulary else None
        )

    print_top_features(
        "TOP SCAM-ASSOCIATED FEATURES",
        scam_frequency,
        scam_documents,
        legitimate_frequency,
        legitimate_documents,
        model.weights,
        vocabulary,
        scam_features=True
    )

    print_top_features(
        "TOP LEGITIMATE-ASSOCIATED FEATURES",
        legitimate_frequency,
        legitimate_documents,
        scam_frequency,
        scam_documents,
        model.weights,
        vocabulary,
        scam_features=False
    )

    print("\n" + "=" * 100)
    print("BIAS AUDIT COMPLETED")
    print("=" * 100)

    print("Production model modified: NO")
    print("Training dataset modified: NO")
    print("External dataset modified: NO")
    print("SQLite database modified: NO")
    print("Production model JSON overwritten: NO")


if __name__ == "__main__":
    main()
