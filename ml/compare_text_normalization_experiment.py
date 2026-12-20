
import re
import numpy as np

from ml.train_model import load_dataset
from ml.tfidf import TFIDFVectorizer
from ml.logistic_regression import LogisticRegression
from ml.text_preprocessing import preprocess_text


EXTERNAL_DATASET = "ml/external_test/SMSSpamCollection"
RANDOM_SEED = 42
THRESHOLD = 0.50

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


ABBREVIATIONS = {
    "u": "you",
    "ur": "your",
    "r": "are",
    "txt": "text",
    "msg": "message",
    "msgs": "messages",
    "pls": "please",
    "plz": "please",
    "thx": "thanks",
    "thanx": "thanks",
    "b4": "before",
    "2day": "today",
    "2moro": "tomorrow",
    "2nite": "tonight",
    "gr8": "great",
    "nite": "night",
    "luv": "love",
    "wanna": "want to",
    "gonna": "going to",
    "gotta": "got to",
    "coz": "because",
    "cos": "because",
    "abt": "about",
    "mins": "minutes",
    "min": "minutes",
    "wk": "week",
    "wks": "weeks",
    "tmr": "tomorrow",
    "asap": "as soon as possible"
}


def normalize_text(text):

    text = str(text).lower()

    # Normalize email addresses.
    text = re.sub(
        r"\b[\w.+-]+@[\w.-]+\.[a-z]{2,}\b",
        " emailtoken ",
        text
    )

    # Normalize URLs and domains.
    text = re.sub(
        r"(?:https?://|www\.)\S+",
        " urltoken ",
        text
    )

    # Normalize premium-rate charges before general currency.
    text = re.sub(
        r"\b\d+(?:\.\d+)?\s*(?:p/|p\b|pence\b|per\s*(?:msg|message|week|wk))",
        " premiumratetoken ",
        text
    )

    # Normalize currency values.
    text = re.sub(
        r"(?:₹|rs\.?|inr|usd|\$|£|€)\s*\d+(?:[.,]\d+)*",
        " moneytoken ",
        text
    )

    text = re.sub(
        r"\b\d+(?:[.,]\d+)*\s*(?:rupees|rupee|dollars|pounds)\b",
        " moneytoken ",
        text
    )

    # Normalize phone numbers.
    text = re.sub(
        r"(?<!\w)(?:\+?\d[\d\s().-]{7,}\d)(?!\w)",
        " phonenumbertoken ",
        text
    )

    # Normalize remaining long numeric identifiers.
    text = re.sub(
        r"\b\d{4,}\b",
        " numbertoken ",
        text
    )

    # Normalize SMS abbreviations.
    for abbreviation, replacement in ABBREVIATIONS.items():

        text = re.sub(
            rf"\b{re.escape(abbreviation)}\b",
            replacement,
            text
        )

    return text


class BaselineVectorizer(TFIDFVectorizer):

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


class ImprovedVectorizer(TFIDFVectorizer):

    def _generate_features(self, document):

        normalized = normalize_text(document)
        tokens = preprocess_text(normalized).split()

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
        EXTERNAL_DATASET,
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

    return messages, np.asarray(labels, dtype=int)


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
        test_indices.extend(indices[validation_end:])

    return (
        np.asarray(train_indices, dtype=int),
        np.asarray(validation_indices, dtype=int),
        np.asarray(test_indices, dtype=int)
    )


def calculate_metrics(actual, predicted):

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

    macro_f1 = (scam_f1 + legitimate_f1) / 2

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "scam_f1": scam_f1,
        "legitimate_f1": legitimate_f1,
        "macro_f1": macro_f1,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp
    }


def print_metrics(title, actual, probabilities):

    predicted = (
        probabilities >= THRESHOLD
    ).astype(int)

    metrics = calculate_metrics(actual, predicted)

    print("\n" + "=" * 85)
    print(title)
    print("=" * 85)

    print(f"Accuracy:              {metrics['accuracy'] * 100:.2f}%")
    print(f"Scam precision:        {metrics['precision'] * 100:.2f}%")
    print(f"Scam recall:           {metrics['recall'] * 100:.2f}%")
    print(f"Scam F1:               {metrics['scam_f1'] * 100:.2f}%")
    print(f"Legitimate F1:         {metrics['legitimate_f1'] * 100:.2f}%")
    print(f"Macro F1:              {metrics['macro_f1'] * 100:.2f}%")

    print("\nConfusion Matrix")
    print("-------------------------")
    print("True negatives:", metrics["tn"])
    print("False positives:", metrics["fp"])
    print("False negatives:", metrics["fn"])
    print("True positives:", metrics["tp"])

    return metrics


def train_experiment(name, vectorizer_class, train_texts, train_labels):

    print("\n" + "#" * 85)
    print("TRAINING:", name)
    print("#" * 85)

    vectorizer = vectorizer_class()

    X_train = vectorizer.fit_transform(train_texts)

    model = LogisticRegression(
        learning_rate=0.1,
        epochs=2000,
        regularization=0.01,
        class_weight="balanced"
    )

    model.fit(X_train, train_labels)

    print("Vocabulary size:", len(vectorizer.vocabulary))
    print("Training completed.")

    return vectorizer, model


def evaluate_experiment(
    name,
    vectorizer,
    model,
    validation_texts,
    validation_labels,
    test_texts,
    test_labels,
    external_texts,
    external_labels
):

    print("\n" + "#" * 85)
    print(name, "- VALIDATION")
    print("#" * 85)

    validation_matrix = vectorizer.transform(validation_texts)
    validation_probabilities = model.predict_proba(validation_matrix)

    validation_metrics = print_metrics(
        name + " VALIDATION RESULTS",
        validation_labels,
        validation_probabilities
    )

    print("\n" + "#" * 85)
    print(name, "- INTERNAL TEST")
    print("#" * 85)

    test_matrix = vectorizer.transform(test_texts)
    test_probabilities = model.predict_proba(test_matrix)

    test_metrics = print_metrics(
        name + " INTERNAL TEST RESULTS",
        test_labels,
        test_probabilities
    )

    print("\n" + "#" * 85)
    print(name, "- EXTERNAL UCI TEST")
    print("#" * 85)

    external_matrix = vectorizer.transform(external_texts)
    external_probabilities = model.predict_proba(external_matrix)

    external_metrics = print_metrics(
        name + " EXTERNAL RESULTS",
        external_labels,
        external_probabilities
    )

    return {
        "validation": validation_metrics,
        "test": test_metrics,
        "external": external_metrics
    }


def print_comparison(baseline, improved):

    print("\n" + "=" * 100)
    print("FINAL TEXT NORMALIZATION EXPERIMENT COMPARISON")
    print("=" * 100)

    print(
        f"{'Metric':25}"
        f"{'Baseline':20}"
        f"{'Improved':20}"
        f"{'Difference':20}"
    )

    print("-" * 100)

    for section in ["validation", "test", "external"]:

        print("\n" + section.upper())

        for metric in [
            "accuracy",
            "precision",
            "recall",
            "scam_f1",
            "legitimate_f1",
            "macro_f1"
        ]:

            old = baseline[section][metric] * 100
            new = improved[section][metric] * 100

            print(
                f"{metric:25}"
                f"{old:18.2f}%"
                f"{new:18.2f}%"
                f"{new - old:+18.2f} pp"
            )

        for metric in ["fp", "fn"]:

            old = baseline[section][metric]
            new = improved[section][metric]

            print(
                f"{metric.upper():25}"
                f"{old:20}"
                f"{new:20}"
                f"{new - old:+20}"
            )


def main():

    print("=" * 85)
    print("LINKSHIELD - TEXT NORMALIZATION EXPERIMENT")
    print("=" * 85)

    texts, labels = load_dataset()

    labels = np.asarray(labels, dtype=int)

    external_texts, external_labels = load_external_dataset()

    if len(external_texts) == 0:
        raise ValueError("External SMS dataset is empty.")

    train_indices, validation_indices, test_indices = (
        stratified_split(labels)
    )

    train_texts = [texts[i] for i in train_indices]
    train_labels = labels[train_indices]

    validation_texts = [texts[i] for i in validation_indices]
    validation_labels = labels[validation_indices]

    test_texts = [texts[i] for i in test_indices]
    test_labels = labels[test_indices]

    print("\nDATA SPLIT")
    print("-" * 85)
    print("Total internal records:", len(texts))
    print("Training records:", len(train_texts))
    print("Validation records:", len(validation_texts))
    print("Internal test records:", len(test_texts))
    print("External UCI records:", len(external_texts))
    print("Random seed:", RANDOM_SEED)
    print("Threshold:", THRESHOLD)

    baseline_vectorizer, baseline_model = train_experiment(
        "BASELINE EXPERIMENT",
        BaselineVectorizer,
        train_texts,
        train_labels
    )

    improved_vectorizer, improved_model = train_experiment(
        "IMPROVED NORMALIZATION EXPERIMENT",
        ImprovedVectorizer,
        train_texts,
        train_labels
    )

    baseline_results = evaluate_experiment(
        "BASELINE",
        baseline_vectorizer,
        baseline_model,
        validation_texts,
        validation_labels,
        test_texts,
        test_labels,
        external_texts,
        external_labels
    )

    improved_results = evaluate_experiment(
        "IMPROVED NORMALIZATION",
        improved_vectorizer,
        improved_model,
        validation_texts,
        validation_labels,
        test_texts,
        test_labels,
        external_texts,
        external_labels
    )

    print_comparison(
        baseline_results,
        improved_results
    )

    print("\n" + "=" * 85)
    print("EXPERIMENT COMPLETED")
    print("=" * 85)

    print("Production model modified: NO")
    print("Training dataset modified: NO")
    print("External dataset modified: NO")
    print("SQLite database modified: NO")
    print("Production model JSON overwritten: NO")


if __name__ == "__main__":
    main()
