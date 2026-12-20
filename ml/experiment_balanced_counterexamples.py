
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


# These are manually authored synthetic examples.
# They are experimental training examples, not real-world reports.
LEGITIMATE_COUNTEREXAMPLES = [
    "I will send the payment receipt after completing the purchase.",
    "Please send the amount to the official college account.",
    "I will pay the registration fee at the college office.",
    "Your salary will be sent to your registered bank account.",
    "You can pay the electricity bill through the official website.",
    "I will send you the delivery confirmation shortly.",
    "Please send the document after you get it signed.",
    "The bank will send a message after the transaction is completed.",
    "I will get the payment confirmation from the cashier.",
    "You can send the money to your family member.",
    "The refund will be sent to your original payment method.",
    "Please pay the examination fee before the announced deadline.",
    "I will send the account statement tomorrow.",
    "You will get an official receipt after making the payment.",
    "The delivery executive will send an update before arrival.",
    "I will get the details and send them to you.",
    "The college will send the scholarship payment information.",
    "Please send your assignment before the final submission date.",
    "The service charge will be shown on the official invoice.",
    "You can pay the bill at the authorised service centre.",
    "I will send the bank transfer confirmation to the office.",
    "Your application will get an update after verification.",
    "The department will send the internship schedule tomorrow.",
    "Please send the correct account number to the finance office.",
    "I will pay for the tickets when we reach the counter.",
    "The company will send your salary slip by email.",
    "You will get a confirmation after the booking is complete.",
    "I can send the payment details once I reach home.",
    "Please send the receipt to the accounts department.",
    "The bank will process the payment after normal verification."
]


SCAM_COUNTEREXAMPLES = [
    "Pay a small processing fee to receive your guaranteed reward.",
    "Send your OTP immediately to unlock your blocked bank account.",
    "You will get a cash prize after paying the verification charge.",
    "Send your banking password to claim the account reward.",
    "Pay the registration fee through this unofficial reward link.",
    "Your account will be blocked unless you send your PIN.",
    "Send your card details to receive the promised cash bonus.",
    "Pay now to get your guaranteed lottery winnings.",
    "You must send your OTP to complete this fake account verification.",
    "Get your free prize by paying the delivery charge immediately.",
    "Send your bank details through this suspicious verification link.",
    "Pay an advance fee to receive your guaranteed job offer.",
    "You will receive a reward after sharing your account password.",
    "Send the payment to this unverified account to claim your prize.",
    "Pay the security fee immediately or your account will be suspended.",
    "Get your loan approved by sending your OTP and bank PIN.",
    "Send your card number to receive the free shopping voucher.",
    "Pay the activation fee to unlock your reward immediately.",
    "You have won a prize and must send your details to claim it.",
    "Send your password to verify your account and receive the refund.",
    "Pay the processing charge to release your fake lottery reward.",
    "Get a guaranteed internship by sending an advance registration fee.",
    "Send your UPI PIN to receive the promised refund.",
    "Your bank account will be suspended unless you pay this fee.",
    "Pay immediately through this link to receive your cash reward.",
    "Send your personal details to claim the free gift.",
    "You will receive the prize after paying the urgent service fee.",
    "Send your OTP and account number to unlock your reward.",
    "Pay the courier fee through this link to receive your parcel.",
    "Get instant approval by sending your banking credentials."
]


class ExperimentVectorizer(TFIDFVectorizer):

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

    if not messages:
        raise ValueError("External SMS dataset is empty.")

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

        test_indices.extend(
            indices[validation_end:]
        )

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


def train_model(name, texts, labels):

    print("\n" + "=" * 85)
    print("TRAINING:", name)
    print("=" * 85)

    vectorizer = ExperimentVectorizer()

    X_train = vectorizer.fit_transform(texts)

    model = LogisticRegression(
        learning_rate=0.1,
        epochs=2000,
        regularization=0.01,
        class_weight="balanced"
    )

    model.fit(X_train, labels)

    print("Training messages:", len(texts))
    print("Vocabulary size:", len(vectorizer.vocabulary))
    print("Training completed.")

    return vectorizer, model


def evaluate_model(
    name,
    vectorizer,
    model,
    actual,
    messages
):

    X = vectorizer.transform(messages)

    probabilities = model.predict_proba(X)

    predictions = (
        probabilities >= THRESHOLD
    ).astype(int)

    metrics = calculate_metrics(
        actual,
        predictions
    )

    print("\n" + "=" * 85)
    print(name)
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


def print_comparison(baseline, augmented):

    print("\n" + "=" * 100)
    print("BALANCED COUNTEREXAMPLE EXPERIMENT COMPARISON")
    print("=" * 100)

    print(
        f"{'Metric':25}"
        f"{'Baseline':20}"
        f"{'Counterexample':20}"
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
            new = augmented[section][metric] * 100

            print(
                f"{metric:25}"
                f"{old:18.2f}%"
                f"{new:18.2f}%"
                f"{new - old:+18.2f} pp"
            )

        for metric in ["fp", "fn"]:

            old = baseline[section][metric]
            new = augmented[section][metric]

            print(
                f"{metric.upper():25}"
                f"{old:20}"
                f"{new:20}"
                f"{new - old:+20}"
            )


def main():

    print("=" * 85)
    print("LINKSHIELD - BALANCED COUNTEREXAMPLE EXPERIMENT")
    print("=" * 85)

    texts, raw_labels = load_dataset()

    labels = np.asarray(
        [
            1 if str(label).strip().lower()
            in {"1", "scam", "spam", "fraud"}
            else 0
            for label in raw_labels
        ],
        dtype=int
    )

    external_texts, external_labels = load_external_dataset()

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

    print("Original dataset:", len(texts))
    print("Training:", len(train_texts))
    print("Validation:", len(validation_texts))
    print("Internal test:", len(test_texts))
    print("External UCI:", len(external_texts))

    print("\nSYNTHETIC COUNTEREXAMPLES")
    print("-" * 85)

    print(
        "Legitimate counterexamples:",
        len(LEGITIMATE_COUNTEREXAMPLES)
    )

    print(
        "Scam counterexamples:",
        len(SCAM_COUNTEREXAMPLES)
    )

    baseline_vectorizer, baseline_model = train_model(
        "BASELINE MODEL",
        train_texts,
        train_labels
    )

    augmented_texts = (
        train_texts
        + LEGITIMATE_COUNTEREXAMPLES
        + SCAM_COUNTEREXAMPLES
    )

    augmented_labels = np.concatenate([
        train_labels,
        np.zeros(
            len(LEGITIMATE_COUNTEREXAMPLES),
            dtype=int
        ),
        np.ones(
            len(SCAM_COUNTEREXAMPLES),
            dtype=int
        )
    ])

    augmented_vectorizer, augmented_model = train_model(
        "BALANCED COUNTEREXAMPLE MODEL",
        augmented_texts,
        augmented_labels
    )

    baseline_results = {
        "validation": evaluate_model(
            "BASELINE - VALIDATION",
            baseline_vectorizer,
            baseline_model,
            validation_labels,
            validation_texts
        ),

        "test": evaluate_model(
            "BASELINE - INTERNAL TEST",
            baseline_vectorizer,
            baseline_model,
            test_labels,
            test_texts
        ),

        "external": evaluate_model(
            "BASELINE - EXTERNAL UCI TEST",
            baseline_vectorizer,
            baseline_model,
            external_labels,
            external_texts
        )
    }

    augmented_results = {
        "validation": evaluate_model(
            "COUNTEREXAMPLE - VALIDATION",
            augmented_vectorizer,
            augmented_model,
            validation_labels,
            validation_texts
        ),

        "test": evaluate_model(
            "COUNTEREXAMPLE - INTERNAL TEST",
            augmented_vectorizer,
            augmented_model,
            test_labels,
            test_texts
        ),

        "external": evaluate_model(
            "COUNTEREXAMPLE - EXTERNAL UCI TEST",
            augmented_vectorizer,
            augmented_model,
            external_labels,
            external_texts
        )
    }

    print_comparison(
        baseline_results,
        augmented_results
    )

    print("\n" + "=" * 85)
    print("EXPERIMENT COMPLETED")
    print("=" * 85)

    print("Synthetic examples used: YES")
    print("Synthetic examples saved to dataset: NO")
    print("Production model modified: NO")
    print("Training dataset modified: NO")
    print("External dataset modified: NO")
    print("SQLite database modified: NO")
    print("Production model JSON overwritten: NO")


if __name__ == "__main__":
    main()
