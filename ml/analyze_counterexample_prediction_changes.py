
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


# Synthetic experimental examples from the previous experiment.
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
        raise ValueError("External dataset is empty.")

    return messages, np.asarray(labels, dtype=int)


def stratified_split(labels):

    rng = np.random.default_rng(RANDOM_SEED)

    train_indices = []

    for class_label in np.unique(labels):

        indices = np.where(labels == class_label)[0].copy()

        rng.shuffle(indices)

        train_end = int(len(indices) * 0.70)

        train_indices.extend(indices[:train_end])

    return np.asarray(train_indices, dtype=int)


def train_experiment_models():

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

    print("Original training messages:", len(train_texts))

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


def get_probabilities(vectorizer, model, messages):

    X = vectorizer.transform(messages)

    probabilities = np.asarray(
        model.predict_proba(X)
    ).reshape(-1)

    return probabilities


def print_examples(title, indices, messages, actual, old_prob, new_prob,
                   limit=20):

    print("\n" + "=" * 100)
    print(title)
    print("=" * 100)

    if len(indices) == 0:
        print("No messages in this category.")
        return

    for position, index in enumerate(indices[:limit], start=1):

        actual_label = (
            "SCAM" if actual[index] == 1 else "LEGITIMATE"
        )

        print(f"\n{position}. Actual: {actual_label}")
        print("Message:", messages[index])

        print(
            f"Baseline probability:     {old_prob[index] * 100:.2f}%"
        )

        print(
            f"Counterexample probability: {new_prob[index] * 100:.2f}%"
        )


def main():

    print("=" * 100)
    print("LINKSHIELD - COUNTEREXAMPLE PREDICTION CHANGE ANALYSIS")
    print("=" * 100)

    messages, actual = load_external_dataset()

    (
        baseline_vectorizer,
        baseline_model,
        augmented_vectorizer,
        augmented_model
    ) = train_experiment_models()

    old_prob = get_probabilities(
        baseline_vectorizer,
        baseline_model,
        messages
    )

    new_prob = get_probabilities(
        augmented_vectorizer,
        augmented_model,
        messages
    )

    old_pred = (old_prob >= THRESHOLD).astype(int)
    new_pred = (new_prob >= THRESHOLD).astype(int)

    # Legitimate messages incorrectly flagged before,
    # correctly classified after augmentation.
    fp_to_tn = np.where(
        (actual == 0)
        & (old_pred == 1)
        & (new_pred == 0)
    )[0]

    # Legitimate messages correctly classified before,
    # incorrectly flagged after augmentation.
    tn_to_fp = np.where(
        (actual == 0)
        & (old_pred == 0)
        & (new_pred == 1)
    )[0]

    # Scam messages correctly detected before,
    # missed after augmentation.
    tp_to_fn = np.where(
        (actual == 1)
        & (old_pred == 1)
        & (new_pred == 0)
    )[0]

    # Scam messages missed before,
    # detected after augmentation.
    fn_to_tp = np.where(
        (actual == 1)
        & (old_pred == 0)
        & (new_pred == 1)
    )[0]

    unchanged = np.where(old_pred == new_pred)[0]

    print("\nPREDICTION CHANGE SUMMARY")
    print("-" * 100)

    print("Total external messages:", len(messages))
    print("Unchanged predictions:", len(unchanged))

    print("\nLEGITIMATE MESSAGE CHANGES")
    print("False Positive -> True Negative:", len(fp_to_tn))
    print("True Negative -> False Positive:", len(tn_to_fp))

    print("\nSCAM MESSAGE CHANGES")
    print("True Positive -> False Negative:", len(tp_to_fn))
    print("False Negative -> True Positive:", len(fn_to_tp))

    print("\nPROBABILITY MOVEMENT")
    print("-" * 100)

    print(
        "Average baseline probability:",
        f"{old_prob.mean() * 100:.2f}%"
    )

    print(
        "Average counterexample probability:",
        f"{new_prob.mean() * 100:.2f}%"
    )

    print(
        "Average probability change:",
        f"{(new_prob - old_prob).mean() * 100:+.2f} percentage points"
    )

    print_examples(
        "FALSE POSITIVE -> TRUE NEGATIVE",
        fp_to_tn,
        messages,
        actual,
        old_prob,
        new_prob
    )

    print_examples(
        "TRUE NEGATIVE -> FALSE POSITIVE",
        tn_to_fp,
        messages,
        actual,
        old_prob,
        new_prob
    )

    print_examples(
        "TRUE POSITIVE -> FALSE NEGATIVE",
        tp_to_fn,
        messages,
        actual,
        old_prob,
        new_prob
    )

    print_examples(
        "FALSE NEGATIVE -> TRUE POSITIVE",
        fn_to_tp,
        messages,
        actual,
        old_prob,
        new_prob
    )

    print("\n" + "=" * 100)
    print("ANALYSIS COMPLETED")
    print("=" * 100)

    print("Production model modified: NO")
    print("Training dataset modified: NO")
    print("External dataset modified: NO")
    print("SQLite database modified: NO")


if __name__ == "__main__":
    main()
