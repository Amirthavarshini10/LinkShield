
import numpy as np
from collections import Counter, defaultdict

from ml.train_model import load_dataset
from ml.tfidf import TFIDFVectorizer
from ml.text_preprocessing import preprocess_text

from ml.train_group_aware_model import (
    create_group_aware_split,
    extract_split_data,
    create_model
)


TOP_FEATURES = 30


def main():

    print("=" * 75)
    print("LINKSHIELD FEATURE QUALITY AUDIT")
    print("=" * 75)

    texts, labels = load_dataset()

    split_indices, _, _, _ = create_group_aware_split(
        texts, labels
    )

    X_train, y_train = extract_split_data(
        texts, labels, split_indices["TRAIN"]
    )

    X_validation, y_validation = extract_split_data(
        texts, labels, split_indices["VALIDATION"]
    )

    print("\nPREPROCESSING CHECK")
    print("-" * 75)

    sample = (
        "URGENT! Your bank account is blocked. "
        "Verify at https://example.com immediately."
    )

    print("Original:", sample)
    print("Processed:", preprocess_text(sample))

    # Fit vectorizer only on training messages.
    vectorizer = TFIDFVectorizer()

    X_train_vectors = vectorizer.fit_transform(X_train)
    X_validation_vectors = vectorizer.transform(X_validation)

    model = create_model()
    model.fit(X_train_vectors, y_train)

    predictions = model.predict(X_validation_vectors)

    print("\nVALIDATION CHECK")
    print("-" * 75)

    print("Validation samples:", len(y_validation))
    print(
        "Correct predictions:",
        int(np.sum(predictions == np.asarray(y_validation)))
    )

    # Count unigram occurrences in each class.
    scam_frequency = Counter()
    legitimate_frequency = Counter()

    scam_document_frequency = Counter()
    legitimate_document_frequency = Counter()

    for message, label in zip(X_train, y_train):

        tokens = preprocess_text(message).split()

        if label == 1:
            scam_frequency.update(tokens)
            scam_document_frequency.update(set(tokens))
        else:
            legitimate_frequency.update(tokens)
            legitimate_document_frequency.update(set(tokens))

    total_scam = y_train.count(1)
    total_legitimate = y_train.count(0)

    print("\nCLASS DISTRIBUTION")
    print("-" * 75)
    print("Training scam messages:", total_scam)
    print("Training legitimate messages:", total_legitimate)

    print("\nMOST FREQUENT SCAM WORDS")
    print("-" * 75)

    for word, count in scam_frequency.most_common(TOP_FEATURES):

        scam_docs = scam_document_frequency[word]
        legitimate_docs = legitimate_document_frequency[word]

        print(
            f"{word:25} "
            f"tokens={count:5} "
            f"scam_docs={scam_docs:4} "
            f"legitimate_docs={legitimate_docs:4}"
        )

    print("\nMOST FREQUENT LEGITIMATE WORDS")
    print("-" * 75)

    for word, count in legitimate_frequency.most_common(TOP_FEATURES):

        scam_docs = scam_document_frequency[word]
        legitimate_docs = legitimate_document_frequency[word]

        print(
            f"{word:25} "
            f"tokens={count:5} "
            f"scam_docs={scam_docs:4} "
            f"legitimate_docs={legitimate_docs:4}"
        )

    # Compare feature presence across both classes.
    print("\nFEATURE CLASS DISTRIBUTION")
    print("-" * 75)

    selected_words = [
        "a", "to", "the", "pay", "fee", "send",
        "otp", "account", "password", "official",
        "please", "bank", "immediately", "link",
        "verify", "receive", "card"
    ]

    print(
        f"{'Feature':20}"
        f"{'Scam docs':>12}"
        f"{'Legit docs':>13}"
        f"{'Scam rate':>12}"
        f"{'Legit rate':>13}"
    )

    for word in selected_words:

        scam_docs = scam_document_frequency[word]
        legitimate_docs = legitimate_document_frequency[word]

        scam_rate = scam_docs / max(total_scam, 1)
        legitimate_rate = (
            legitimate_docs / max(total_legitimate, 1)
        )

        print(
            f"{word:20}"
            f"{scam_docs:12}"
            f"{legitimate_docs:13}"
            f"{scam_rate:12.4f}"
            f"{legitimate_rate:13.4f}"
        )

    # Inspect actual model coefficients.
    print("\nSTRONGEST MODEL FEATURES")
    print("-" * 75)

    weights = np.asarray(model.weights).reshape(-1)

    feature_names = [None] * len(vectorizer.vocabulary)

    for word, index in vectorizer.vocabulary.items():
        feature_names[int(index)] = word

    positive_indices = np.argsort(weights)[-TOP_FEATURES:][::-1]
    negative_indices = np.argsort(weights)[:TOP_FEATURES]

    print("\nScam-associated features")

    for index in positive_indices:

        word = feature_names[index]

        if word is not None:

            print(
                f"{word:30}"
                f"weight={weights[index]:+.5f} "
                f"scam_docs={scam_document_frequency[word]} "
                f"legit_docs={legitimate_document_frequency[word]}"
            )

    print("\nLegitimate-associated features")

    for index in negative_indices:

        word = feature_names[index]

        if word is not None:

            print(
                f"{word:30}"
                f"weight={weights[index]:+.5f} "
                f"scam_docs={scam_document_frequency[word]} "
                f"legit_docs={legitimate_document_frequency[word]}"
            )

    # Correctly compare vocabulary using actual preprocessing.
    training_vocabulary = set(vectorizer.vocabulary)

    validation_features = Counter()

    for message in X_validation:
        validation_features.update(
            set(vectorizer._generate_features(message))
        )

    unseen_features = (
        set(validation_features) - training_vocabulary
    )

    print("\nVOCABULARY GENERALIZATION")
    print("-" * 75)

    print("Training vocabulary:", len(training_vocabulary))
    print("Distinct validation features:", len(validation_features))
    print("Validation-only features:", len(unseen_features))

    print(
        "Validation-only feature percentage:",
        round(
            len(unseen_features) /
            max(len(validation_features), 1) * 100,
            2
        ),
        "%"
    )

    print(
        "Examples:",
        sorted(unseen_features)[:30]
    )

    print("\nDATA SAFETY")
    print("-" * 75)
    print("Dataset modified: NO")
    print("Model modified: NO")
    print("Database modified: NO")
    print("Test data used: NO")
    print("Files created: NO")

    print("\nFEATURE AUDIT COMPLETED")
    print("=" * 75)


if __name__ == "__main__":
    main()
