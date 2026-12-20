
import random
from collections import Counter

from ml.train_model import load_dataset, calculate_metrics
from ml.tfidf import TFIDFVectorizer
from ml.logistic_regression import LogisticRegression

from ml.audit_strict_message_groups import (
    normalize_text,
    informative_tokens,
    calculate_document_frequencies,
    calculate_idf,
    compare_messages
)


RANDOM_SEED = 42

SPLIT_RATIOS = {
    "train": 0.70,
    "validation": 0.15,
    "test": 0.15
}


def build_strict_groups(texts, labels):

    print("\nREBUILDING STRICT MESSAGE GROUPS")
    print("-" * 75)

    total = len(texts)

    normalized = [
        normalize_text(text)
        for text in texts
    ]

    tokens = [
        informative_tokens(text)
        for text in texts
    ]

    frequencies = calculate_document_frequencies(texts)
    idf = calculate_idf(frequencies, total)

    groups = []
    exact_groups = {}
    assigned = set()

    # Identify exact normalized duplicates.
    for index, value in enumerate(normalized):

        if not value:
            continue

        exact_groups.setdefault(value, []).append(index)

    for indices in exact_groups.values():

        if len(indices) > 1:
            groups.append(indices)
            assigned.update(indices)

    # Reproduce the strict audit's complete-link grouping.
    for index in range(total):

        if index in assigned or not normalized[index]:
            continue

        best_group = None
        best_score = -1.0

        for group in groups:

            scores = []
            valid_group = True

            for member in group:

                similar, jaccard, sequence = compare_messages(
                    texts[index],
                    texts[member],
                    tokens[index],
                    tokens[member],
                    idf
                )

                if not similar:
                    valid_group = False
                    break

                scores.append(
                    (jaccard + sequence) / 2
                )

            if valid_group and scores:

                average_score = sum(scores) / len(scores)

                if average_score > best_score:
                    best_score = average_score
                    best_group = group

        if best_group is None:
            groups.append([index])
        else:
            best_group.append(index)

        if (index + 1) % 500 == 0:
            print(f"Processed {index + 1}/{total} messages")

    print("Total groups created:", len(groups))

    return groups


def allocate_groups(class_groups, random_generator):

    total_records = sum(
        len(group) for group in class_groups
    )

    targets = {
        name: total_records * ratio
        for name, ratio in SPLIT_RATIOS.items()
    }

    assigned_groups = {
        "train": [],
        "validation": [],
        "test": []
    }

    current_counts = {
        "train": 0,
        "validation": 0,
        "test": 0
    }

    shuffled_groups = class_groups.copy()
    random_generator.shuffle(shuffled_groups)

    # Allocate larger groups first to reduce imbalance.
    shuffled_groups.sort(
        key=lambda group: len(group),
        reverse=True
    )

    for group in shuffled_groups:

        group_size = len(group)

        best_split = None
        best_score = float("inf")

        for split_name in SPLIT_RATIOS:

            score = 0.0

            for name in SPLIT_RATIOS:

                projected_count = current_counts[name]

                if name == split_name:
                    projected_count += group_size

                target = max(targets[name], 1)

                score += (
                    (projected_count - targets[name]) / target
                ) ** 2

            if score < best_score:

                best_score = score
                best_split = split_name

        assigned_groups[best_split].append(group)

        current_counts[best_split] += group_size

    return assigned_groups


def create_group_aware_split(texts, labels, groups):

    random_generator = random.Random(RANDOM_SEED)

    split_indices = {
        "train": [],
        "validation": [],
        "test": []
    }

    split_group_counts = {
        "train": 0,
        "validation": 0,
        "test": 0
    }

    # Separate groups by their label.
    class_groups = {
        0: [],
        1: []
    }

    for group in groups:

        group_labels = {
            int(labels[index])
            for index in group
        }

        if len(group_labels) != 1:
            raise ValueError(
                "Mixed-label group detected. "
                "Inspect the grouping before evaluation."
            )

        label = next(iter(group_labels))
        class_groups[label].append(group)

    # Allocate each class separately.
    for label in [0, 1]:

        allocations = allocate_groups(
            class_groups[label],
            random_generator
        )

        for split_name, assigned_groups in allocations.items():

            for group in assigned_groups:

                split_indices[split_name].extend(group)

                split_group_counts[split_name] += 1

    # Shuffle records within each split.
    for indices in split_indices.values():
        random_generator.shuffle(indices)

    # Verify that every record appears exactly once.
    all_indices = (
        split_indices["train"]
        + split_indices["validation"]
        + split_indices["test"]
    )

    if len(all_indices) != len(texts):
        raise ValueError("Some records are missing from the splits.")

    if len(set(all_indices)) != len(texts):
        raise ValueError("Duplicate records found across splits.")

    # Verify no group crosses split boundaries.
    index_to_split = {}

    for split_name, indices in split_indices.items():

        for index in indices:
            index_to_split[index] = split_name

    for group in groups:

        group_splits = {
            index_to_split[index]
            for index in group
        }

        if len(group_splits) != 1:
            raise ValueError(
                "A similarity group was divided across splits."
            )

    def select(indices):

        return (
            [texts[index] for index in indices],
            [labels[index] for index in indices]
        )

    return (
        select(split_indices["train"]),
        select(split_indices["validation"]),
        select(split_indices["test"]),
        split_group_counts,
        split_indices
    )


def print_split_summary(name, texts, labels, group_count):

    counts = Counter(
        int(label) for label in labels
    )

    total = len(labels)

    print(f"\n{name.upper()}")
    print("-" * 75)
    print("Records:", total)
    print("Scam:", counts[1])
    print("Legitimate:", counts[0])
    print("Groups:", group_count)

    if total:
        print(
            "Scam percentage:",
            round(counts[1] / total * 100, 2),
            "%"
        )


def main():

    print("=" * 75)
    print("LINKSHIELD GROUP-AWARE FINAL TEST EVALUATION")
    print("=" * 75)

    texts, labels = load_dataset()

    labels = [
        int(label) for label in labels
    ]

    if len(texts) != len(labels):
        raise ValueError(
            "Text and label counts do not match."
        )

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

    print("\n" + "=" * 75)
    print("GROUP-AWARE DATA SPLIT")
    print("=" * 75)

    print_split_summary(
        "Training",
        train_texts,
        y_train,
        group_counts["train"]
    )

    print_split_summary(
        "Validation",
        validation_texts,
        y_validation,
        group_counts["validation"]
    )

    print_split_summary(
        "Untouched Test",
        test_texts,
        y_test,
        group_counts["test"]
    )

    print("\nSPLIT VALIDATION")
    print("-" * 75)

    print("Total records:", len(texts))
    print(
        "Records distributed:",
        sum(len(indices) for indices in split_indices.values())
    )
    print("Groups divided across splits: 0")
    print("Duplicate record assignments: 0")

    # Train using only training data.
    print("\n" + "=" * 75)
    print("MODEL TRAINING")
    print("=" * 75)

    vectorizer = TFIDFVectorizer()

    X_train = vectorizer.fit_transform(train_texts)
    X_test = vectorizer.transform(test_texts)

    print("Training features:", X_train.shape[1])
    print("Training samples:", len(train_texts))
    print("Test samples:", len(test_texts))

    model = LogisticRegression(
        learning_rate=0.1,
        epochs=2000,
        regularization=0.01,
        class_weight="balanced"
    )

    model.fit(X_train, y_train)

    # Evaluate once on untouched test data.
    predictions = model.predict(X_test)

    metrics = calculate_metrics(
        y_test,
        predictions
    )

    print("\n" + "=" * 75)
    print("GROUP-AWARE FINAL TEST RESULTS")
    print("=" * 75)

    for key, value in metrics.items():
        print(f"{key}: {value}")

    # False-positive analysis.
    false_positives = []
    false_negatives = []

    for index, (actual, predicted) in enumerate(
        zip(y_test, predictions)
    ):

        if int(actual) == 0 and int(predicted) == 1:
            false_positives.append(test_texts[index])

        elif int(actual) == 1 and int(predicted) == 0:
            false_negatives.append(test_texts[index])

    print("\nERROR ANALYSIS")
    print("-" * 75)

    print("False positives:", len(false_positives))
    print("False negatives:", len(false_negatives))

    for number, message in enumerate(
        false_positives,
        start=1
    ):

        print(f"\nFALSE POSITIVE {number}:")
        print(message)

    for number, message in enumerate(
        false_negatives,
        start=1
    ):

        print(f"\nFALSE NEGATIVE {number}:")
        print(message)

    print("\n" + "=" * 75)
    print("GROUP-AWARE EVALUATION COMPLETED")
    print("=" * 75)

    print("Model configuration: Balanced")
    print("Threshold: 0.50")
    print("Validation data used for model selection: NO")
    print("Test data used for training: NO")
    print("Dataset modified: NO")
    print("Production model modified: NO")
    print("Database modified: NO")


if __name__ == "__main__":
    main()
