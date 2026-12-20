
import csv
from pathlib import Path

import numpy as np


BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "category_training_dataset.csv"

TEST_SIZE = 0.20
RANDOM_SEED = 42


def load_dataset():

    with DATASET_PATH.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        sample = file.read(4096)
        file.seek(0)

        delimiter = (
            "\t"
            if sample.splitlines()[0].count("\t")
            > sample.splitlines()[0].count(",")
            else ","
        )

        reader = csv.DictReader(file, delimiter=delimiter)

        columns = [
            name.strip()
            for name in reader.fieldnames
        ]

        categories = columns[3:]

        texts = []
        labels = []

        for row in reader:

            texts.append((row["text"] or "").strip())

            labels.append([
                int((row[category] or "0").strip())
                for category in categories
            ])

    return (
        np.asarray(texts, dtype=object),
        np.asarray(labels, dtype=int),
        categories
    )



def create_balanced_split(Y):

    rng = np.random.default_rng(RANDOM_SEED)

    total_samples = len(Y)
    total_categories = Y.shape[1]

    test_count = round(total_samples * TEST_SIZE)

    category_support = Y.sum(axis=0)

    # Categories with only one example must remain in training.
    singleton_categories = np.where(
        category_support == 1
    )[0]

    protected_indices = set()

    for category_index in singleton_categories:

        samples = np.where(Y[:, category_index] == 1)[0]

        protected_indices.update(
            int(index) for index in samples
        )

    # Target test coverage for categories with at least
    # two positive examples.
    target_test = np.array([
        min(
            support - 1,
            max(1, round(support * TEST_SIZE))
        )
        if support >= 2 else 0
        for support in category_support
    ])

    test_indices = []

    test_category_counts = np.zeros(
        total_categories,
        dtype=int
    )

    # Protected singleton records cannot enter testing.
    remaining = (
        set(range(total_samples)) - protected_indices
    )

    while len(test_indices) < test_count:

        remaining_indices = np.array(
            sorted(remaining),
            dtype=int
        )

        if len(remaining_indices) == 0:
            break

        remaining_counts = Y[remaining_indices].sum(axis=0)

        deficits = target_test - test_category_counts

        eligible = np.where(
            (deficits > 0) & (remaining_counts > 0)
        )[0]

        if len(eligible) == 0:
            break

        rarest_count = min(
            remaining_counts[index]
            for index in eligible
        )

        rarest_categories = [
            index
            for index in eligible
            if remaining_counts[index] == rarest_count
        ]

        selected_category = int(
            rng.choice(rarest_categories)
        )

        candidates = remaining_indices[
            Y[remaining_indices, selected_category] == 1
        ]

        weights = (
            np.maximum(deficits, 0)
            / np.maximum(target_test, 1)
        )

        scores = Y[candidates] @ weights

        best_score = np.max(scores)

        best_candidates = candidates[
            np.isclose(scores, best_score)
        ]

        selected_sample = int(
            rng.choice(best_candidates)
        )

        test_indices.append(selected_sample)
        remaining.remove(selected_sample)

        test_category_counts += Y[selected_sample]

    # Fill remaining test slots without using protected records.
    if len(test_indices) < test_count:

        remaining_indices = np.array(
            sorted(remaining),
            dtype=int
        )

        extra_count = test_count - len(test_indices)

        extra_indices = rng.choice(
            remaining_indices,
            size=extra_count,
            replace=False
        )

        test_indices.extend(
            int(index) for index in extra_indices
        )

    test_indices = np.array(test_indices, dtype=int)

    train_indices = np.array(
        sorted(set(range(total_samples)) - set(test_indices)),
        dtype=int
    )

    return train_indices, test_indices


def main():

    X, Y, categories = load_dataset()

    train_indices, test_indices = create_balanced_split(Y)

    Y_train = Y[train_indices]
    Y_test = Y[test_indices]

    print("\n" + "=" * 75)
    print("       LINKSHIELD MULTI-LABEL SPLIT AUDIT")
    print("=" * 75)

    print("\nDATASET INFORMATION")
    print("-" * 75)

    print("Total messages:", len(X))
    print("Training messages:", len(train_indices))
    print("Testing messages:", len(test_indices))

    print("\nCATEGORY DISTRIBUTION")
    print("-" * 75)

    uncovered = []
    singleton = []

    print(
        f"{'CATEGORY':<43}"
        f"{'TOTAL':<9}"
        f"{'TRAIN':<9}"
        f"{'TEST':<9}"
        f"STATUS"
    )

    print("-" * 75)

    for index, category in enumerate(categories):

        total = int(Y[:, index].sum())
        train = int(Y_train[:, index].sum())
        test = int(Y_test[:, index].sum())

        if total == 1:
            status = "SINGLETON - NEED MORE DATA"
            singleton.append(category)

        elif test == 0:
            status = "NOT IN TEST"
            uncovered.append(category)

        else:
            status = "TEST COVERAGE OK"

        print(
            f"{category:<43}"
            f"{total:<9}"
            f"{train:<9}"
            f"{test:<9}"
            f"{status}"
        )

    print("\nSPLIT AUDIT SUMMARY")
    print("-" * 75)

    print(
        "Categories with test coverage:",
        sum(int(Y_test[:, i].sum() > 0) for i in range(len(categories)))
    )

    print("Categories missing from test:", len(uncovered))
    print("Categories with only one example:", len(singleton))

    if uncovered:
        print("\nCategories still missing test examples:")
        for category in uncovered:
            print("-", category)

    if singleton:
        print("\nSingleton categories requiring more data:")
        for category in singleton:
            print("-", category)

    print("\nNo model or dataset files were modified.")
    print("Split audit completed.")


if __name__ == "__main__":
    main()
