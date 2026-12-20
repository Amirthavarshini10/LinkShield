
import re
from difflib import SequenceMatcher
from itertools import combinations

from ml.train_model import load_dataset
from ml.tune_class_weights import create_three_way_split


NEAR_DUPLICATE_THRESHOLD = 0.80
CANDIDATE_JACCARD_THRESHOLD = 0.60
MAX_DISPLAY = 30


def normalize_text(text):
    """Normalize text for exact duplicate detection."""

    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def token_jaccard(text1, text2):
    """Calculate word-set Jaccard similarity."""

    words1 = set(normalize_text(text1).split())
    words2 = set(normalize_text(text2).split())

    if not words1 or not words2:
        return 0.0

    intersection = len(words1 & words2)
    union = len(words1 | words2)

    return intersection / union


def sequence_similarity(text1, text2):
    """Calculate normalized character sequence similarity."""

    normalized1 = normalize_text(text1)
    normalized2 = normalize_text(text2)

    if not normalized1 or not normalized2:
        return 0.0

    return SequenceMatcher(
        None,
        normalized1,
        normalized2,
        autojunk=False
    ).ratio()


def inspect_split_pairs(
    first_name,
    first_texts,
    first_labels,
    second_name,
    second_texts,
    second_labels
):
    """Inspect every pair across two different dataset splits."""

    exact_matches = []
    near_matches = []

    for i, text1 in enumerate(first_texts):

        normalized1 = normalize_text(text1)

        if not normalized1:
            continue

        for j, text2 in enumerate(second_texts):

            normalized2 = normalize_text(text2)

            if not normalized2:
                continue

            label1 = int(first_labels[i])
            label2 = int(second_labels[j])

            # Exact normalized duplicate
            if normalized1 == normalized2:

                exact_matches.append({
                    "first_split": first_name,
                    "first_index": i,
                    "second_split": second_name,
                    "second_index": j,
                    "label1": label1,
                    "label2": label2,
                    "text1": text1,
                    "text2": text2
                })

                continue

            # Use Jaccard similarity to identify candidates.
            jaccard = token_jaccard(text1, text2)

            if jaccard < CANDIDATE_JACCARD_THRESHOLD:
                continue

            similarity = sequence_similarity(text1, text2)

            if similarity >= NEAR_DUPLICATE_THRESHOLD:

                near_matches.append({
                    "first_split": first_name,
                    "first_index": i,
                    "second_split": second_name,
                    "second_index": j,
                    "label1": label1,
                    "label2": label2,
                    "jaccard": jaccard,
                    "similarity": similarity,
                    "text1": text1,
                    "text2": text2
                })

    return exact_matches, near_matches


def display_exact_matches(matches):

    print("\nEXACT NORMALIZED DUPLICATES")
    print("-" * 75)

    print("Total matching pairs:", len(matches))

    conflicts = [
        item for item in matches
        if item["label1"] != item["label2"]
    ]

    print("Conflicting-label pairs:", len(conflicts))

    for item in matches[:MAX_DISPLAY]:

        print("\nFirst split:", item["first_split"])
        print("Second split:", item["second_split"])
        print("First label:", item["label1"])
        print("Second label:", item["label2"])
        print("Message:", item["text1"])

        if item["label1"] != item["label2"]:
            print("WARNING: LABEL CONFLICT")

    if len(matches) > MAX_DISPLAY:
        print(
            f"\nOnly first {MAX_DISPLAY} pairs displayed."
        )


def display_near_matches(matches):

    print("\nNEAR-DUPLICATE CANDIDATES")
    print("-" * 75)

    print("Total candidate pairs:", len(matches))

    conflicts = [
        item for item in matches
        if item["label1"] != item["label2"]
    ]

    print("Conflicting-label candidates:", len(conflicts))

    matches.sort(
        key=lambda item: item["similarity"],
        reverse=True
    )

    for item in matches[:MAX_DISPLAY]:

        print("\nSimilarity:", round(item["similarity"], 4))
        print("Jaccard:", round(item["jaccard"], 4))

        print(
            f"Splits: {item['first_split']} "
            f"vs {item['second_split']}"
        )

        print(
            f"Labels: {item['label1']} "
            f"vs {item['label2']}"
        )

        print("Message 1:", item["text1"])
        print("Message 2:", item["text2"])

        if item["label1"] != item["label2"]:
            print("WARNING: POSSIBLE LABEL CONFLICT")

    if len(matches) > MAX_DISPLAY:
        print(
            f"\nOnly first {MAX_DISPLAY} candidates displayed."
        )


def main():

    print("=" * 75)
    print("LINKSHIELD DATASET SPLIT-LEAKAGE AUDIT")
    print("=" * 75)

    texts, labels = load_dataset()

    (
        (train_texts, y_train),
        (validation_texts, y_validation),
        (test_texts, y_test)
    ) = create_three_way_split(texts, labels)

    print("\nDATASET SPLIT")
    print("-" * 75)

    print("Training samples:", len(train_texts))
    print("Validation samples:", len(validation_texts))
    print("Test samples:", len(test_texts))
    print("Total samples:", len(texts))

    # Check whether the split sizes account for all records.
    total_split_records = (
        len(train_texts)
        + len(validation_texts)
        + len(test_texts)
    )

    print("Split count matches dataset:", total_split_records == len(texts))

    splits = [
        ("TRAIN", train_texts, y_train),
        ("VALIDATION", validation_texts, y_validation),
        ("TEST", test_texts, y_test)
    ]

    print("\nCLASS DISTRIBUTION")
    print("-" * 75)

    for name, split_texts, split_labels in splits:

        scam_count = sum(
            1 for label in split_labels
            if int(label) == 1
        )

        legitimate_count = sum(
            1 for label in split_labels
            if int(label) == 0
        )

        print(f"\n{name}")
        print("Scam:", scam_count)
        print("Legitimate:", legitimate_count)

    print("\n" + "=" * 75)
    print("CHECKING CROSS-SPLIT DUPLICATES")
    print("=" * 75)

    split_pairs = [
        (
            "TRAIN",
            train_texts,
            y_train,
            "VALIDATION",
            validation_texts,
            y_validation
        ),
        (
            "TRAIN",
            train_texts,
            y_train,
            "TEST",
            test_texts,
            y_test
        ),
        (
            "VALIDATION",
            validation_texts,
            y_validation,
            "TEST",
            test_texts,
            y_test
        )
    ]

    all_exact = []
    all_near = []

    for (
        first_name,
        first_texts,
        first_labels,
        second_name,
        second_texts,
        second_labels
    ) in split_pairs:

        print(
            f"\nComparing {first_name} vs {second_name}..."
        )

        exact, near = inspect_split_pairs(
            first_name,
            first_texts,
            first_labels,
            second_name,
            second_texts,
            second_labels
        )

        print("Exact matches:", len(exact))
        print("Near-duplicate candidates:", len(near))

        all_exact.extend(exact)
        all_near.extend(near)

    display_exact_matches(all_exact)
    display_near_matches(all_near)

    print("\n" + "=" * 75)
    print("AUDIT SUMMARY")
    print("=" * 75)

    exact_conflicts = sum(
        1 for item in all_exact
        if item["label1"] != item["label2"]
    )

    near_conflicts = sum(
        1 for item in all_near
        if item["label1"] != item["label2"]
    )

    print("Exact cross-split matches:", len(all_exact))
    print("Near-duplicate candidates:", len(all_near))
    print("Exact duplicate label conflicts:", exact_conflicts)
    print("Near-duplicate label conflicts:", near_conflicts)

    print("\nSimilarity threshold:", NEAR_DUPLICATE_THRESHOLD)
    print("Candidate Jaccard threshold:", CANDIDATE_JACCARD_THRESHOLD)

    print("\nIMPORTANT:")
    print(
        "Near-duplicate results are heuristic candidates, "
        "not proof of semantic duplication."
    )
    print(
        "No records were removed, changed, or added."
    )
    print(
        "No model or database files were modified."
    )

    print("\nAUDIT COMPLETED.")
    print("=" * 75)


if __name__ == "__main__":
    main()
