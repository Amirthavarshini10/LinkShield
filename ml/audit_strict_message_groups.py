
import re
import math
from collections import Counter
from difflib import SequenceMatcher

from ml.train_model import load_dataset


# Similarity settings
WEIGHTED_JACCARD_THRESHOLD = 0.55
SEQUENCE_THRESHOLD = 0.82
MIN_SHARED_INFORMATIVE_WORDS = 2

MAX_GROUPS_TO_DISPLAY = 30
MAX_MESSAGES_PER_GROUP = 8


STOP_WORDS = {
    "a", "an", "the", "and", "or", "but",
    "is", "are", "was", "were", "be", "been",
    "being", "has", "have", "had", "do", "does",
    "did", "will", "would", "shall", "should",
    "can", "could", "may", "might", "must",
    "your", "you", "yours", "our", "ours",
    "their", "they", "them", "his", "her",
    "its", "this", "that", "these", "those",
    "to", "of", "in", "on", "at", "by",
    "for", "from", "with", "as", "into",
    "through", "about", "after", "before",
    "during", "between", "within", "without",
    "it", "we", "he", "she", "i", "me",
    "my", "not", "no", "yes", "if", "then",
    "than", "so", "such", "very", "also",
    "now", "here", "there"
}


def normalize_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def informative_tokens(text):
    tokens = normalize_text(text).split()

    return {
        token
        for token in tokens
        if len(token) >= 3 and token not in STOP_WORDS
    }


def calculate_document_frequencies(texts):
    frequencies = Counter()

    for text in texts:
        frequencies.update(informative_tokens(text))

    return frequencies


def calculate_idf(frequencies, total_documents):
    return {
        word: math.log(
            (total_documents + 1) / (frequency + 1)
        ) + 1
        for word, frequency in frequencies.items()
    }


def weighted_jaccard(first_tokens, second_tokens, idf):

    intersection = first_tokens & second_tokens
    union = first_tokens | second_tokens

    if not union:
        return 0.0

    intersection_weight = sum(
        idf.get(word, 1.0)
        for word in intersection
    )

    union_weight = sum(
        idf.get(word, 1.0)
        for word in union
    )

    if union_weight == 0:
        return 0.0

    return intersection_weight / union_weight


def sequence_similarity(first, second):

    if not first or not second:
        return 0.0

    return SequenceMatcher(
        None,
        first,
        second,
        autojunk=False
    ).ratio()


def compare_messages(
    first_text,
    second_text,
    first_tokens,
    second_tokens,
    idf
):

    shared_words = first_tokens & second_tokens

    if len(shared_words) < MIN_SHARED_INFORMATIVE_WORDS:
        return False, 0.0, 0.0

    jaccard = weighted_jaccard(
        first_tokens,
        second_tokens,
        idf
    )

    if jaccard < WEIGHTED_JACCARD_THRESHOLD:
        return False, jaccard, 0.0

    sequence = sequence_similarity(
        normalize_text(first_text),
        normalize_text(second_text)
    )

    is_similar = (
        sequence >= SEQUENCE_THRESHOLD
    )

    return is_similar, jaccard, sequence


def main():

    print("=" * 75)
    print("LINKSHIELD STRICT MESSAGE GROUP AUDIT")
    print("=" * 75)

    texts, labels = load_dataset()

    total = len(texts)

    print("\nDATASET SUMMARY")
    print("-" * 75)

    print("Total messages:", total)
    print(
        "Scam messages:",
        sum(int(label) == 1 for label in labels)
    )
    print(
        "Legitimate messages:",
        sum(int(label) == 0 for label in labels)
    )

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

    print("\nSIMILARITY SETTINGS")
    print("-" * 75)

    print(
        "Weighted Jaccard threshold:",
        WEIGHTED_JACCARD_THRESHOLD
    )
    print(
        "Sequence similarity threshold:",
        SEQUENCE_THRESHOLD
    )
    print(
        "Minimum shared informative words:",
        MIN_SHARED_INFORMATIVE_WORDS
    )

    # Greedy complete-link grouping:
    # A message joins a group only if it is similar
    # to every existing member of that group.
    groups = []

    exact_groups = {}
    candidate_comparisons = 0
    similarity_links = 0

    print("\nBUILDING STRICT GROUPS")
    print("-" * 75)

    # First collect exact normalized matches.
    for index, value in enumerate(normalized):

        if not value:
            continue

        exact_groups.setdefault(value, []).append(index)

    assigned = set()

    for indices in exact_groups.values():

        if len(indices) > 1:

            groups.append(indices)
            assigned.update(indices)

    # Process remaining messages.
    for index in range(total):

        if index in assigned or not normalized[index]:
            continue

        best_group = None
        best_score = -1.0

        for group in groups:

            scores = []
            valid_group = True

            for member in group:

                candidate_comparisons += 1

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
            similarity_links += 1

        if (index + 1) % 500 == 0:
            print(
                f"Processed {index + 1}/{total} messages..."
            )

    # Final statistics.
    multi_groups = [
        group for group in groups
        if len(group) > 1
    ]

    single_groups = [
        group for group in groups
        if len(group) == 1
    ]

    multi_groups.sort(
        key=lambda group: len(group),
        reverse=True
    )

    grouped_records = sum(
        len(group)
        for group in multi_groups
    )

    print("\n" + "=" * 75)
    print("STRICT GROUPING SUMMARY")
    print("=" * 75)

    print("Total messages:", total)
    print("Total groups:", len(groups))
    print("Multi-message groups:", len(multi_groups))
    print("Singleton groups:", len(single_groups))
    print("Messages in multi-message groups:", grouped_records)
    print("Exact normalized duplicate groups:", sum(
        len(indices) > 1
        for indices in exact_groups.values()
    ))
    print("Similarity comparisons:", candidate_comparisons)
    print("Messages added through similarity:", similarity_links)

    print("\nCLASS-WISE GROUP DISTRIBUTION")
    print("-" * 75)

    for label, name in [(1, "SCAM"), (0, "LEGITIMATE")]:

        class_groups = [
            group for group in groups
            if all(int(labels[i]) == label for i in group)
        ]

        class_multi = [
            group for group in class_groups
            if len(group) > 1
        ]

        class_single = [
            group for group in class_groups
            if len(group) == 1
        ]

        class_records = sum(
            len(group) for group in class_groups
        )

        grouped_records = sum(
            len(group) for group in class_multi
        )

        print(f"\n{name}")
        print("Total records:", class_records)
        print("Total groups:", len(class_groups))
        print("Multi-message groups:", len(class_multi))
        print("Singleton groups:", len(class_single))
        print("Records in multi-message groups:", grouped_records)
        print(
            "Records in singleton groups:",
            len(class_single)
        )


    # Group-size distribution.
    print("\nGROUP SIZE DISTRIBUTION")
    print("-" * 75)

    distribution = Counter(
        len(group) for group in groups
    )

    for size in sorted(distribution):

        print(
            f"Size {size}: {distribution[size]} groups"
        )

    # Check labels.
    print("\nLABEL CONSISTENCY")
    print("-" * 75)

    conflicting_groups = []

    for group in multi_groups:

        group_labels = {
            int(labels[index])
            for index in group
        }

        if len(group_labels) > 1:
            conflicting_groups.append(group)

    print(
        "Groups with mixed labels:",
        len(conflicting_groups)
    )

    print(
        "Groups with consistent labels:",
        len(multi_groups) - len(conflicting_groups)
    )

    # Show largest groups.
    print("\nLARGEST STRICT SIMILARITY GROUPS")
    print("-" * 75)

    for number, group in enumerate(
        multi_groups[:MAX_GROUPS_TO_DISPLAY],
        start=1
    ):

        scam_count = sum(
            int(labels[index]) == 1
            for index in group
        )

        legitimate_count = len(group) - scam_count

        print(f"\nGROUP {number}")
        print("Size:", len(group))
        print("Scam:", scam_count)
        print("Legitimate:", legitimate_count)

        if scam_count and legitimate_count:
            print("WARNING: Mixed labels")

        for index in group[:MAX_MESSAGES_PER_GROUP]:

            print(
                f"  [{index}] "
                f"Label={int(labels[index])}: "
                f"{texts[index]}"
            )

        if len(group) > MAX_MESSAGES_PER_GROUP:
            print(
                "...",
                len(group) - MAX_MESSAGES_PER_GROUP,
                "more messages"
            )

    print("\n" + "=" * 75)
    print("STRICT AUDIT COMPLETED")
    print("=" * 75)

    print("Dataset modified: NO")
    print("Model modified: NO")
    print("Database modified: NO")
    print("New train/test split created: NO")

    print(
        "\nNote: This is a conservative, order-dependent "
        "complete-link grouping audit."
    )


if __name__ == "__main__":
    main()
