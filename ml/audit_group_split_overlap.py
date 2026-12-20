
import re
import math
import random
from collections import Counter
from difflib import SequenceMatcher

from ml.train_model import load_dataset


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

RANDOM_SEED = 42

WEIGHTED_JACCARD_THRESHOLD = 0.55
SEQUENCE_THRESHOLD = 0.82
MIN_SHARED_INFORMATIVE_WORDS = 2

MAX_GROUPS_TO_DISPLAY = 20
MAX_MESSAGES_PER_GROUP = 5

SPLIT_ORDER = ["TRAIN", "VALIDATION", "TEST"]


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


# ---------------------------------------------------------
# RECREATE THE EXISTING THREE-WAY SPLIT
# ---------------------------------------------------------

def create_three_way_split_indices(labels):
    """
    Reproduce create_three_way_split() from
    ml/tune_class_weights.py.

    Returns original dataset indices instead of
    copying only message text and labels.
    """

    rng = random.Random(RANDOM_SEED)

    class_indices = {0: [], 1: []}

    for index, label in enumerate(labels):
        class_indices[int(label)].append(index)

    train_indices = []
    validation_indices = []
    test_indices = []

    for label in [0, 1]:

        indices = class_indices[label].copy()
        rng.shuffle(indices)

        total = len(indices)

        train_count = int(total * 0.70)
        validation_count = int(total * 0.15)

        train_indices.extend(
            indices[:train_count]
        )

        validation_indices.extend(
            indices[
                train_count:
                train_count + validation_count
            ]
        )

        test_indices.extend(
            indices[
                train_count + validation_count:
            ]
        )

    # Preserve the exact original shuffle order.
    rng.shuffle(train_indices)
    rng.shuffle(validation_indices)
    rng.shuffle(test_indices)

    return {
        "TRAIN": train_indices,
        "VALIDATION": validation_indices,
        "TEST": test_indices
    }


# ---------------------------------------------------------
# STRICT MESSAGE GROUPING
# ---------------------------------------------------------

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

    is_similar = sequence >= SEQUENCE_THRESHOLD

    return is_similar, jaccard, sequence


def build_strict_groups(texts):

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

    candidate_comparisons = 0
    similarity_links = 0

    # Collect exact normalized matches.
    for index, value in enumerate(normalized):

        if not value:
            continue

        exact_groups.setdefault(value, []).append(index)

    assigned = set()

    for indices in exact_groups.values():

        if len(indices) > 1:

            groups.append(indices)
            assigned.update(indices)

    # Reproduce the original greedy complete-link algorithm.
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
                f"Grouping progress: {index + 1}/{total}"
            )

    return groups, candidate_comparisons, similarity_links


# ---------------------------------------------------------
# SPLIT MEMBERSHIP ANALYSIS
# ---------------------------------------------------------

def analyze_group_overlap(groups, split_indices, labels):

    split_by_index = {}

    for split_name, indices in split_indices.items():

        for index in indices:

            if index in split_by_index:
                raise ValueError(
                    f"Dataset index {index} appears in multiple splits."
                )

            split_by_index[index] = split_name

    cross_split_groups = []

    for group_number, group in enumerate(groups, start=1):

        split_counts = Counter(
            split_by_index[index]
            for index in group
        )

        involved_splits = [
            name
            for name in SPLIT_ORDER
            if split_counts[name] > 0
        ]

        if len(involved_splits) > 1:

            cross_split_groups.append({
                "group_number": group_number,
                "indices": group,
                "split_counts": split_counts,
                "involved_splits": involved_splits,
                "label_counts": Counter(
                    int(labels[index])
                    for index in group
                )
            })

    return split_by_index, cross_split_groups


# ---------------------------------------------------------
# REPORT
# ---------------------------------------------------------

def main():

    print("=" * 78)
    print("LINKSHIELD STRICT GROUP / SPLIT OVERLAP AUDIT")
    print("=" * 78)

    texts, labels = load_dataset()

    total = len(texts)

    print("\nDATASET")
    print("-" * 78)
    print("Total messages:", total)
    print("Scam:", sum(int(label) == 1 for label in labels))
    print("Legitimate:", sum(int(label) == 0 for label in labels))

    # Recreate the exact existing split.
    print("\nRECREATING EXISTING THREE-WAY SPLIT")
    print("-" * 78)

    split_indices = create_three_way_split_indices(labels)

    for split_name in SPLIT_ORDER:

        indices = split_indices[split_name]

        scam_count = sum(
            int(labels[index]) == 1
            for index in indices
        )

        legitimate_count = len(indices) - scam_count

        print(f"\n{split_name}")
        print("Total:", len(indices))
        print("Scam:", scam_count)
        print("Legitimate:", legitimate_count)

    total_split_records = sum(
        len(indices)
        for indices in split_indices.values()
    )

    print(
        "\nSplit count matches dataset:",
        total_split_records == total
    )

    # Confirm every original index occurs exactly once.
    all_indices = [
        index
        for indices in split_indices.values()
        for index in indices
    ]

    split_valid = (
        len(all_indices) == total
        and len(set(all_indices)) == total
        and set(all_indices) == set(range(total))
    )

    print("Split index integrity:", split_valid)

    if not split_valid:
        raise RuntimeError(
            "The recreated split does not account for every record exactly once."
        )

    # Build strict groups using the original grouping logic.
    print("\nBUILDING STRICT MESSAGE GROUPS")
    print("-" * 78)

    groups, comparisons, similarity_links = build_strict_groups(texts)

    multi_groups = [
        group for group in groups
        if len(group) > 1
    ]

    print("\nGROUPING SUMMARY")
    print("-" * 78)
    print("Total groups:", len(groups))
    print("Multi-message groups:", len(multi_groups))
    print("Singleton groups:", len(groups) - len(multi_groups))
    print("Similarity comparisons:", comparisons)
    print("Messages added through similarity:", similarity_links)

    # Compare group IDs against split assignments.
    split_by_index, cross_split_groups = analyze_group_overlap(
        groups,
        split_indices,
        labels
    )

    # Calculate records and pair counts affected by overlap.
    affected_indices = set()

    cross_split_pair_count = 0

    two_split_groups = 0
    three_split_groups = 0

    for item in cross_split_groups:

        group = item["indices"]
        counts = item["split_counts"]

        affected_indices.update(group)

        if len(item["involved_splits"]) == 2:
            two_split_groups += 1
        elif len(item["involved_splits"]) == 3:
            three_split_groups += 1

        # Count pairs belonging to different splits.
        total_pairs = len(group) * (len(group) - 1) // 2

        same_split_pairs = sum(
            count * (count - 1) // 2
            for count in counts.values()
        )

        cross_split_pair_count += (
            total_pairs - same_split_pairs
        )

    print("\n" + "=" * 78)
    print("CROSS-SPLIT GROUP OVERLAP RESULTS")
    print("=" * 78)

    print("Strict groups examined:", len(groups))
    print("Groups spanning multiple splits:", len(cross_split_groups))
    print("Groups spanning exactly two splits:", two_split_groups)
    print("Groups spanning all three splits:", three_split_groups)

    print(
        "Messages belonging to cross-split groups:",
        len(affected_indices)
    )

    print(
        "Cross-split message pairs inside groups:",
        cross_split_pair_count
    )

    print(
        "Percentage of dataset messages affected:",
        round(len(affected_indices) / total * 100, 2)
        if total else 0,
        "%"
    )

    # Show which split boundaries are involved.
    boundary_counts = Counter()

    for item in cross_split_groups:

        for first_position in range(
            len(item["involved_splits"])
        ):

            for second_position in range(
                first_position + 1,
                len(item["involved_splits"])
            ):

                first = item["involved_splits"][first_position]
                second = item["involved_splits"][second_position]

                boundary_counts[(first, second)] += 1

    print("\nSPLIT BOUNDARY OVERLAP")
    print("-" * 78)

    for first, second in [
        ("TRAIN", "VALIDATION"),
        ("TRAIN", "TEST"),
        ("VALIDATION", "TEST")
    ]:

        print(
            f"{first} vs {second}:",
            boundary_counts[(first, second)],
            "groups"
        )

    # Check labels within cross-split groups.
    mixed_label_groups = sum(
        len(item["label_counts"]) > 1
        for item in cross_split_groups
    )

    print("\nLABEL CONSISTENCY")
    print("-" * 78)
    print("Cross-split groups with mixed labels:", mixed_label_groups)

    # Display representative overlapping groups.
    print("\nREPRESENTATIVE CROSS-SPLIT GROUPS")
    print("-" * 78)

    sorted_groups = sorted(
        cross_split_groups,
        key=lambda item: len(item["indices"]),
        reverse=True
    )

    for item in sorted_groups[:MAX_GROUPS_TO_DISPLAY]:

        print("\nGROUP:", item["group_number"])
        print("Group size:", len(item["indices"]))
        print("Splits:", dict(item["split_counts"]))
        print("Labels:", dict(item["label_counts"]))

        for index in item["indices"][:MAX_MESSAGES_PER_GROUP]:

            print(
                f"  [{index}] "
                f"{split_by_index[index]} "
                f"Label={int(labels[index])}: "
                f"{texts[index]}"
            )

        if len(item["indices"]) > MAX_MESSAGES_PER_GROUP:

            print(
                "...",
                len(item["indices"]) - MAX_MESSAGES_PER_GROUP,
                "more messages"
            )

    if len(sorted_groups) > MAX_GROUPS_TO_DISPLAY:

        print(
            f"\nOnly first {MAX_GROUPS_TO_DISPLAY} "
            "cross-split groups displayed."
        )

    print("\n" + "=" * 78)
    print("AUDIT CONCLUSION")
    print("=" * 78)

    if cross_split_groups:

        print(
            "POTENTIAL TEMPLATE LEAKAGE DETECTED:"
        )

        print(
            "Some strict similarity groups contain messages "
            "from multiple dataset splits."
        )

        print(
            "This may make evaluation results optimistic "
            "for related message templates."
        )

        print(
            "These are heuristic similarity groups, "
            "not proof of semantic duplication."
        )

    else:

        print(
            "No strict similarity groups were found "
            "across different dataset splits."
        )

    print("\nDATA SAFETY")
    print("-" * 78)
    print("Dataset modified: NO")
    print("Model files modified: NO")
    print("SQLite database modified: NO")
    print("Existing split modified: NO")
    print("Files created by this audit: NO")

    print("\nAUDIT COMPLETED.")
    print("=" * 78)


if __name__ == "__main__":
    main()
