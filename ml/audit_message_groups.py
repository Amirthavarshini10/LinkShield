
import re
from difflib import SequenceMatcher
from collections import Counter

from ml.train_model import load_dataset


JACCARD_THRESHOLD = 0.60
SIMILARITY_THRESHOLD = 0.80
MAX_GROUPS_TO_DISPLAY = 25


class UnionFind:

    def __init__(self, size):
        self.parent = list(range(size))
        self.rank = [0] * size

    def find(self, value):

        if self.parent[value] != value:
            self.parent[value] = self.find(self.parent[value])

        return self.parent[value]

    def union(self, first, second):

        root1 = self.find(first)
        root2 = self.find(second)

        if root1 == root2:
            return

        if self.rank[root1] < self.rank[root2]:
            root1, root2 = root2, root1

        self.parent[root2] = root1

        if self.rank[root1] == self.rank[root2]:
            self.rank[root1] += 1


def normalize_text(text):

    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def jaccard_similarity(first, second):

    words1 = set(first.split())
    words2 = set(second.split())

    if not words1 or not words2:
        return 0.0

    return len(words1 & words2) / len(words1 | words2)


def sequence_similarity(first, second):

    if not first or not second:
        return 0.0

    return SequenceMatcher(
        None,
        first,
        second,
        autojunk=False
    ).ratio()


def main():

    print("=" * 75)
    print("LINKSHIELD MESSAGE SIMILARITY GROUP AUDIT")
    print("=" * 75)

    texts, labels = load_dataset()

    total = len(texts)

    print("\nDATASET INFORMATION")
    print("-" * 75)
    print("Total messages:", total)
    print("Scam messages:", sum(int(x) == 1 for x in labels))
    print("Legitimate messages:", sum(int(x) == 0 for x in labels))

    normalized = [
        normalize_text(text)
        for text in texts
    ]

    union_find = UnionFind(total)

    print("\nCHECKING MESSAGE SIMILARITIES")
    print("-" * 75)

    candidate_pairs = 0
    grouped_pairs = 0
    exact_pairs = 0

    # Compare each unique pair.
    for i in range(total):

        if not normalized[i]:
            continue

        for j in range(i + 1, total):

            if not normalized[j]:
                continue

            # Exact normalized matches.
            if normalized[i] == normalized[j]:

                union_find.union(i, j)
                exact_pairs += 1
                grouped_pairs += 1
                continue

            # First-stage candidate filtering.
            jaccard = jaccard_similarity(
                normalized[i],
                normalized[j]
            )

            if jaccard < JACCARD_THRESHOLD:
                continue

            candidate_pairs += 1

            # Second-stage similarity check.
            similarity = sequence_similarity(
                normalized[i],
                normalized[j]
            )

            if similarity >= SIMILARITY_THRESHOLD:

                union_find.union(i, j)
                grouped_pairs += 1

        if (i + 1) % 500 == 0:
            print(
                f"Processed {i + 1}/{total} messages..."
            )

    # Build connected components.
    groups = {}

    for index in range(total):

        root = union_find.find(index)

        groups.setdefault(root, []).append(index)

    components = list(groups.values())

    non_singleton_groups = [
        group for group in components
        if len(group) > 1
    ]

    singleton_groups = [
        group for group in components
        if len(group) == 1
    ]

    non_singleton_groups.sort(
        key=lambda group: len(group),
        reverse=True
    )

    print("\n" + "=" * 75)
    print("GROUPING SUMMARY")
    print("=" * 75)

    print("Total messages:", total)
    print("Candidate pairs checked:", candidate_pairs)
    print("Exact normalized matching pairs:", exact_pairs)
    print("Similarity links:", grouped_pairs)
    print("Total connected groups:", len(components))
    print("Groups containing multiple messages:", len(non_singleton_groups))
    print("Singleton messages:", len(singleton_groups))

    grouped_records = sum(
        len(group)
        for group in non_singleton_groups
    )

    print("Messages in multi-message groups:", grouped_records)

    print("\nGROUP SIZE DISTRIBUTION")
    print("-" * 75)

    size_distribution = Counter(
        len(group) for group in components
    )

    for size in sorted(size_distribution):

        print(
            f"Group size {size}: "
            f"{size_distribution[size]} groups"
        )

    print("\nLABEL CONFLICT ANALYSIS")
    print("-" * 75)

    conflicting_groups = []

    for group in non_singleton_groups:

        group_labels = {
            int(labels[index])
            for index in group
        }

        if len(group_labels) > 1:
            conflicting_groups.append(group)

    print(
        "Groups with conflicting labels:",
        len(conflicting_groups)
    )

    print(
        "Groups with consistent labels:",
        len(non_singleton_groups) - len(conflicting_groups)
    )

    print("\nLARGEST SIMILARITY GROUPS")
    print("-" * 75)

    for number, group in enumerate(
        non_singleton_groups[:MAX_GROUPS_TO_DISPLAY],
        start=1
    ):

        scam_count = sum(
            int(labels[index]) == 1
            for index in group
        )

        legitimate_count = len(group) - scam_count

        print(f"\nGROUP {number}")
        print("Group size:", len(group))
        print("Scam messages:", scam_count)
        print("Legitimate messages:", legitimate_count)

        if scam_count and legitimate_count:
            print("WARNING: Mixed labels")

        for index in group[:8]:

            print(
                f"  [{index}] "
                f"Label={int(labels[index])}: "
                f"{texts[index]}"
            )

        if len(group) > 8:
            print(
                f"  ... and {len(group) - 8} more messages"
            )

    print("\n" + "=" * 75)
    print("AUDIT COMPLETED")
    print("=" * 75)

    print("Similarity threshold:", SIMILARITY_THRESHOLD)
    print("Jaccard threshold:", JACCARD_THRESHOLD)

    print(
        "Connected groups are based on transitive similarity links."
    )

    print(
        "Large groups may contain messages that are not directly "
        "similar to every other message in the group."
    )

    print("No dataset records were modified.")
    print("No model or database files were modified.")


if __name__ == "__main__":
    main()
