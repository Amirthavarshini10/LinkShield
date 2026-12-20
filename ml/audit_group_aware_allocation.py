
import random
from collections import Counter

from ml.train_model import load_dataset
from ml.audit_group_split_feasibility import build_strict_groups


RANDOM_SEED = 42

SPLITS = ["TRAIN", "VALIDATION", "TEST"]
RATIOS = {
    "TRAIN": 0.70,
    "VALIDATION": 0.15,
    "TEST": 0.15
}


def allocation_cost(counts, targets):
    """Calculate normalized squared deviation from target sizes."""

    cost = 0.0

    for split in SPLITS:
        target = max(targets[split], 1)
        cost += ((counts[split] - targets[split]) / target) ** 2

    return cost


def allocate_class_groups(groups, labels, label, rng):
    """Allocate complete groups of one class across three splits."""

    class_groups = [
        group for group in groups
        if all(int(labels[index]) == label for index in group)
    ]

    total_records = sum(len(group) for group in class_groups)

    targets = {
        split: total_records * RATIOS[split]
        for split in SPLITS
    }

    counts = {split: 0 for split in SPLITS}
    assignments = {split: [] for split in SPLITS}

    # Randomize equal-sized group order reproducibly.
    shuffled_groups = class_groups.copy()
    rng.shuffle(shuffled_groups)

    # Allocate larger groups first.
    shuffled_groups.sort(key=len, reverse=True)

    for group in shuffled_groups:

        candidate_costs = []

        for split in SPLITS:

            proposed_counts = counts.copy()
            proposed_counts[split] += len(group)

            cost = allocation_cost(proposed_counts, targets)
            candidate_costs.append((cost, split))

        best_cost = min(cost for cost, split in candidate_costs)

        best_splits = [
            split
            for cost, split in candidate_costs
            if abs(cost - best_cost) < 1e-12
        ]

        selected_split = rng.choice(best_splits)

        assignments[selected_split].append(group)
        counts[selected_split] += len(group)

    return assignments, counts, targets


def main():

    print("=" * 75)
    print("LINKSHIELD GROUP-AWARE ALLOCATION AUDIT")
    print("=" * 75)

    texts, labels = load_dataset()

    print("\nBuilding strict groups...")
    groups, comparisons, similarity_links = build_strict_groups(texts)

    rng = random.Random(RANDOM_SEED)

    scam_assignments, scam_counts, scam_targets = (
        allocate_class_groups(groups, labels, 1, rng)
    )

    legitimate_assignments, legitimate_counts, legitimate_targets = (
        allocate_class_groups(groups, labels, 0, rng)
    )

    combined_assignments = {
        split: (
            scam_assignments[split]
            + legitimate_assignments[split]
        )
        for split in SPLITS
    }

    print("\n" + "=" * 75)
    print("PROPOSED SPLIT SIZES")
    print("=" * 75)

    all_assigned_indices = []

    for split in SPLITS:

        indices = [
            index
            for group in combined_assignments[split]
            for index in group
        ]

        all_assigned_indices.extend(indices)

        scam = sum(int(labels[index]) == 1 for index in indices)
        legitimate = sum(int(labels[index]) == 0 for index in indices)

        print(f"\n{split}")
        print("-" * 50)
        print("Total records:", len(indices))
        print("Scam:", scam)
        print("Legitimate:", legitimate)
        print("Scam percentage:", round(scam / max(len(indices), 1) * 100, 2))
        print("Legitimate percentage:", round(
            legitimate / max(len(indices), 1) * 100, 2
        ))
        print("Groups:", len(combined_assignments[split]))

    print("\n" + "=" * 75)
    print("CLASS-WISE TARGET COMPARISON")
    print("=" * 75)

    for name, counts, targets in [
        ("SCAM", scam_counts, scam_targets),
        ("LEGITIMATE", legitimate_counts, legitimate_targets)
    ]:

        print(f"\n{name}")

        for split in SPLITS:
            actual = counts[split]
            target = targets[split]

            print(
                f"{split}: actual={actual}, "
                f"target={target:.2f}, "
                f"difference={actual - target:+.2f}"
            )

    print("\n" + "=" * 75)
    print("GROUP LEAKAGE VALIDATION")
    print("=" * 75)

    group_split_counts = []

    for group in groups:

        assigned_splits = []

        for split in SPLITS:

            split_indices = {
                index
                for assigned_group in combined_assignments[split]
                for index in assigned_group
            }

            if any(index in split_indices for index in group):
                assigned_splits.append(split)

        group_split_counts.append(len(assigned_splits))

    cross_split_groups = sum(
        count > 1 for count in group_split_counts
    )

    unassigned_groups = sum(
        count == 0 for count in group_split_counts
    )

    print("Total original groups:", len(groups))
    print("Groups crossing splits:", cross_split_groups)
    print("Unassigned groups:", unassigned_groups)

    print(
        "Every group belongs to exactly one split:",
        all(count == 1 for count in group_split_counts)
    )

    print(
        "Every record assigned exactly once:",
        len(all_assigned_indices) == len(texts)
        and len(set(all_assigned_indices)) == len(texts)
    )

    print(
        "Total assigned records:",
        len(all_assigned_indices)
    )

    print("\n" + "=" * 75)
    print("DATA SAFETY")
    print("=" * 75)
    print("Original dataset modified: NO")
    print("Existing split modified: NO")
    print("Model files modified: NO")
    print("SQLite database modified: NO")
    print("New split saved: NO")
    print("Files created by this audit: NO")

    print("\nALLOCATION AUDIT COMPLETED")
    print("=" * 75)


if __name__ == "__main__":
    main()
