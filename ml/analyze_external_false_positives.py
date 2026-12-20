
from pathlib import Path
from collections import Counter
import re

import numpy as np

from ml.predict import load_model


BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "external_test" / "SMSSpamCollection"

STOP_WORDS = {
    "the", "is", "are", "was", "were", "a", "an", "and",
    "or", "but", "to", "of", "in", "on", "at", "for",
    "with", "you", "your", "i", "me", "my", "we", "our",
    "he", "she", "it", "they", "them", "this", "that",
    "be", "been", "being", "am", "do", "does", "did",
    "have", "has", "had", "so", "if", "as", "by", "from",
    "not", "no", "yes", "just", "can", "will", "would",
    "could", "should", "now", "then", "there", "here",
    "what", "when", "where", "who", "how", "why",
    "all", "up", "out", "about", "into", "get", "got",
    "im", "dont", "its", "ill", "youre", "thats"
}


def load_dataset():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(DATASET_PATH)

    messages = []
    labels = []

    with DATASET_PATH.open("r", encoding="utf-8") as file:
        for line in file:
            line = line.rstrip("\r\n")

            if "\t" not in line:
                continue

            label, message = line.split("\t", 1)

            label = label.strip().lower()
            message = message.strip()

            if label not in ("ham", "spam") or not message:
                continue

            labels.append(1 if label == "spam" else 0)
            messages.append(message)

    return messages, np.asarray(labels, dtype=int)


def extract_tokens(message):
    tokens = re.findall(r"[a-zA-Z']+", message.lower())

    return [
        token for token in tokens
        if token not in STOP_WORDS and len(token) > 1
    ]


def collect_patterns(messages, indices):
    unigram_counts = Counter()
    bigram_counts = Counter()

    for index in indices:
        tokens = extract_tokens(messages[index])

        # Count each word only once per message.
        unigram_counts.update(set(tokens))

        bigrams = {
            f"{tokens[i]} {tokens[i + 1]}"
            for i in range(len(tokens) - 1)
        }

        bigram_counts.update(bigrams)

    return unigram_counts, bigram_counts


def print_pattern_comparison(title, fp_counts, tn_counts,
                             fp_total, tn_total, minimum=10):

    print("\n" + title)
    print("-" * 90)
    print(
        f"{'Pattern':30s} {'FP Count':>10s} "
        f"{'FP Rate':>12s} {'TN Rate':>12s} {'Lift':>10s}"
    )
    print("-" * 90)

    rows = []

    for pattern, count in fp_counts.items():

        if count < minimum:
            continue

        fp_rate = count / fp_total
        tn_rate = tn_counts.get(pattern, 0) / tn_total

        lift = fp_rate / tn_rate if tn_rate > 0 else float("inf")

        rows.append((pattern, count, fp_rate, tn_rate, lift))

    rows.sort(key=lambda row: (row[4], row[1]), reverse=True)

    if not rows:
        print("No patterns met the minimum frequency.")
        return

    for pattern, count, fp_rate, tn_rate, lift in rows[:25]:
        lift_text = f"{lift:.2f}" if np.isfinite(lift) else "INF"

        print(
            f"{pattern:30s} {count:10d} "
            f"{fp_rate * 100:11.2f}% "
            f"{tn_rate * 100:11.2f}% "
            f"{lift_text:>10s}"
        )


def analyze():
    print("=" * 90)
    print("       LINKSHIELD - EXTERNAL FALSE POSITIVE ANALYSIS")
    print("=" * 90)

    messages, actual = load_dataset()

    print("\nLoading existing production model...")

    vectorizer, weights, bias = load_model()

    features = vectorizer.transform(messages)

    z = np.asarray(features @ weights + bias).reshape(-1)
    z = np.clip(z, -500, 500)

    probabilities = 1 / (1 + np.exp(-z))
    predicted = (probabilities >= 0.5).astype(int)

    # Actual legitimate messages.
    legitimate_indices = np.where(actual == 0)[0]

    # False positives: legitimate messages predicted as scam.
    fp_indices = np.where((actual == 0) & (predicted == 1))[0]

    # True negatives: legitimate messages predicted correctly.
    tn_indices = np.where((actual == 0) & (predicted == 0))[0]

    print("\nDATA SUMMARY")
    print("-" * 90)
    print("Total SMS messages:", len(messages))
    print("Actual legitimate messages:", len(legitimate_indices))
    print("False positives:", len(fp_indices))
    print("Correctly classified legitimate:", len(tn_indices))

    if len(fp_indices) == 0 or len(tn_indices) == 0:
        print("\nNot enough false positives or true negatives for comparison.")
        return

    fp_unigrams, fp_bigrams = collect_patterns(
        messages, fp_indices
    )

    tn_unigrams, tn_bigrams = collect_patterns(
        messages, tn_indices
    )

    print_pattern_comparison(
        "TOP WORDS ENRICHED IN FALSE POSITIVES",
        fp_unigrams,
        tn_unigrams,
        len(fp_indices),
        len(tn_indices)
    )

    print_pattern_comparison(
        "TOP TWO-WORD PHRASES ENRICHED IN FALSE POSITIVES",
        fp_bigrams,
        tn_bigrams,
        len(fp_indices),
        len(tn_indices),
        minimum=5
    )

    print("\nHIGHEST SCAM-PROBABILITY FALSE POSITIVES")
    print("-" * 90)

    ranked_fp = sorted(
        fp_indices,
        key=lambda index: probabilities[index],
        reverse=True
    )

    for index in ranked_fp[:15]:
        print(f"\nScam probability: {probabilities[index] * 100:.2f}%")
        print("Message:", messages[index])

    print("\nLOWEST SCAM-PROBABILITY FALSE POSITIVES")
    print("-" * 90)

    for index in ranked_fp[-10:]:
        print(f"\nScam probability: {probabilities[index] * 100:.2f}%")
        print("Message:", messages[index])

    print("\n" + "=" * 90)
    print("       FALSE POSITIVE ANALYSIS COMPLETED")
    print("=" * 90)

    print(
        "\nNOTE: Pattern frequency and lift show associations, "
        "not proof that a word caused a prediction."
    )
    print(
        "No production model, training dataset or database was modified."
    )


if __name__ == "__main__":
    analyze()
