
from collections import defaultdict
from itertools import combinations

from ml.train_model import load_dataset


STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "is", "am",
    "are", "was", "were", "be", "been", "being",
    "to", "of", "in", "on", "at", "for", "from",
    "by", "with", "as", "it", "this", "that",
    "these", "those", "i", "me", "my", "we",
    "our", "you", "your", "he", "she", "they",
    "them", "their", "his", "her", "who", "what",
    "when", "where", "why", "how", "which",
    "can", "could", "will", "would", "shall",
    "should", "do", "does", "did", "have",
    "has", "had", "not", "no", "yes", "please"
}

MIN_SHARED_WORDS = 3
MIN_JACCARD_SCORE = 0.50
MAX_CANDIDATES_PER_MESSAGE = 150
TOP_RESULTS = 50


def normalize_label(label):

    label = str(label).strip().lower()

    if label in {"scam", "spam", "fraud", "1"}:
        return "scam"

    if label in {"legitimate", "ham", "genuine", "0"}:
        return "legitimate"

    raise ValueError(f"Unknown label: {label}")


def tokenize(text):

    text = str(text).lower()

    tokens = []

    current = []

    for character in text:

        if character.isalnum():
            current.append(character)

        else:
            if current:
                token = "".join(current)

                if token not in STOPWORDS and len(token) > 1:
                    tokens.append(token)

                current = []

    if current:

        token = "".join(current)

        if token not in STOPWORDS and len(token) > 1:
            tokens.append(token)

    return set(tokens)


def jaccard_similarity(tokens_a, tokens_b):

    union = tokens_a | tokens_b

    if not union:
        return 0.0

    return len(tokens_a & tokens_b) / len(union)


def main():

    texts, labels = load_dataset()

    if len(texts) != len(labels):
        raise ValueError("Text and label counts do not match.")

    records = []

    for index, (text, label) in enumerate(
        zip(texts, labels), start=1
    ):

        text = str(text).strip()

        if not text:
            continue

        tokens = tokenize(text)

        records.append({
            "index": index,
            "text": text,
            "label": normalize_label(label),
            "tokens": tokens
        })

    print("=" * 100)
    print("LINKSHIELD - OPTIMIZED SIMILARITY AUDIT")
    print("=" * 100)

    print("Records:", len(records))

    # Build inverted index.
    inverted_index = defaultdict(list)

    for position, record in enumerate(records):

        for token in record["tokens"]:

            inverted_index[token].append(position)

    candidate_pairs = set()

    # Generate candidates only from shared informative words.
    for positions in inverted_index.values():

        if len(positions) > 150:
            continue

        for first, second in combinations(positions, 2):

            candidate_pairs.add((first, second))

    print("Candidate pairs generated:", len(candidate_pairs))

    results = []

    comparisons_per_message = [0] * len(records)

    evaluated = 0

    for first_position, second_position in candidate_pairs:

        if (
            comparisons_per_message[first_position]
            >= MAX_CANDIDATES_PER_MESSAGE
        ):
            continue

        if (
            comparisons_per_message[second_position]
            >= MAX_CANDIDATES_PER_MESSAGE
        ):
            continue

        first = records[first_position]
        second = records[second_position]

        shared_words = first["tokens"] & second["tokens"]

        if len(shared_words) < MIN_SHARED_WORDS:
            continue

        score = jaccard_similarity(
            first["tokens"],
            second["tokens"]
        )

        evaluated += 1

        comparisons_per_message[first_position] += 1
        comparisons_per_message[second_position] += 1

        if score >= MIN_JACCARD_SCORE:

            results.append({
                "first": first,
                "second": second,
                "score": score,
                "shared_words": sorted(shared_words)
            })

    results.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    same_label = sum(
        item["first"]["label"] == item["second"]["label"]
        for item in results
    )

    cross_label = len(results) - same_label

    print("\nSIMILARITY SUMMARY")
    print("-" * 100)

    print("Candidate pairs generated:", len(candidate_pairs))
    print("Pairs actually evaluated:", evaluated)
    print("Potentially similar pairs:", len(results))
    print("Same-label pairs:", same_label)
    print("Cross-label pairs:", cross_label)

    print("\nTOP SIMILAR MESSAGE PAIRS")
    print("-" * 100)

    for rank, item in enumerate(results[:TOP_RESULTS], start=1):

        first = item["first"]
        second = item["second"]

        print(f"\nPAIR {rank}")

        print("Jaccard similarity:", f"{item['score']:.3f}")

        print(
            "Shared informative words:",
            ", ".join(item["shared_words"])
        )

        print(
            f"Message A [Record {first['index']}] "
            f"[{first['label']}]:"
        )

        print(first["text"])

        print(
            f"Message B [Record {second['index']}] "
            f"[{second['label']}]:"
        )

        print(second["text"])

    print("\nIMPORTANT:")
    print("This is token-based lexical similarity, not true semantic analysis.")
    print("Common-word filtering and candidate limits can miss similar messages.")
    print("Cross-label pairs require manual review.")
    print("No messages are automatically grouped or relabelled.")

    print("\nDataset modified: NO")
    print("Production model modified: NO")
    print("Database modified: NO")


if __name__ == "__main__":
    main()
