
import csv
import re
from collections import defaultdict
from itertools import combinations
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "dataset.csv"

MIN_SHARED_WORDS = 3
MIN_JACCARD_SCORE = 0.45
MAX_TOKEN_FREQUENCY = 100
MAX_CANDIDATES_PER_MESSAGE = 250
TOP_RESULTS = 50

STOP_WORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been",
    "being", "to", "of", "in", "on", "at", "for", "from", "by",
    "with", "and", "or", "but", "if", "this", "that", "these",
    "those", "your", "you", "we", "our", "they", "their", "it",
    "as", "has", "have", "had", "will", "would", "can", "could",
    "should", "may", "might", "do", "does", "did", "not", "no",
    "please", "now", "here", "there", "them", "its"
}


def load_dataset():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}"
        )

    records = []

    with DATASET_PATH.open(
        "r", encoding="utf-8-sig", newline=""
    ) as file:
        first_line = file.readline()
        file.seek(0)

        delimiter = "\t" if "\t" in first_line else ","
        reader = csv.DictReader(file, delimiter=delimiter)

        if not reader.fieldnames:
            raise ValueError("Dataset header is missing.")

        reader.fieldnames = [
            name.strip() for name in reader.fieldnames
        ]

        if not {"text", "label"}.issubset(reader.fieldnames):
            raise ValueError(
                "Dataset must contain text and label columns."
            )

        for row_number, row in enumerate(reader, start=2):
            text = (row.get("text") or "").strip()
            label = (row.get("label") or "").strip().lower()

            if not text or label not in {"scam", "legitimate"}:
                continue

            records.append({
                "record": row_number - 1,
                "text": text,
                "label": label
            })

    return records


def tokenize(text):
    words = re.findall(r"[a-z0-9]+", text.lower())

    return {
        word for word in words
        if len(word) > 1 and word not in STOP_WORDS
    }


def jaccard_similarity(words_a, words_b):
    union = words_a | words_b

    if not union:
        return 0.0

    return len(words_a & words_b) / len(union)


def run_audit(verbose=True):
    records = load_dataset()

    scam_records = [
        item for item in records
        if item["label"] == "scam"
    ]

    scam_text_by_record = {
        item["record"]: item["text"]
        for item in scam_records
    }

    token_sets = {
        item["record"]: tokenize(item["text"])
        for item in scam_records
    }

    postings = defaultdict(list)

    for record_id, words in token_sets.items():
        for word in words:
            postings[word].append(record_id)

    candidate_pairs = set()

    for word in sorted(postings):
        matching_records = postings[word]

        if len(matching_records) > MAX_TOKEN_FREQUENCY:
            continue

        for first, second in combinations(matching_records, 2):
            candidate_pairs.add((first, second))

    candidate_counts = defaultdict(int)
    evaluated = 0
    similar_pairs = []

    for first, second in sorted(candidate_pairs):
        if (
            candidate_counts[first] >= MAX_CANDIDATES_PER_MESSAGE
            or candidate_counts[second] >= MAX_CANDIDATES_PER_MESSAGE
        ):
            continue

        candidate_counts[first] += 1
        candidate_counts[second] += 1
        evaluated += 1

        words_a = token_sets[first]
        words_b = token_sets[second]

        shared = words_a & words_b

        if len(shared) < MIN_SHARED_WORDS:
            continue

        score = jaccard_similarity(words_a, words_b)

        if score >= MIN_JACCARD_SCORE:
            similar_pairs.append({
                "record_a": first,
                "record_b": second,
                "similarity": score,
                "shared_words": sorted(shared)
            })

    similar_pairs.sort(
        key=lambda item: (
            -item["similarity"],
            -len(item["shared_words"]),
            item["record_a"],
            item["record_b"]
        )
    )

    summary = {
        "total_records": len(records),
        "scam_records": len(scam_records),
        "candidate_pairs": len(candidate_pairs),
        "evaluated_pairs": evaluated,
        "similar_pairs": len(similar_pairs),

        # Return every detected pair for downstream review.
        "pairs": similar_pairs,

        # Keep a separate limited list for terminal display.
        "display_pairs": similar_pairs[:TOP_RESULTS]
    }

    if verbose:
        print("=" * 90)
        print("LINKSHIELD - SCAM SIMILARITY AUDIT")
        print("=" * 90)

        print(f"Total dataset records: {len(records)}")
        print(f"Scam records: {len(scam_records)}")
        print(
            f"Candidate pairs generated: {len(candidate_pairs)}"
        )
        print(f"Pairs actually evaluated: {evaluated}")
        print(
            f"Potentially similar scam pairs: {len(similar_pairs)}"
        )

        print(f"\nTOP {min(TOP_RESULTS, len(similar_pairs))} SIMILAR PAIRS")
        print("-" * 90)

        for index, pair in enumerate(
            summary["display_pairs"], start=1
        ):
            print(f"\nPAIR {index}")
            print(
                f"Jaccard similarity: {pair['similarity']:.3f}"
            )
            print(
                "Shared words: "
                + ", ".join(pair["shared_words"])
            )
            print(
                f"Message A [Record {pair['record_a']}]: "
                f"{scam_text_by_record.get(pair['record_a'], '')}"
            )
            print(
                f"Message B [Record {pair['record_b']}]: "
                f"{scam_text_by_record.get(pair['record_b'], '')}"
            )

        print("\nIMPORTANT:")
        print("- This is token-based lexical similarity.")
        print("- It does not prove identical meanings.")
        print("- Candidate limits may exclude some similar pairs.")
        print("- Similarity does not automatically mean a duplicate.")
        print("- All detected pairs are returned for manual review.")
        print("- No records were modified.")

    return summary


if __name__ == "__main__":
    run_audit()
