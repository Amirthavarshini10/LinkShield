
import csv
import re
from collections import Counter
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "dataset.csv"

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
        raise FileNotFoundError(f"Dataset not found: {DATASET_PATH}")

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

        for row in reader:
            text = (row.get("text") or "").strip()
            label = (row.get("label") or "").strip().lower()

            if text and label in {"scam", "legitimate"}:
                records.append({
                    "text": text,
                    "label": label
                })

    return records


def analyze_class(records):
    messages = [item["text"] for item in records]

    all_tokens = []
    informative_tokens = []
    phrase_counter = Counter()
    lengths = []

    for message in messages:
        tokens = re.findall(r"[a-z0-9]+", message.lower())
        lengths.append(len(tokens))
        all_tokens.extend(tokens)

        useful = [
            word for word in tokens
            if len(word) > 1 and word not in STOP_WORDS
        ]

        informative_tokens.extend(useful)

        for index in range(len(useful) - 1):
            phrase = useful[index] + " " + useful[index + 1]
            phrase_counter[phrase] += 1

    word_counter = Counter(informative_tokens)

    total_messages = len(messages)
    total_tokens = len(all_tokens)
    unique_words = len(set(informative_tokens))

    return {
        "messages": total_messages,
        "total_tokens": total_tokens,
        "average_length": (
            sum(lengths) / total_messages if total_messages else 0
        ),
        "minimum_length": min(lengths) if lengths else 0,
        "maximum_length": max(lengths) if lengths else 0,
        "unique_words": unique_words,
        "vocabulary_diversity": (
            unique_words / len(informative_tokens)
            if informative_tokens else 0
        ),
        "average_unique_words": (
            sum(len(set(
                re.findall(r"[a-z0-9]+", message.lower())
            ) - STOP_WORDS) for message in messages) / total_messages
            if total_messages else 0
        ),
        "top_words": word_counter.most_common(15),
        "top_phrases": phrase_counter.most_common(15)
    }


def run_audit(verbose=True):
    records = load_dataset()

    scam_records = [
        item for item in records if item["label"] == "scam"
    ]

    legitimate_records = [
        item for item in records if item["label"] == "legitimate"
    ]

    scam = analyze_class(scam_records)
    legitimate = analyze_class(legitimate_records)

    summary = {
        "total_records": len(records),
        "scam": scam,
        "legitimate": legitimate
    }

    if verbose:
        print("=" * 90)
        print("LINKSHIELD - CLASS DIVERSITY AUDIT")
        print("=" * 90)

        print(f"Total records: {len(records)}")

        for label, data in [
            ("SCAM", scam),
            ("LEGITIMATE", legitimate)
        ]:
            print(f"\n{label} CLASS")
            print("-" * 90)

            print(f"Messages: {data['messages']}")
            print(f"Total words: {data['total_tokens']}")
            print(
                f"Average message length: "
                f"{data['average_length']:.2f} words"
            )
            print(
                f"Minimum message length: "
                f"{data['minimum_length']} words"
            )
            print(
                f"Maximum message length: "
                f"{data['maximum_length']} words"
            )
            print(f"Unique informative words: {data['unique_words']}")
            print(
                f"Vocabulary diversity: "
                f"{data['vocabulary_diversity']:.4f}"
            )
            print(
                f"Average unique words per message: "
                f"{data['average_unique_words']:.2f}"
            )

            print("\nTop informative words:")
            for word, count in data["top_words"]:
                print(f"  {word}: {count}")

            print("\nTop two-word phrases:")
            for phrase, count in data["top_phrases"]:
                print(f"  {phrase}: {count}")

        print("\nINTERPRETATION")
        print("- Vocabulary diversity is a descriptive statistic.")
        print("- It is not a direct measure of model performance.")
        print("- Common words and phrases do not prove template copying.")
        print("- No dataset or model files were modified.")

    return summary


if __name__ == "__main__":
    run_audit()
