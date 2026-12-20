
import csv
import json
from collections import Counter

from ml.text_preprocessing import preprocess_text

DATASET_PATH = "ml/dataset.csv"
MODEL_PATH = "ml/model.json"

WORDS_TO_CHECK = ["you", "will", "we", "the", "for", "interview", "contact"]


def main():
    with open(DATASET_PATH, "r", encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file, delimiter="\t"))

    with open(MODEL_PATH, "r", encoding="utf-8") as file:
        model = json.load(file)

    vocabulary = model["vocabulary"]
    weights = model["weights"]

    scam_documents = Counter()
    legitimate_documents = Counter()

    scam_total = 0
    legitimate_total = 0

    for row in rows:
        message = preprocess_text(row["text"])
        label = row["label"].strip().lower()

        # Count each word once per message
        words = set(message.split())

        if label == "scam":
            scam_total += 1
            scam_documents.update(words)
        elif label == "legitimate":
            legitimate_total += 1
            legitimate_documents.update(words)

    print("\n======================================")
    print("       LINKSHIELD WORD BIAS CHECK")
    print("======================================")

    print(f"\nScam messages: {scam_total}")
    print(f"Legitimate messages: {legitimate_total}")

    print("\nWord statistics:")
    print("-" * 85)
    print(
        f"{'WORD':15}"
        f"{'SCAM DOCS':>12}"
        f"{'LEGIT DOCS':>14}"
        f"{'SCAM %':>12}"
        f"{'LEGIT %':>13}"
        f"{'MODEL WEIGHT':>16}"
    )
    print("-" * 85)

    for word in WORDS_TO_CHECK:
        scam_count = scam_documents[word]
        legitimate_count = legitimate_documents[word]

        scam_percentage = (
            scam_count / scam_total * 100 if scam_total else 0
        )
        legitimate_percentage = (
            legitimate_count / legitimate_total * 100
            if legitimate_total else 0
        )

        if word in vocabulary:
            weight = float(weights[vocabulary[word]])
        else:
            weight = 0.0

        print(
            f"{word:15}"
            f"{scam_count:12}"
            f"{legitimate_count:14}"
            f"{scam_percentage:11.2f}%"
            f"{legitimate_percentage:12.2f}%"
            f"{weight:16.6f}"
        )

    print("-" * 85)
    print("\nCheck completed. No files were modified.")


if __name__ == "__main__":
    main()
