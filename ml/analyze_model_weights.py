
import json
from pathlib import Path

import numpy as np


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.json"


def main():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(MODEL_PATH)

    with MODEL_PATH.open("r", encoding="utf-8") as file:
        model = json.load(file)

    vocabulary = model["vocabulary"]
    idf = model["idf"]
    weights = np.asarray(model["weights"], dtype=float)
    bias = float(model["bias"])

    if len(vocabulary) != len(weights):
        raise ValueError("Vocabulary and weights do not match.")

    features = []

    for word, index in vocabulary.items():
        index = int(index)

        features.append({
            "word": word,
            "weight": float(weights[index]),
            "idf": float(idf[word])
        })

    positive = sorted(
        [item for item in features if item["weight"] > 0],
        key=lambda item: item["weight"],
        reverse=True
    )

    negative = sorted(
        [item for item in features if item["weight"] < 0],
        key=lambda item: item["weight"]
    )

    print("=" * 85)
    print("       LINKSHIELD - LEARNED MODEL WEIGHT ANALYSIS")
    print("=" * 85)

    print("\nMODEL INFORMATION")
    print("-" * 85)
    print("Vocabulary size:", len(vocabulary))
    print("Weight count:", len(weights))
    print("Model bias:", round(bias, 6))
    print("Model JSON keys:", list(model.keys()))

    print("\nTOP 40 FEATURES PUSHING TOWARDS SCAM")
    print("-" * 85)
    print(f"{'Feature':35s} {'Weight':>15s} {'IDF':>15s}")
    print("-" * 85)

    for item in positive[:40]:
        print(
            f"{item['word']:35s} "
            f"{item['weight']:+15.6f} "
            f"{item['idf']:15.6f}"
        )

    print("\nTOP 40 FEATURES PUSHING TOWARDS LEGITIMATE")
    print("-" * 85)
    print(f"{'Feature':35s} {'Weight':>15s} {'IDF':>15s}")
    print("-" * 85)

    for item in negative[:40]:
        print(
            f"{item['word']:35s} "
            f"{item['weight']:+15.6f} "
            f"{item['idf']:15.6f}"
        )

    print("\nCOMMON WORD WEIGHT CHECK")
    print("-" * 85)

    common_words = [
        "to", "a", "the", "you", "your", "is",
        "and", "for", "pay", "send", "account",
        "bank", "free", "win", "claim"
    ]

    for word in common_words:

        if word in vocabulary:
            index = int(vocabulary[word])

            print(
                f"{word:15s} "
                f"Weight: {weights[index]:+12.6f} "
                f"IDF: {float(idf[word]):10.6f}"
            )
        else:
            print(f"{word:15s} Not in vocabulary")

    print("\n" + "=" * 85)
    print("       MODEL WEIGHT ANALYSIS COMPLETED")
    print("=" * 85)

    print("No model, dataset or database files were modified.")


if __name__ == "__main__":
    main()
