
import csv
from collections import Counter

from ml.text_preprocessing import preprocess_text


BASE_DIR = __import__("pathlib").Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "dataset.csv"

FEATURES_TO_AUDIT = [
    "pay",
    "to",
    "a",
    "this",
    "it",
    "account",
    "fee",
    "otp",
    "bank",
    "send",
    "receive",
    "pay now",
    "share your",
    "send your"
]


def load_training_data():
    scam_documents = []
    legitimate_documents = []

    with DATASET_PATH.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        reader = csv.DictReader(file, delimiter="\t")

        for row in reader:
            text = row.get("text", "").strip()
            label = row.get("label", "").strip().lower()

            if not text:
                continue

            if label == "scam":
                scam_documents.append(text)

            elif label == "legitimate":
                legitimate_documents.append(text)

    return scam_documents, legitimate_documents


def extract_features(text):
    words = preprocess_text(text).split()

    features = set(words)

    for index in range(len(words) - 1):
        features.add(words[index] + " " + words[index + 1])

    return features


def count_document_frequency(documents):
    counts = Counter()

    for document in documents:
        counts.update(extract_features(document))

    return counts


def main():
    print("=" * 75)
    print("LINKSHIELD ORIGINAL TRAINING FEATURE BIAS AUDIT")
    print("=" * 75)

    scam_documents, legitimate_documents = load_training_data()

    scam_counts = count_document_frequency(scam_documents)
    legitimate_counts = count_document_frequency(
        legitimate_documents
    )

    total_scam = len(scam_documents)
    total_legitimate = len(legitimate_documents)

    print("\nORIGINAL TRAINING DATASET")
    print("-" * 75)
    print("Scam documents:", total_scam)
    print("Legitimate documents:", total_legitimate)

    print("\nFEATURE DOCUMENT FREQUENCIES")
    print("-" * 75)

    print(
        f"{'Feature':<18}"
        f"{'Scam Docs':>12}"
        f"{'Legit Docs':>13}"
        f"{'Scam %':>10}"
        f"{'Legit %':>10}"
    )

    print("-" * 75)

    for feature in FEATURES_TO_AUDIT:

        scam_count = scam_counts[feature]
        legitimate_count = legitimate_counts[feature]

        scam_percentage = (
            scam_count / total_scam * 100
            if total_scam else 0
        )

        legitimate_percentage = (
            legitimate_count / total_legitimate * 100
            if total_legitimate else 0
        )

        print(
            f"{feature:<18}"
            f"{scam_count:>12}"
            f"{legitimate_count:>13}"
            f"{scam_percentage:>9.2f}%"
            f"{legitimate_percentage:>9.2f}%"
        )

    print("\nMOST COMMON SCAM FEATURES")
    print("-" * 75)

    for feature, count in scam_counts.most_common(20):
        print(f"{feature:<25} {count}")

    print("\nMOST COMMON LEGITIMATE FEATURES")
    print("-" * 75)

    for feature, count in legitimate_counts.most_common(20):
        print(f"{feature:<25} {count}")

    print("\n" + "=" * 75)
    print("FEATURE FREQUENCY AUDIT COMPLETED")
    print("No model, dataset or database files were modified.")
    print("=" * 75)


if __name__ == "__main__":
    main()
