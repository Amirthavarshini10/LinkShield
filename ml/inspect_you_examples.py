
import csv

from ml.text_preprocessing import preprocess_text

DATASET_PATH = "ml/dataset.csv"


def main():
    scam_examples = []
    legitimate_examples = []

    with open(DATASET_PATH, "r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file, delimiter="\t")

        for row in reader:
            message = row["text"].strip()
            label = row["label"].strip().lower()

            words = preprocess_text(message).split()

            if "you" not in words:
                continue

            if label == "scam":
                scam_examples.append(message)
            elif label == "legitimate":
                legitimate_examples.append(message)

    print("\n========== SCAM EXAMPLES CONTAINING 'YOU' ==========")

    for index, message in enumerate(scam_examples, start=1):
        print(f"{index}. {message}")

    print("\n====== LEGITIMATE EXAMPLES CONTAINING 'YOU' ======")

    for index, message in enumerate(legitimate_examples, start=1):
        print(f"{index}. {message}")

    print("\n===================================================")
    print("Scam examples:", len(scam_examples))
    print("Legitimate examples:", len(legitimate_examples))
    print("Dataset was not modified.")


if __name__ == "__main__":
    main()
