import csv
import random
from pathlib import Path

DATASET_PATH = Path("ml/dataset.csv")

with open(DATASET_PATH, "r", encoding="utf-8", newline="") as file:
    sample = file.read(2048)
    file.seek(0)

    delimiter = "\t" if sample.count("\t") > sample.count(",") else ","
    reader = csv.DictReader(file, delimiter=delimiter)

    scams = [
        row["text"]
        for row in reader
        if row["label"].strip().lower() == "scam"
    ]

random.seed(42)

print("\n===== RANDOM SCAM MESSAGES =====\n")

for index, message in enumerate(random.sample(scams, min(20, len(scams))), 1):
    print(f"{index}. {message}")

print("\nInspection completed!")