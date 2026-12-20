import csv
import random
from pathlib import Path

DATASET_PATH = Path("ml/dataset.csv")

with open(DATASET_PATH, "r", encoding="utf-8", newline="") as file:
    sample = file.read(2048)
    file.seek(0)

    delimiter = "\t" if sample.count("\t") > sample.count(",") else ","
    reader = csv.DictReader(file, delimiter=delimiter)

    legitimate = [
        row["text"]
        for row in reader
        if row["label"].strip().lower() == "legitimate"
    ]

random.seed(42)

print("\n===== RANDOM LEGITIMATE MESSAGES =====\n")

for index, message in enumerate(random.sample(legitimate, min(20, len(legitimate))), 1):
    print(f"{index}. {message}")

print("\nInspection completed!")