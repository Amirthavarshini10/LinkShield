
import csv
from pathlib import Path
from collections import Counter

DATASET_PATH = Path(__file__).resolve().parent / "dataset.csv"

with DATASET_PATH.open(
    "r",
    encoding="utf-8-sig",
    newline=""
) as file:

    first_line = file.readline()
    file.seek(0)

    delimiter = "\t" if "\t" in first_line else ","
    reader = csv.DictReader(file, delimiter=delimiter)

    legitimate_messages = []
    scam_messages = []

    for row in reader:
        text = (row.get("text") or "").strip()
        label = (row.get("label") or "").strip().lower()

        if not text:
            continue

        if label == "legitimate":
            legitimate_messages.append(text.lower())
        elif label == "scam":
            scam_messages.append(text.lower())

keywords = {
    "Banking": ["bank", "account", "statement", "transaction"],
    "Recruitment": ["job", "interview", "recruitment", "application"],
    "Shopping": ["order", "delivery", "shipped", "purchase"],
    "Appointments": ["appointment", "meeting", "scheduled", "confirmed"],
}

print("=" * 55)
print("       LINKSHIELD DATASET CATEGORY ANALYSIS")
print("=" * 55)

print("\nLEGITIMATE MESSAGE CATEGORIES")

for category, words in keywords.items():
    count = sum(
        any(word in message for word in words)
        for message in legitimate_messages
    )
    print(f"{category}: {count}")

print("\nDATASET SUMMARY")
print("Legitimate messages:", len(legitimate_messages))
print("Scam messages:", len(scam_messages))

print("=" * 55)
