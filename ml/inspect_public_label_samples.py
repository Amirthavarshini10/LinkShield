
import json
from pathlib import Path
from collections import defaultdict

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "external_sources" / "difraud"

DOMAINS = ["sms", "phishing", "job_scams"]
SAMPLES_PER_LABEL = 5
MAX_TEXT_LENGTH = 450


def inspect_domain(domain):
    path = DATA_DIR / domain / "train.jsonl"
    samples = defaultdict(list)

    with path.open("r", encoding="utf-8") as file:
        for line in file:
            record = json.loads(line)

            label = str(record["label"])

            if len(samples[label]) < SAMPLES_PER_LABEL:
                samples[label].append(record["text"])

            if all(
                len(samples[str(label)]) >= SAMPLES_PER_LABEL
                for label in (0, 1)
            ):
                break

    print("\n" + "=" * 75)
    print(f"DOMAIN: {domain.upper()}")
    print("=" * 75)

    for label in ("0", "1"):
        meaning = (
            "NON-DECEPTIVE / TRUTHFUL"
            if label == "0"
            else "DECEPTIVE"
        )

        print(f"\nLABEL {label}: {meaning}")

        for index, text in enumerate(samples[label], start=1):
            print(f"\n{index}. {text[:MAX_TEXT_LENGTH]}")

    if not samples["0"] or not samples["1"]:
        print("\nWARNING: One or both labels have no samples.")


def main():
    print("LINKSHIELD - PUBLIC LABEL SAMPLE INSPECTION")
    print("Training splits only. Read-only inspection.")

    for domain in DOMAINS:
        inspect_domain(domain)

    print("\nInspection completed.")
    print("No dataset, model or database was modified.")


if __name__ == "__main__":
    main()
