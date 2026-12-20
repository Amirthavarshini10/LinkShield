
import json
from collections import Counter
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "external_sources" / "difraud"

DOMAINS = ["sms", "phishing", "job_scams"]
SPLITS = ["train", "validation", "test"]


def inspect_file(path):
    label_counts = Counter()
    key_counts = Counter()
    total = 0
    invalid = 0
    samples = []

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                record = json.loads(line)

                if not isinstance(record, dict):
                    invalid += 1
                    continue

                total += 1
                key_counts.update(record.keys())

                if "label" in record:
                    label_counts[str(record["label"])] += 1
                else:
                    label_counts["<missing>"] += 1

                if len(samples) < 2:
                    samples.append(record)

            except (json.JSONDecodeError, TypeError):
                invalid += 1
                print(
                    f"[INVALID JSON] {path.name}, "
                    f"line {line_number}"
                )

    print(f"\nFile: {path.relative_to(BASE_DIR)}")
    print(f"Valid records: {total}")
    print(f"Invalid records: {invalid}")
    print(f"Fields found: {dict(key_counts)}")
    print(f"Label distribution: {dict(label_counts)}")

    for index, sample in enumerate(samples, start=1):
        print(f"\nSample {index}:")

        for key, value in sample.items():
            display_value = str(value)

            if len(display_value) > 250:
                display_value = display_value[:250] + "..."

            print(f"  {key}: {display_value}")


def main():
    print("=" * 75)
    print("LINKSHIELD PUBLIC DATASET STRUCTURE AUDIT")
    print("=" * 75)

    for domain in DOMAINS:
        print(f"\n{'#' * 75}")
        print(f"DATASET: {domain.upper()}")
        print("#" * 75)

        for split in SPLITS:
            path = DATA_DIR / domain / f"{split}.jsonl"

            if not path.exists():
                print(f"\n[MISSING] {path}")
                continue

            inspect_file(path)

    print("\n" + "=" * 75)
    print("AUDIT COMPLETED - READ ONLY")
    print("No datasets, models or database files were modified.")
    print("=" * 75)


if __name__ == "__main__":
    main()
