
import csv
import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
SOURCE_DIR = BASE_DIR / "external_sources" / "difraud"

OUTPUT_FILE = SOURCE_DIR / "difraud_staging.csv"

DOMAINS = ["sms", "phishing", "job_scams"]
SPLITS = ["train", "validation", "test"]

FIELDS = [
    "text",
    "domain",
    "source_label",
    "source_split",
    "source_name",
    "proposed_task",
    "proposed_label",
    "review_status",
]


def get_task(domain):
    tasks = {
        "sms": "sms_deception_or_spam_review",
        "phishing": "phishing_review",
        "job_scams": "job_scam_review",
    }
    return tasks[domain]


def prepare_records():
    records = []

    for domain in DOMAINS:
        for split in SPLITS:
            path = SOURCE_DIR / domain / f"{split}.jsonl"

            if not path.exists():
                raise FileNotFoundError(
                    f"Missing source file: {path}"
                )

            with path.open("r", encoding="utf-8") as file:
                for line_number, line in enumerate(file, start=1):
                    if not line.strip():
                        continue

                    record = json.loads(line)

                    if not isinstance(record, dict):
                        raise ValueError(
                            f"Invalid record in {path}, "
                            f"line {line_number}"
                        )

                    if "text" not in record or "label" not in record:
                        raise ValueError(
                            f"Missing text or label in {path}, "
                            f"line {line_number}"
                        )

                    label = str(record["label"])

                    if label not in ("0", "1"):
                        raise ValueError(
                            f"Unexpected label {label} in {path}"
                        )

                    text = record["text"]

                    if not isinstance(text, str) or not text.strip():
                        continue

                    records.append({
                        "text": text.strip(),
                        "domain": domain,
                        "source_label": label,
                        "source_split": split,
                        "source_name": "DIFrauD",
                        "proposed_task": get_task(domain),
                        "proposed_label": (
                            "non_deceptive_candidate"
                            if label == "0"
                            else "deceptive_candidate"
                        ),
                        "review_status": "not_reviewed",
                    })

    return records


def main():
    print("=" * 70)
    print("LINKSHIELD PUBLIC DATASET STAGING")
    print("=" * 70)

    if OUTPUT_FILE.exists():
        print("[STOPPED] Staging file already exists.")
        print("No existing file was overwritten.")
        return

    records = prepare_records()

    with OUTPUT_FILE.open(
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(records)

    print(f"\nTotal staged records: {len(records)}")
    print(f"Output: {OUTPUT_FILE}")

    for domain in DOMAINS:
        count = sum(
            record["domain"] == domain for record in records
        )
        print(f"{domain}: {count}")

    print("\nAll records marked as not_reviewed.")
    print("Original public datasets were not modified.")
    print("Original models and SQLite database were not modified.")
    print("=" * 70)


if __name__ == "__main__":
    main()
