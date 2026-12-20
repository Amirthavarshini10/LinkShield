
from datetime import datetime
from pathlib import Path

from ml.audit_scam_similarity import run_audit as run_scam_audit
from ml.audit_class_diversity import run_audit as run_diversity_audit


BASE_DIR = Path(__file__).resolve().parent
REPORT_DIR = BASE_DIR / "reports"
REPORT_PATH = REPORT_DIR / "dataset_quality_report.txt"


def add_class_section(lines, title, data):
    lines.append("")
    lines.append("=" * 75)
    lines.append(title)
    lines.append("=" * 75)

    lines.append(f"Messages: {data['messages']}")
    lines.append(f"Total words: {data['total_tokens']}")
    lines.append(
        f"Average message length: {data['average_length']:.2f}"
    )
    lines.append(f"Minimum message length: {data['minimum_length']}")
    lines.append(f"Maximum message length: {data['maximum_length']}")
    lines.append(f"Unique informative words: {data['unique_words']}")
    lines.append(
        f"Vocabulary diversity: {data['vocabulary_diversity']:.4f}"
    )
    lines.append(
        f"Average unique words per message: "
        f"{data['average_unique_words']:.2f}"
    )

    lines.append("")
    lines.append("Top informative words:")

    for word, count in data["top_words"]:
        lines.append(f"  {word}: {count}")

    lines.append("")
    lines.append("Top two-word phrases:")

    for phrase, count in data["top_phrases"]:
        lines.append(f"  {phrase}: {count}")


def generate_report():
    print("=" * 85)
    print("LINKSHIELD - COMBINED DATASET QUALITY REPORT")
    print("=" * 85)

    print("\nRunning scam similarity audit...")
    similarity = run_scam_audit(verbose=False)

    print("Running class diversity audit...")
    diversity = run_diversity_audit(verbose=False)

    lines = []

    lines.append("=" * 75)
    lines.append("LINKSHIELD - DATASET QUALITY REPORT")
    lines.append("=" * 75)
    lines.append(
        "Generated: " + datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    )
    lines.append(f"Dataset records: {diversity['total_records']}")

    lines.append("")
    lines.append("=" * 75)
    lines.append("SCAM SIMILARITY AUDIT")
    lines.append("=" * 75)

    lines.append(f"Scam records: {similarity['scam_records']}")
    lines.append(
        f"Candidate pairs generated: {similarity['candidate_pairs']}"
    )
    lines.append(
        f"Pairs actually evaluated: {similarity['evaluated_pairs']}"
    )
    lines.append(
        f"Potentially similar scam pairs: {similarity['similar_pairs']}"
    )

    lines.append("")
    lines.append("Top similar scam message pairs:")

    scam_records = None

    # Load the dataset only to display the selected message pairs.
    from ml.audit_scam_similarity import load_dataset

    scam_records = {
        item["record"]: item["text"]
        for item in load_dataset()
        if item["label"] == "scam"
    }

    if similarity["pairs"]:
        for index, pair in enumerate(similarity["pairs"], start=1):
            lines.append("")
            lines.append(f"PAIR {index}")
            lines.append(
                f"Jaccard similarity: {pair['similarity']:.3f}"
            )
            lines.append(
                "Shared words: " + ", ".join(pair["shared_words"])
            )
            lines.append(
                f"Record {pair['record_a']}: "
                f"{scam_records.get(pair['record_a'], '')}"
            )
            lines.append(
                f"Record {pair['record_b']}: "
                f"{scam_records.get(pair['record_b'], '')}"
            )
    else:
        lines.append("No potentially similar pairs were identified.")

    add_class_section(
        lines, "SCAM CLASS DIVERSITY", diversity["scam"]
    )

    add_class_section(
        lines, "LEGITIMATE CLASS DIVERSITY",
        diversity["legitimate"]
    )

    lines.append("")
    lines.append("=" * 75)
    lines.append("AUDIT LIMITATIONS")
    lines.append("=" * 75)
    lines.append(
        "1. Similarity is based on token-set Jaccard similarity, "
        "not semantic understanding."
    )
    lines.append(
        "2. Candidate limits may prevent some pairs from being evaluated."
    )
    lines.append(
        "3. Vocabulary diversity is descriptive and does not measure "
        "real-world detection performance."
    )
    lines.append(
        "4. Similarity does not automatically indicate duplicate records "
        "or incorrect labels."
    )
    lines.append(
        "5. These audits do not establish the authenticity or provenance "
        "of dataset messages."
    )

    lines.append("")
    lines.append("DATA SAFETY")
    lines.append("Dataset modified: NO")
    lines.append("Production model modified: NO")
    lines.append("SQLite database modified: NO")

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(
        "\n".join(lines),
        encoding="utf-8"
    )

    print("\nREPORT SUMMARY")
    print("-" * 85)
    print(f"Dataset records: {diversity['total_records']}")
    print(f"Scam records: {similarity['scam_records']}")
    print(
        f"Potentially similar scam pairs: "
        f"{similarity['similar_pairs']}"
    )
    print(
        f"Scam vocabulary: {diversity['scam']['unique_words']} "
        f"unique informative words"
    )
    print(
        f"Legitimate vocabulary: "
        f"{diversity['legitimate']['unique_words']} "
        f"unique informative words"
    )

    print("\nReport saved to:")
    print(REPORT_PATH)
    print("\nDataset, model and database were not modified.")


if __name__ == "__main__":
    generate_report()
