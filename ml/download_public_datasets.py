
from pathlib import Path
import requests

BASE_DIR = Path(__file__).resolve().parent
DOWNLOAD_DIR = BASE_DIR / "external_sources" / "difraud"

REPOSITORY_URL = (
    "https://huggingface.co/datasets/"
    "difraud/difraud/resolve/main"
)

DOMAINS = ["sms", "phishing", "job_scams"]
SPLITS = ["train", "validation", "test"]


def download_file(url, destination):
    if destination.exists() and destination.stat().st_size > 0:
        print(f"[SKIPPED] Already exists: {destination.name}")
        return

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_file = destination.with_suffix(
        destination.suffix + ".part"
    )

    try:
        print(f"[DOWNLOADING] {destination}")

        with requests.get(
            url,
            stream=True,
            timeout=(20, 180)
        ) as response:
            response.raise_for_status()

            with temporary_file.open("wb") as file:
                for chunk in response.iter_content(
                    chunk_size=1024 * 1024
                ):
                    if chunk:
                        file.write(chunk)

        temporary_file.replace(destination)

        size_mb = destination.stat().st_size / (1024 * 1024)
        print(f"[SUCCESS] {size_mb:.2f} MB")

    except Exception:
        if temporary_file.exists():
            temporary_file.unlink()
        raise


def main():
    print("=" * 65)
    print("LINKSHIELD - PUBLIC DATASET DOWNLOAD")
    print("=" * 65)

    for domain in DOMAINS:
        for split in SPLITS:
            filename = f"{split}.jsonl"
            destination = DOWNLOAD_DIR / domain / filename

            url = (
                f"{REPOSITORY_URL}/"
                f"{domain}/{filename}?download=true"
            )

            try:
                download_file(url, destination)
            except Exception as error:
                print(f"[FAILED] {domain}/{filename}")
                print(f"Reason: {error}")
                print("Run the script again to retry.")
                return

    print("\nAll requested dataset files downloaded.")
    print("No original dataset, model or database was modified.")
    print("=" * 65)


if __name__ == "__main__":
    main()
