import argparse
import csv
import shutil
import tempfile
from pathlib import Path

from datasets import load_dataset, Audio


# =========================
# Project configuration
# =========================

PROJECT_DIR = Path(__file__).resolve().parent

RAW_DIR = PROJECT_DIR / "data" / "raw"
ANNOTATION_DIR = PROJECT_DIR / "data" / "annotations"

OUTPUT_CSV = ANNOTATION_DIR / "fleurs_samples.csv"

DATASET_NAME = "google/fleurs"

LANGUAGES = {
    "en": "en_us",
    "ja": "ja_jp"
}

CSV_FIELDS = [
    "audio_id",
    "language",
    "dataset",
    "reference_text",
    "hypothesis_text",
    "duration_seconds",
    "filler",
    "proper_noun",
    "annotation_notes"
]


# =========================
# CSV utilities
# =========================

def load_existing_records():
    """Read existing metadata without deleting previous annotations."""

    if not OUTPUT_CSV.exists():
        return [], []

    with open(
        OUTPUT_CSV,
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        reader = csv.DictReader(file)
        old_fields = reader.fieldnames or CSV_FIELDS
        rows = list(reader)

    fields = list(old_fields)

    for field in CSV_FIELDS:
        if field not in fields:
            fields.append(field)

    return rows, fields


def save_records(rows, fields):
    """Save CSV atomically to reduce the risk of partial writes."""

    ANNOTATION_DIR.mkdir(parents=True, exist_ok=True)

    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8-sig",
        newline="",
        delete=False,
        dir=ANNOTATION_DIR,
        suffix=".tmp"
    ) as temp_file:

        writer = csv.DictWriter(
            temp_file,
            fieldnames=fields,
            extrasaction="ignore"
        )

        writer.writeheader()
        writer.writerows(rows)

        temp_path = Path(temp_file.name)

    temp_path.replace(OUTPUT_CSV)


# =========================
# Audio utilities
# =========================

def save_audio(audio_info, fallback_path, target_path):
    """
    Save the original audio bytes or copy an existing local audio file.
    Audio is not decoded, avoiding unnecessary audio backend dependencies.
    """

    audio_bytes = None
    audio_path = None

    if isinstance(audio_info, dict):
        audio_bytes = audio_info.get("bytes")
        audio_path = audio_info.get("path")

    if audio_bytes:
        target_path.write_bytes(audio_bytes)
        return

    source_path = audio_path or fallback_path

    if source_path:
        source_path = Path(source_path)

        if source_path.exists():
            shutil.copy2(source_path, target_path)
            return

    raise RuntimeError(
        "No accessible audio bytes or local audio path was returned."
    )


# =========================
# Dataset download
# =========================

def download_language(
    language,
    config_name,
    limit,
    split,
    overwrite=False
):

    print("\n" + "=" * 55)
    print(f"Language: {language}")
    print(f"FLEURS config: {config_name}")
    print(f"Split: {split}")
    print(f"Sample limit: {limit}")
    print("=" * 55)

    language_dir = RAW_DIR / language
    language_dir.mkdir(parents=True, exist_ok=True)

    existing_rows, csv_fields = load_existing_records()

    existing_ids = {
        row.get("audio_id", "")
        for row in existing_rows
    }

    dataset = load_dataset(
        DATASET_NAME,
        config_name,
        split=split,
        streaming=True
    )

    # Disable automatic audio decoding.
    dataset = dataset.cast_column(
        "audio",
        Audio(decode=False)
    )

    downloaded = 0
    skipped = 0

    for index, item in enumerate(dataset):

        if index >= limit:
            break

        audio_id = f"{language}_{index + 1:03d}"

        audio_path = language_dir / f"{audio_id}.wav"

        # Existing file and metadata are preserved by default.
        if (
            audio_path.exists()
            and audio_id in existing_ids
            and not overwrite
        ):
            skipped += 1
            continue

        try:
            save_audio(
                audio_info=item.get("audio"),
                fallback_path=item.get("path"),
                target_path=audio_path
            )

            duration = None

            num_samples = item.get("num_samples")

            if num_samples:
                # FLEURS audio is normally sampled at 16 kHz.
                duration = round(
                    float(num_samples) / 16000,
                    4
                )

            new_record = {
                "audio_id": audio_id,
                "language": language,
                "dataset": "FLEURS",
                "reference_text": item.get(
                    "transcription", ""
                ),
                "hypothesis_text": "",
                "duration_seconds": duration,
                "filler": "",
                "proper_noun": "",
                "annotation_notes": ""
            }

            # Update the matching row or append a new one.
            matched = False

            for row in existing_rows:
                if row.get("audio_id") == audio_id:
                    row.update(new_record)
                    matched = True
                    break

            if not matched:
                existing_rows.append(new_record)

            existing_ids.add(audio_id)
            downloaded += 1

            print(
                f"[Saved] {audio_id} "
                f"({downloaded} new files)"
            )

        except Exception as error:
            print(f"[Failed] {audio_id}: {error}")

    save_records(existing_rows, csv_fields)

    print("\nLanguage download finished.")
    print(f"Newly downloaded: {downloaded}")
    print(f"Skipped existing: {skipped}")
    print(f"Audio directory: {language_dir}")


# =========================
# Main
# =========================

def main():

    parser = argparse.ArgumentParser(
        description="Download selected Google FLEURS samples."
    )

    parser.add_argument(
        "--languages",
        nargs="+",
        choices=["en", "ja"],
        default=["en", "ja"],
        help="Languages to download."
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=30,
        help="Total number of initial samples per language."
    )

    parser.add_argument(
        "--split",
        choices=["train", "validation", "test"],
        default="validation",
        help="FLEURS dataset split."
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing audio and metadata."
    )

    args = parser.parse_args()

    if args.limit <= 0:
        raise ValueError("--limit must be greater than zero.")

    for language in args.languages:

        download_language(
            language=language,
            config_name=LANGUAGES[language],
            limit=args.limit,
            split=args.split,
            overwrite=args.overwrite
        )

    print("\nAll requested languages have been processed.")
    print(f"Metadata CSV: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()