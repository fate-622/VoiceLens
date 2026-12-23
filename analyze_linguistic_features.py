from pathlib import Path
import pandas as pd

from modules.linguistic_features import analyze_sample


# =========================================================
# 1. File paths
# =========================================================

BASE_DIR = Path(__file__).resolve().parent

INPUT_FILE = (
    BASE_DIR
    / "data"
    / "annotations"
    / "asr_results.csv"
)

OUTPUT_DIR = BASE_DIR / "results"

OUTPUT_FILE = OUTPUT_DIR / "linguistic_features.csv"
SUMMARY_FILE = OUTPUT_DIR / "linguistic_feature_summary.csv"


# =========================================================
# 2. Load data
# =========================================================

def main():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input file not found: {INPUT_FILE}"
        )

    df = pd.read_csv(
        INPUT_FILE,
        encoding="utf-8-sig"
    )

    required_columns = [
        "audio_id",
        "language",
        "reference_text",
        "hypothesis_text"
    ]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    df = df.copy()

    df["audio_id"] = df["audio_id"].astype(str)
    df["language"] = (
        df["language"].astype(str).str.lower().str.strip()
    )

    # Only English and Japanese are supported in this version.
    df = df[df["language"].isin(["en", "ja"])].copy()

    print(f"Loaded {len(df)} samples.")

    # =====================================================
    # 3. Extract linguistic features
    # =====================================================

    records = []

    for _, row in df.iterrows():

        audio_id = row["audio_id"]
        language = row["language"]

        reference = (
            "" if pd.isna(row["reference_text"])
            else str(row["reference_text"])
        )

        hypothesis = (
            "" if pd.isna(row["hypothesis_text"])
            else str(row["hypothesis_text"])
        )

        features = analyze_sample(
            reference=reference,
            hypothesis=hypothesis,
            language=language
        )

        record = {
            "audio_id": audio_id,
            "language": language,
            "reference_text": reference,
            "hypothesis_text": hypothesis,
        }

        record.update(features)
        records.append(record)

        print(f"Processed: {audio_id}")

    result_df = pd.DataFrame(records)

    # =====================================================
    # 4. Export sample-level results
    # =====================================================

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    result_df.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    print("\nSample-level results saved:")
    print(OUTPUT_FILE)

    # =====================================================
    # 5. Generate language-level summary
    # =====================================================

    count_columns = [
        "reference_filler_count",
        "hypothesis_filler_count",
        "reference_repetition_count",
        "hypothesis_repetition_count",
        "reference_proper_noun_count",
        "hypothesis_proper_noun_count",
        "reference_number_count",
        "hypothesis_number_count",
    ]

    summary = (
        result_df
        .groupby("language")[count_columns]
        .agg(["mean", "sum"])
        .reset_index()
    )

    summary.columns = [
        "_".join(str(x) for x in col if x)
        if isinstance(col, tuple)
        else str(col)
        for col in summary.columns
    ]

    summary.to_csv(
        SUMMARY_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    print("\nLanguage-level summary saved:")
    print(SUMMARY_FILE)

    print("\nAnalysis completed.")
    print(f"Total samples: {len(result_df)}")
    print(f"Languages: {result_df['language'].nunique()}")


if __name__ == "__main__":
    main()