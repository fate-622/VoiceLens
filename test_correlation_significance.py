
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

file_path = (
    BASE_DIR
    / "results"
    / "acoustic_error_merged.csv"
)

df = pd.read_csv(file_path)

features = [
    "duration_seconds",
    "silence_ratio",
    "words_per_minute"
]

results = []

for language in ["en", "ja"]:

    language_df = df[df["language"] == language]

    error_column = "WER" if language == "en" else "CER"

    print("\n", "=" * 45)
    print("语言：", language)
    print("错误率指标：", error_column)
    print("=" * 45)

    for feature in features:

        valid_df = language_df[
            [feature, error_column]
        ].dropna()

        if len(valid_df) < 3:
            print(f"\n{feature}：有效样本不足，跳过")
            continue

        pearson_r, pearson_p = pearsonr(
            valid_df[feature],
            valid_df[error_column]
        )

        spearman_r, spearman_p = spearmanr(
            valid_df[feature],
            valid_df[error_column]
        )

        results.append({
            "language": language,
            "error_metric": error_column,
            "feature": feature,
            "sample_size": len(valid_df),
            "pearson_r": pearson_r,
            "pearson_p": pearson_p,
            "spearman_r": spearman_r,
            "spearman_p": spearman_p
        })

        print(f"\n特征：{feature}")
        print(f"Pearson r = {pearson_r:.4f}")
        print(f"Pearson p = {pearson_p:.4f}")
        print(f"Spearman r = {spearman_r:.4f}")
        print(f"Spearman p = {spearman_p:.4f}")

        if pearson_p < 0.05:
            print("Pearson 检验：达到 0.05 显著性水平")
        else:
            print("Pearson 检验：未达到 0.05 显著性水平")

output = pd.DataFrame(results)

save_path = (
    BASE_DIR
    / "results"
    / "acoustic_analysis"
    / "correlation_significance.csv"
)

output.to_csv(
    save_path,
    index=False,
    encoding="utf-8-sig"
)

print("\n结果已保存：", save_path)
