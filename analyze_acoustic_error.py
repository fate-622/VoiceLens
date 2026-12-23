
import pandas as pd
import plotly.express as px
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

feature_file = BASE_DIR / "results" / "audio_features.csv"
evaluation_file = BASE_DIR / "results" / "evaluation_results.csv"

features = pd.read_csv(feature_file)
evaluation = pd.read_csv(evaluation_file)

df = pd.merge(
    features,
    evaluation,
    on=["audio_id", "language"],
    how="inner"
)

print("数据合并完成！")
print("合并后样本数量：", len(df))

output_dir = BASE_DIR / "results" / "acoustic_analysis"
output_dir.mkdir(parents=True, exist_ok=True)

merged_file = BASE_DIR / "results" / "acoustic_error_merged.csv"
df.to_csv(merged_file, index=False, encoding="utf-8-sig")

feature_columns = [
    "duration_seconds",
    "silence_ratio",
    "words_per_minute"
]

all_correlations = []

for language in ["en", "ja"]:

    language_df = df[df["language"] == language].copy()

    if language == "en":
        error_column = "WER"
        language_name = "English"
    else:
        error_column = "CER"
        language_name = "Japanese"

    print("\n" + "=" * 50)
    print(language_name, "分析")
    print("=" * 50)

    print("原始样本数量：", len(language_df))
    print("错误率有效数量：", language_df[error_column].notna().sum())

    for feature in feature_columns:

        # 每个特征单独筛选，不相互影响
        valid_df = language_df[
            [feature, error_column, "audio_id"]
        ].dropna().copy()

        print(
            f"\n{feature} 有效样本数：",
            len(valid_df)
        )

        if len(valid_df) < 3:
            print("有效样本不足，跳过相关性分析。")
            continue

        pearson_value = valid_df[feature].corr(
            valid_df[error_column],
            method="pearson"
        )

        spearman_value = valid_df[feature].corr(
            valid_df[error_column],
            method="spearman"
        )

        all_correlations.append({
            "language": language,
            "error_metric": error_column,
            "feature": feature,
            "pearson_correlation": pearson_value,
            "spearman_correlation": spearman_value,
            "sample_size": len(valid_df)
        })

        print(
            f"Pearson: {pearson_value:.4f}"
        )
        print(
            f"Spearman: {spearman_value:.4f}"
        )

        fig = px.scatter(
            valid_df,
            x=feature,
            y=error_column,
            hover_name="audio_id",
            title=f"{language_name}: {feature} vs {error_column}"
        )

        fig.update_layout(
            template="plotly_white",
            title_x=0.5
        )

        chart_file = (
            output_dir
            / f"{language}_{feature}_vs_{error_column}.html"
        )

        fig.write_html(chart_file)

correlation_df = pd.DataFrame(all_correlations)

correlation_file = output_dir / "correlation_results.csv"

correlation_df.to_csv(
    correlation_file,
    index=False,
    encoding="utf-8-sig"
)

print("\n分析完成！")
print("合并数据：", merged_file)
print("相关性结果：", correlation_file)

print("\n相关性结果汇总：")
print(correlation_df.to_string(index=False))
