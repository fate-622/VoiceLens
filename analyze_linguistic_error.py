import os
import warnings
import pandas as pd
import numpy as np

from scipy.stats import pearsonr, spearmanr


# =========================
# 1. 路径设置
# =========================

FEATURE_FILE = "results/linguistic_features.csv"
EVALUATION_FILE = "results/evaluation_results.csv"

OUTPUT_DIR = "results/linguistic_analysis"

os.makedirs(OUTPUT_DIR, exist_ok=True)


# =========================
# 2. 读取数据
# =========================

def load_data():

    if not os.path.exists(FEATURE_FILE):
        raise FileNotFoundError(
            f"找不到语言特征文件：{FEATURE_FILE}\n"
            "请先运行 analyze_linguistic_features.py"
        )

    if not os.path.exists(EVALUATION_FILE):
        raise FileNotFoundError(
            f"找不到评估文件：{EVALUATION_FILE}"
        )

    features = pd.read_csv(FEATURE_FILE)
    evaluation = pd.read_csv(EVALUATION_FILE)

    required = ["audio_id", "language"]

    for col in required:
        if col not in features.columns:
            raise ValueError(
                f"语言特征文件缺少字段：{col}"
            )

        if col not in evaluation.columns:
            raise ValueError(
                f"评估文件缺少字段：{col}"
            )

    if features.empty or evaluation.empty:
        raise ValueError("输入 CSV 为空，请检查数据文件。")

    return features, evaluation


# =========================
# 3. 合并数据
# =========================

def merge_data(features, evaluation):

    merged = pd.merge(
        features,
        evaluation,
        on=["audio_id", "language"],
        how="inner",
        suffixes=("_feature", "_eval")
    )

    if merged.empty:
        raise ValueError(
            "两个文件没有匹配的音频记录。"
            "请检查 audio_id 和 language 是否一致。"
        )

    return merged


# =========================
# 4. 确定错误率指标
# =========================

def get_error_metric(language, data):

    language = str(language).lower()

    if language.startswith("en"):
        candidates = ["wer", "WER"]

    elif language.startswith("ja"):
        candidates = ["cer", "CER"]

    else:
        return None

    for col in candidates:
        if col in data.columns:
            return col

    return None


# =========================
# 5. 计算相关性
# =========================

def calculate_correlations(data):

    results = []

    excluded = {
        "audio_id",
        "language",
        "wer",
        "WER",
        "cer",
        "CER"
    }

    # 只分析语言特征中的数值变量
    numeric_columns = data.select_dtypes(
        include=[np.number]
    ).columns.tolist()

    feature_columns = [
        col for col in numeric_columns
        if col not in excluded
    ]

    if not feature_columns:
        raise ValueError(
            "没有找到可用于相关性分析的数值型语言特征。"
            "请检查 linguistic_features.csv 的字段。"
        )

    for language in data["language"].dropna().unique():

        subset = data[
            data["language"] == language
        ].copy()

        metric = get_error_metric(language, subset)

        if metric is None:
            warnings.warn(
                f"{language} 没有找到对应的 WER/CER 指标，跳过。"
            )
            continue

        for feature in feature_columns:

            valid = subset[
                [feature, metric]
            ].replace(
                [np.inf, -np.inf],
                np.nan
            ).dropna()

            if len(valid) < 3:
                continue

            # 常数变量无法计算相关系数
            if (
                valid[feature].nunique() < 2
                or valid[metric].nunique() < 2
            ):
                continue

            x = valid[feature]
            y = valid[metric]

            pearson_r, pearson_p = pearsonr(x, y)
            spearman_r, spearman_p = spearmanr(x, y)

            results.append({
                "language": language,
                "feature": feature,
                "error_metric": metric,
                "sample_size": len(valid),
                "pearson_r": pearson_r,
                "pearson_p": pearson_p,
                "spearman_r": spearman_r,
                "spearman_p": spearman_p
            })

    return pd.DataFrame(results)


# =========================
# 6. 多重检验校正
# =========================

def apply_bonferroni(results):

    if results.empty:
        return results

    results = results.copy()

    # 分别对 Pearson 和 Spearman 检验进行校正
    for p_col in ["pearson_p", "spearman_p"]:

        total = results[p_col].notna().sum()

        if total == 0:
            continue

        results[p_col + "_adjusted"] = (
            results[p_col] * total
        ).clip(upper=1.0)

        results[p_col + "_significant"] = (
            results[p_col + "_adjusted"] < 0.05
        )

    return results


# =========================
# 7. 生成简要结论
# =========================

def generate_summary(results):

    if results.empty:
        return pd.DataFrame([{
            "message": "没有足够的数据计算相关性。"
        }])

    summaries = []

    for language in results["language"].unique():

        subset = results[
            results["language"] == language
        ]

        for _, row in subset.iterrows():

            summaries.append({
                "language": language,
                "feature": row["feature"],
                "error_metric": row["error_metric"],
                "sample_size": row["sample_size"],
                "pearson_r": row["pearson_r"],
                "pearson_p_adjusted": row.get(
                    "pearson_p_adjusted", np.nan
                ),
                "spearman_r": row["spearman_r"],
                "spearman_p_adjusted": row.get(
                    "spearman_p_adjusted", np.nan
                )
            })

    return pd.DataFrame(summaries)


# =========================
# 8. 主程序
# =========================

def main():

    print("=" * 55)
    print("VoiceLens - Linguistic Feature Association Analysis")
    print("=" * 55)

    print("\n[1/5] Loading data...")

    features, evaluation = load_data()

    print(f"Language feature records: {len(features)}")
    print(f"Evaluation records: {len(evaluation)}")

    print("\n[2/5] Merging datasets...")

    merged = merge_data(features, evaluation)

    merged_path = os.path.join(
        OUTPUT_DIR,
        "linguistic_error_merged.csv"
    )

    merged.to_csv(
        merged_path,
        index=False,
        encoding="utf-8-sig"
    )

    print(f"Merged records: {len(merged)}")

    print("\n[3/5] Calculating correlations...")

    correlations = calculate_correlations(merged)

    print(f"Correlation records: {len(correlations)}")

    print("\n[4/5] Applying Bonferroni correction...")

    correlations = apply_bonferroni(correlations)

    correlation_path = os.path.join(
        OUTPUT_DIR,
        "linguistic_error_correlations.csv"
    )

    correlations.to_csv(
        correlation_path,
        index=False,
        encoding="utf-8-sig"
    )

    print("\n[5/5] Generating summary...")

    summary = generate_summary(correlations)

    summary_path = os.path.join(
        OUTPUT_DIR,
        "linguistic_error_summary.csv"
    )

    summary.to_csv(
        summary_path,
        index=False,
        encoding="utf-8-sig"
    )

    print("\nAnalysis completed.")

    print("\nGenerated files:")
    print(merged_path)
    print(correlation_path)
    print(summary_path)

    if not correlations.empty:
        print("\nCorrelation results:")
        print(
            correlations[
                [
                    "language",
                    "feature",
                    "error_metric",
                    "sample_size",
                    "pearson_r",
                    "pearson_p"
                ]
            ].to_string(index=False)
        )


if __name__ == "__main__":
    main()