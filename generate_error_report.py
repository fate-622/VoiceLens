
import pandas as pd
from pathlib import Path

# 项目路径
BASE_DIR = Path(__file__).resolve().parent

ASR_FILE = BASE_DIR / "data" / "annotations" / "asr_results.csv"
EVAL_FILE = BASE_DIR / "results" / "evaluation_results.csv"
OUTPUT_DIR = BASE_DIR / "results"

# 读取数据
asr_df = pd.read_csv(ASR_FILE)
eval_df = pd.read_csv(EVAL_FILE)

# 合并 ASR 转写与评估结果
df = pd.merge(
    asr_df,
    eval_df,
    on="audio_id",
    how="left",
    suffixes=("", "_eval")
)

# 统一错误率字段
for column in ["WER", "CER"]:
    if column in df.columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

# 根据语言选择主要错误率
df["primary_error_rate"] = df.apply(
    lambda row: row["WER"]
    if row["language"] == "en"
    else row["CER"],
    axis=1
)

# 按错误率从高到低排序
df = df.sort_values(
    by="primary_error_rate",
    ascending=False
)

# 生成待人工检查清单
review_df = df[
    [
        "audio_id",
        "language",
        "reference_text",
        "hypothesis_text",
        "primary_error_rate"
    ]
].copy()

review_df["review_status"] = "pending"
review_df["error_type"] = ""
review_df["review_notes"] = ""

# 保存完整报告
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

output_file = OUTPUT_DIR / "error_review_report.csv"
review_df.to_csv(
    output_file,
    index=False,
    encoding="utf-8-sig"
)

# 输出语言层面的平均错误率
summary = df.groupby("language")[
    "primary_error_rate"
].mean()

print("\n===== Error Analysis Summary =====")

for language, rate in summary.items():
    print(f"{language}: {rate:.2%}")

print("\n待人工检查样本：")
print(review_df.head(10).to_string(index=False))

print(f"\n报告已保存至：{output_file}")
