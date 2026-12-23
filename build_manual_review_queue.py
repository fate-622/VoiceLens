
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

asr_file = BASE_DIR / "data" / "annotations" / "asr_results.csv"
evaluation_file = BASE_DIR / "results" / "evaluation_results.csv"
annotation_file = BASE_DIR / "data" / "annotations" / "error_analysis.csv"

asr = pd.read_csv(asr_file)
evaluation = pd.read_csv(evaluation_file)
annotations = pd.read_csv(annotation_file)

# 获取已经人工核验过的音频 ID
reviewed_ids = set(annotations["audio_id"].dropna().unique())

# 合并识别文本和评价结果
df = pd.merge(
    asr,
    evaluation,
    on=["audio_id", "language"],
    how="inner",
    suffixes=("", "_evaluation")
)

# 按语言分别选取错误率最高的样本
queues = []

for language in ["en", "ja"]:

    subset = df[df["language"] == language].copy()

    metric = "WER" if language == "en" else "CER"

    subset = subset.dropna(subset=[metric])

    # 排除已经人工核验过的音频
    subset = subset[
        ~subset["audio_id"].isin(reviewed_ids)
    ]

    # 每种语言选择错误率最高的 5 条
    subset = subset.sort_values(
        metric,
        ascending=False
    ).head(5)

    subset["review_metric"] = metric
    subset["review_value"] = subset[metric]

    queues.append(subset)

queue = pd.concat(queues, ignore_index=True)

# 保留核验需要的字段
columns = [
    "audio_id",
    "language",
    "review_metric",
    "review_value",
    "reference_text",
    "hypothesis_text"
]

queue = queue[columns]

output_file = (
    BASE_DIR
    / "data"
    / "annotations"
    / "manual_review_queue.csv"
)

queue.to_csv(
    output_file,
    index=False,
    encoding="utf-8-sig"
)

print("人工核验清单生成成功！")
print("待核验数量：", len(queue))
print("\n待核验样本：")
print(queue.to_string(index=False))
print("\n保存位置：", output_file)
