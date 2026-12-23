
import os
import csv
from modules.evaluation import calculate_metrics

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

INPUT_CSV = os.path.join(
    BASE_DIR,
    "data",
    "annotations",
    "asr_results.csv"
)

OUTPUT_CSV = os.path.join(
    BASE_DIR,
    "results",
    "evaluation_results.csv"
)

os.makedirs(
    os.path.dirname(OUTPUT_CSV),
    exist_ok=True
)

with open(INPUT_CSV, "r", encoding="utf-8-sig") as file:
    records = list(csv.DictReader(file))

results = []

for item in records:

    language = item["language"]
    reference = item["reference_text"]
    hypothesis = item["hypothesis_text"]

    metrics = calculate_metrics(
        reference,
        hypothesis,
        language
    )

    results.append({
        "audio_id": item["audio_id"],
        "language": language,
        "WER": metrics["WER"],
        "CER": metrics["CER"]
    })

    print(
        item["audio_id"],
        "WER:", metrics["WER"],
        "CER:", metrics["CER"]
    )

with open(
    OUTPUT_CSV,
    "w",
    newline="",
    encoding="utf-8-sig"
) as file:

    fieldnames = [
        "audio_id",
        "language",
        "WER",
        "CER"
    ]

    writer = csv.DictWriter(
        file,
        fieldnames=fieldnames
    )

    writer.writeheader()
    writer.writerows(results)

print("\n评估完成！")
print("结果保存至：", OUTPUT_CSV)
