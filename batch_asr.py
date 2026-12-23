
import os
import csv
from modules.asr import VoiceRecognizer

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

INPUT_CSV = os.path.join(
    BASE_DIR, "data", "annotations", "fleurs_samples.csv"
)

OUTPUT_CSV = os.path.join(
    BASE_DIR, "data", "annotations", "asr_results.csv"
)

LANGUAGES = {
    "en": "en",
    "ja": "ja"
}

# 加载模型，只加载一次
recognizer = VoiceRecognizer(model_size="small")

with open(INPUT_CSV, "r", encoding="utf-8-sig") as file:
    records = list(csv.DictReader(file))

for index, item in enumerate(records, start=1):

    language = item["language"]
    audio_id = item["audio_id"]

    audio_path = os.path.join(
        BASE_DIR,
        "data",
        "raw",
        language,
        f"{audio_id}.wav"
    )

    print(f"\n[{index}/{len(records)}] 正在识别：{audio_id}")

    if not os.path.exists(audio_path):
        print("音频文件不存在，跳过。")
        item["hypothesis_text"] = ""
        continue

    try:
        result = recognizer.transcribe(
            audio_path,
            language=LANGUAGES[language]
        )

        item["hypothesis_text"] = result["text"]
        print("识别结果：", result["text"])

    except Exception as error:
        print("识别失败：", error)
        item["hypothesis_text"] = ""

    item["detected_language"] = (
        result["language"] if "result" in locals()
        and item["hypothesis_text"] else ""
    )

    # 每处理一条就保存，避免中途退出丢失全部结果
    fieldnames = list(item.keys())

    with open(
        OUTPUT_CSV,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as output_file:
        writer = csv.DictWriter(
            output_file,
            fieldnames=fieldnames
        )
        writer.writeheader()
        writer.writerows(records[:index])

print("\n批量识别完成！")
print("结果文件：", OUTPUT_CSV)
