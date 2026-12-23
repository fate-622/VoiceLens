
import os
import csv
import soundfile as sf

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

CSV_PATH = os.path.join(
    BASE_DIR,
    "data",
    "annotations",
    "fleurs_samples.csv"
)

LANGUAGES = ["en", "ja"]

print("=" * 50)
print("VoiceLens - FLEURS 数据检查")
print("=" * 50)

if not os.path.exists(CSV_PATH):
    raise FileNotFoundError(
        "找不到 fleurs_samples.csv，请先完成数据下载。"
    )

with open(CSV_PATH, "r", encoding="utf-8-sig") as file:
    records = list(csv.DictReader(file))

print(f"\n标注记录总数：{len(records)}")

for language in LANGUAGES:

    audio_dir = os.path.join(
        BASE_DIR, "data", "raw", language
    )

    language_records = [
        item for item in records
        if item["language"] == language
    ]

    print(f"\n--- {language.upper()} ---")
    print(f"标注记录：{len(language_records)}")

    valid_count = 0

    for item in language_records:

        audio_id = item["audio_id"]
        audio_path = os.path.join(
            audio_dir, f"{audio_id}.wav"
        )

        if not os.path.exists(audio_path):
            print(f"[缺失] {audio_id}")
            continue

        try:
            info = sf.info(audio_path)

            if info.samplerate <= 0 or info.frames <= 0:
                print(f"[异常] {audio_id}")
                continue

            if not item["reference_text"].strip():
                print(f"[缺少转写文本] {audio_id}")
                continue

            valid_count += 1

        except Exception as error:
            print(f"[读取失败] {audio_id}: {error}")

    print(f"有效音频：{valid_count}/{len(language_records)}")

print("\n检查结束。")
