
import os
import csv
import shutil
import soundfile as sf
from io import BytesIO
from datasets import load_dataset, Audio

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

LANGUAGES = {
    "en": "en_us",
    "ja": "ja_jp"
}

SAMPLE_COUNT = 30

records = []

for language, config in LANGUAGES.items():

    print(f"\n正在处理：{language}")

    audio_dir = os.path.join(
        BASE_DIR, "data", "raw", language
    )
    os.makedirs(audio_dir, exist_ok=True)

    # 加载数据，并关闭自动音频解码
    dataset = load_dataset(
        "google/fleurs",
        config,
        split=f"test[:{SAMPLE_COUNT}]"
    )

    dataset = dataset.cast_column(
        "audio",
        Audio(decode=False)
    )

    for index, item in enumerate(dataset):

        audio_id = f"{language}_{index + 1:03d}"
        output_path = os.path.join(
            audio_dir, f"{audio_id}.wav"
        )

        audio_info = item["audio"]
        audio_bytes = audio_info["bytes"]
        audio_path = audio_info["path"]

        # 优先使用原始文件，避免不必要的解码
        if audio_path and os.path.isfile(audio_path):
            shutil.copy2(audio_path, output_path)
            duration = sf.info(output_path).duration

        elif audio_bytes:
            audio_array, sample_rate = sf.read(
                BytesIO(audio_bytes)
            )
            sf.write(output_path, audio_array, sample_rate)
            duration = len(audio_array) / sample_rate

        else:
            raise ValueError(
                f"找不到音频文件：{audio_id}"
            )

        records.append({
            "audio_id": audio_id,
            "language": language,
            "dataset": "FLEURS",
            "reference_text": item["transcription"],
            "hypothesis_text": "",
            "duration_seconds": round(duration, 2),
            "filler": "",
            "proper_noun": "",
            "annotation_notes": ""
        })

        print(f"已保存：{audio_id}.wav")

# 保存新的数据标注表，不覆盖原始模板
csv_path = os.path.join(
    BASE_DIR,
    "data",
    "annotations",
    "fleurs_samples.csv"
)

fieldnames = [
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

with open(
    csv_path,
    "w",
    newline="",
    encoding="utf-8-sig"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=fieldnames
    )
    writer.writeheader()
    writer.writerows(records)

print("\n==============================")
print(f"下载完成！共保存 {len(records)} 条音频")
print(f"标注表：{csv_path}")
print("==============================")
