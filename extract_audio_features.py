
import numpy as np
import pandas as pd
import soundfile as sf

from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent

ANNOTATION_FILE = (
    BASE_DIR / "data" / "annotations" / "fleurs_samples.csv"
)

OUTPUT_FILE = (
    BASE_DIR / "results" / "audio_features.csv"
)


def calculate_audio_features(audio_path, reference_text, language):

    audio, sample_rate = sf.read(audio_path)

    if audio.ndim == 2:
        audio = np.mean(audio, axis=1)

    audio = audio.astype(np.float32)

    duration = len(audio) / sample_rate

    text = str(reference_text).strip()
    character_count = len("".join(text.split()))

    chars_per_second = (
        character_count / duration if duration > 0 else None
    )

    if language == "en":
        word_count = len(text.split())
        words_per_minute = (
            word_count / duration * 60 if duration > 0 else None
        )
    else:
        word_count = None
        words_per_minute = None

    # 计算每 20 毫秒帧的 RMS 能量
    frame_length = int(sample_rate * 0.02)
    usable_length = len(audio) // frame_length * frame_length

    if usable_length > 0:

        frames = audio[:usable_length].reshape(
            -1, frame_length
        )

        rms = np.sqrt(np.mean(frames ** 2, axis=1))

        rms_db = 20 * np.log10(
            np.maximum(rms, 1e-10)
        )

        # 自适应阈值：第 90 百分位能量减去 30 dB
        reference_level = np.percentile(rms_db, 90)
        adaptive_threshold = reference_level - 30

        silence_ratio = np.mean(
            rms_db < adaptive_threshold
        )

    else:
        adaptive_threshold = None
        silence_ratio = None

    return {
        "duration_seconds": round(duration, 3),
        "character_count": character_count,
        "chars_per_second": round(chars_per_second, 3),
        "word_count": word_count,
        "words_per_minute": (
            round(words_per_minute, 3)
            if words_per_minute is not None
            else None
        ),
        "adaptive_threshold_db": (
            round(float(adaptive_threshold), 2)
            if adaptive_threshold is not None
            else None
        ),
        "silence_ratio": (
            round(float(silence_ratio), 4)
            if silence_ratio is not None
            else None
        )
    }


def main():

    df = pd.read_csv(ANNOTATION_FILE)
    results = []

    for _, row in df.iterrows():

        audio_id = row["audio_id"]
        language = row["language"]
        reference_text = row["reference_text"]

        audio_path = (
            BASE_DIR / "data" / "raw"
            / language / f"{audio_id}.wav"
        )

        if not audio_path.exists():
            print(f"找不到音频：{audio_path}")
            continue

        try:
            features = calculate_audio_features(
                audio_path,
                reference_text,
                language
            )

            results.append({
                "audio_id": audio_id,
                "language": language,
                **features
            })

            print(f"完成：{audio_id}")

        except Exception as e:
            print(f"处理失败：{audio_id}，原因：{e}")

    result_df = pd.DataFrame(results)

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    result_df.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    print("\n" + "=" * 50)
    print("自适应音频特征提取完成！")
    print("成功处理数量：", len(result_df))
    print("结果保存位置：", OUTPUT_FILE)

    if not result_df.empty:

        print("\n特征预览：")
        print(result_df.head().to_string(index=False))

        print("\n语言分组统计：")
        print(
            result_df.groupby("language")[
                [
                    "duration_seconds",
                    "chars_per_second",
                    "silence_ratio"
                ]
            ].mean().round(3)
        )


if __name__ == "__main__":
    main()
