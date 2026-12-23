
import numpy as np
import soundfile as sf
import pandas as pd

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

df = pd.read_csv(
    BASE_DIR / "data" / "annotations" / "fleurs_samples.csv"
)

# 每种语言抽取前 3 条
samples = (
    df.groupby("language", group_keys=False)
    .head(3)
)

for _, row in samples.iterrows():

    audio_id = row["audio_id"]
    language = row["language"]

    audio_path = (
        BASE_DIR / "data" / "raw"
        / language / f"{audio_id}.wav"
    )

    audio, sample_rate = sf.read(audio_path)

    if audio.ndim == 2:
        audio = np.mean(audio, axis=1)

    audio = audio.astype(np.float32)

    frame_length = int(sample_rate * 0.02)
    usable_length = len(audio) // frame_length * frame_length

    frames = audio[:usable_length].reshape(-1, frame_length)
    rms = np.sqrt(np.mean(frames ** 2, axis=1))

    # 避免 log10(0)
    rms_db = 20 * np.log10(np.maximum(rms, 1e-10))

    print("\n" + "=" * 50)
    print("音频：", audio_id)
    print("采样率：", sample_rate)
    print("最大振幅：", round(float(np.max(np.abs(audio))), 6))
    print("平均振幅：", round(float(np.mean(np.abs(audio))), 6))
    print("RMS dB 分位数：")
    print(
        pd.Series(rms_db)
        .quantile([0, 0.1, 0.25, 0.5, 0.75, 0.9, 1])
        .round(2)
        .to_string()
    )

    print("不同阈值下的低能量帧比例：")

    for threshold_db in [-60, -50, -40, -35, -30]:
        ratio = np.mean(rms_db < threshold_db)
        print(
            f"{threshold_db} dBFS: {ratio:.2%}"
        )
