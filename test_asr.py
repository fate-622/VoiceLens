
from modules.asr import VoiceRecognizer

recognizer = VoiceRecognizer(model_size="small")

audio_path = "data/raw/ja/ja_001.wav"

result = recognizer.transcribe(
    audio_path,
    language="ja"
)

print("\n日语识别结果：")
print(result["text"])

print("\n检测语言：", result["language"])
print("语言概率：", result["language_probability"])
