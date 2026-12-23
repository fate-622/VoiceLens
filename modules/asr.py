
from faster_whisper import WhisperModel


class VoiceRecognizer:

    def __init__(self, model_size="small"):

        print("正在加载 Whisper 模型，请稍候...")

        self.model = WhisperModel(
            model_size,
            device="cpu",
            compute_type="int8"
        )

        print("Whisper 模型加载完成！")

    def transcribe(self, audio_path, language=None):

        segments, info = self.model.transcribe(
            audio_path,
            language=language,
            beam_size=5
        )

        text = " ".join(
            segment.text.strip()
            for segment in segments
        )

        return {
            "text": text,
            "language": info.language,
            "language_probability": info.language_probability
        }
