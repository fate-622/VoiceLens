
import re
from jiwer import wer, cer


def normalize_text(text, language):
    """
    基础文本规范化。
    英语：统一小写，去除常见标点。
    日语：保留日文字符，去除空白和常见标点。
    """

    text = text.strip()

    if language == "en":
        text = text.lower()
        text = re.sub(r"[^\w\s]", "", text)
        text = re.sub(r"\s+", " ", text)

    elif language == "ja":
        text = re.sub(r"\s+", "", text)
        text = re.sub(
            r"[、。！？「」『』（）()・，,.!?]",
            "",
            text
        )

    return text


def calculate_metrics(reference, hypothesis, language):

    reference = normalize_text(reference, language)
    hypothesis = normalize_text(hypothesis, language)

    if not reference or not hypothesis:
        return {
            "WER": None,
            "CER": None
        }

    # 日语没有稳定的空格分词，因此这里使用字符级序列计算
    if language == "ja":
        reference_tokens = list(reference)
        hypothesis_tokens = list(hypothesis)

        # 使用 jiwer 的 CER 计算字符错误率
        character_error_rate = cer(
            reference,
            hypothesis
        )

        return {
            "WER": None,
            "CER": round(character_error_rate, 4)
        }

    return {
        "WER": round(wer(reference, hypothesis), 4),
        "CER": round(cer(reference, hypothesis), 4)
    }
