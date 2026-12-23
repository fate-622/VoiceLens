import re
from collections import Counter


# =========================================================
# 1. Fillers: filled pauses and discourse fillers
# =========================================================

FILLERS = {
    "en": [
        "um", "uh", "erm", "er",
        "you know", "i mean", "well", "like"
    ],
    "ja": [
        "えー", "ええと", "えっと", "あの",
        "あのー", "まあ", "その", "なんか"
    ]
}


def detect_fillers(text, language):
    text = str(text or "")
    language = str(language).lower()

    terms = FILLERS.get(language, [])
    found = []

    for term in terms:
        if language == "en":
            pattern = r"(?<!\w)" + re.escape(term) + r"(?!\w)"
            matches = re.findall(pattern, text, flags=re.IGNORECASE)
        else:
            matches = re.findall(re.escape(term), text)

        found.extend(matches)

    return {
        "count": len(found),
        "items": "; ".join(found)
    }


# =========================================================
# 2. Repetitions: repeated words or expressions
# =========================================================

def detect_repetitions(text, language):
    text = str(text or "")
    language = str(language).lower()
    found = []

    if language == "en":
        # Examples: "very very", "the the"
        pattern = r"\b([A-Za-z]+)(?:\s+)\1\b"

        matches = re.findall(
            pattern,
            text,
            flags=re.IGNORECASE
        )

        found.extend(matches)

    elif language == "ja":
        # Detect adjacent duplicated expressions.
        # This is a heuristic and may include false positives.
        pattern = (
            r"([ぁ-んァ-ヶ一-龯A-Za-z0-9]{2,8})"
            r"\s*\1"
        )

        matches = re.findall(pattern, text)
        found.extend(matches)

    return {
        "count": len(found),
        "items": "; ".join(found)
    }


# =========================================================
# 3. Proper noun candidates
# =========================================================

def detect_proper_nouns(text, language):
    text = str(text or "")
    language = str(language).lower()
    found = []

    if language == "en":
        # Find capitalized word sequences.
        # The first word in a sentence is excluded where possible.
        pattern = r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b"

        matches = re.findall(pattern, text)

        for item in matches:
            words = item.split()

            # Multi-word capitalized expressions are retained.
            # Single capitalized words are only retained when
            # they do not appear at the beginning of a sentence.
            if len(words) > 1:
                found.append(item)
            else:
                start = text.find(item)

                if start > 0:
                    previous = text[:start].rstrip()

                    if previous and previous[-1] not in ".!?":
                        found.append(item)

    elif language == "ja":
        # Conservative Japanese named-entity candidate patterns.
        # These suffixes often occur in place names or organizations.
        patterns = [
            r"[一-龯]{2,8}(?:県|市|町|村|島|山|川|湖)",
            r"[一-龯ぁ-んァ-ヶ]{2,12}(?:大学|高校|中学校|会社|株式会社)",
            r"[一-龯]{2,6}(?:氏|さん)"
        ]

        for pattern in patterns:
            found.extend(re.findall(pattern, text))

    # Remove duplicates while preserving order.
    unique_items = list(dict.fromkeys(found))

    return {
        "count": len(unique_items),
        "items": "; ".join(unique_items)
    }


# =========================================================
# 4. Numerical expressions
# =========================================================

def detect_numbers(text, language):
    text = str(text or "")

    patterns = [
        # Arabic numbers, decimals, percentages and ranges.
        r"\d+(?:,\d{3})*(?:\.\d+)?%?",
        # Numbers with common English units.
        r"\d+(?:\.\d+)?\s*(?:km|cm|mm|kg|g|m|mph|km/h)",
        # Years and dates in common formats.
        r"\b(?:19|20)\d{2}\b",
    ]

    if language == "ja":
        patterns.extend([
            r"\d+(?:年|月|日|時|分|秒|人|個|回|円|キロメートル|メートル)",
            r"[一二三四五六七八九十百千万億]+(?:年|月|日|人|個|回|円)"
        ])

    found = []

    for pattern in patterns:
        found.extend(re.findall(
            pattern,
            text,
            flags=re.IGNORECASE
        ))

    unique_items = list(dict.fromkeys(found))

    return {
        "count": len(unique_items),
        "items": "; ".join(unique_items)
    }


# =========================================================
# 5. Analyze one text
# =========================================================

def analyze_text(text, language):
    language = str(language).lower()

    fillers = detect_fillers(text, language)
    repetitions = detect_repetitions(text, language)
    proper_nouns = detect_proper_nouns(text, language)
    numbers = detect_numbers(text, language)

    return {
        "filler_count": fillers["count"],
        "fillers": fillers["items"],

        "repetition_count": repetitions["count"],
        "repetitions": repetitions["items"],

        "proper_noun_count": proper_nouns["count"],
        "proper_nouns": proper_nouns["items"],

        "number_count": numbers["count"],
        "numbers": numbers["items"],
    }


# =========================================================
# 6. Analyze reference and hypothesis together
# =========================================================

def analyze_sample(reference, hypothesis, language):
    ref_result = analyze_text(reference, language)
    hyp_result = analyze_text(hypothesis, language)

    result = {}

    for key, value in ref_result.items():
        result[f"reference_{key}"] = value

    for key, value in hyp_result.items():
        result[f"hypothesis_{key}"] = value

    feature_names = [
        "filler",
        "repetition",
        "proper_noun",
        "number"
    ]

    for feature in feature_names:
        ref_count = ref_result[f"{feature}_count"]
        hyp_count = hyp_result[f"{feature}_count"]

        result[f"{feature}_count_difference"] = (
            hyp_count - ref_count
        )

    return result