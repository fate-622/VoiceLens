# Research Methodology

## 1. Research Design

VoiceLens is an independent computational linguistics project that investigates the relationship between linguistic and acoustic characteristics and Automatic Speech Recognition (ASR) performance.

The current study focuses on English and Japanese speech data. It combines automatic speech recognition, linguistic feature extraction, acoustic feature analysis, ASR evaluation, and manual error annotation.

The research follows a data-driven and exploratory approach.

The main research questions are:

1. How does ASR performance differ between English and Japanese in the selected dataset?
2. What types of recognition errors occur in the two languages?
3. Are linguistic features, such as fillers, repetitions, proper nouns, and numerical expressions, associated with ASR errors?
4. Are acoustic characteristics, such as audio duration and low-energy frame ratio, associated with recognition performance?

## 2. Dataset

The project uses samples from the Google FLEURS multilingual speech dataset.

The current experimental dataset contains 60 audio samples:

| Language | Dataset Configuration | Number of Samples |
|---|---|---:|
| English | en_us | 30 |
| Japanese | ja_jp | 30 |
| Total | | 60 |

The dataset provides audio recordings and corresponding reference transcriptions.

The original audio files are stored locally and are not included in the public repository.

Dataset source: [Google FLEURS](https://huggingface.co/datasets/google/fleurs)

The dataset is distributed under the CC-BY-4.0 license. Users should follow the original dataset's attribution requirements when reusing its materials.

## 3. Automatic Speech Recognition

Faster-Whisper is used as the ASR engine.

The current implementation uses:

- Model: Whisper Small
- Device: CPU
- Compute type: INT8
- Beam size: 5

The system processes audio files individually and in batches.

For each recording, the system stores the predicted transcription, detected language, and language probability.

The language probability is a model output and should not be interpreted as transcription accuracy.

## 4. ASR Evaluation

The project uses Word Error Rate (WER) and Character Error Rate (CER) to evaluate transcription performance.

### 4.1 Word Error Rate

WER measures the proportion of word-level substitutions, deletions, and insertions:

WER = (S + D + I) / N

Where:

- S = Number of substitutions
- D = Number of deletions
- I = Number of insertions
- N = Number of words in the reference transcription

WER is used as the primary evaluation metric for English.

### 4.2 Character Error Rate

CER measures transcription errors at the character level:

CER = (S + D + I) / N

In this case, N represents the number of characters in the reference transcription.

CER is calculated for both English and Japanese.

### 4.3 Aggregation

The current English WER and CER results are calculated for individual samples and then averaged across the corresponding language group.

These are macro-averaged sample-level results rather than corpus-level metrics calculated by concatenating all transcripts.

Japanese evaluation focuses on CER because word segmentation conventions introduce additional complexity.

## 5. Acoustic Feature Extraction

Audio characteristics are extracted using Python audio-processing libraries, including SoundFile and NumPy.

The current implementation extracts:

- Audio duration
- Character count
- Characters per second
- Word count, where available
- Words per minute, where available
- Low-energy frame ratio

The low-energy frame ratio is estimated using short-time RMS energy.

The audio is divided into frames of approximately 20 milliseconds. A relative energy threshold is calculated using the 90th percentile of frame energy minus 30 dB.

Frames below this threshold are counted as low-energy frames.

This measure is a heuristic indicator of low-energy regions. It is not equivalent to validated voice activity detection (VAD) or manually annotated speech pauses.

Japanese word-level speed is not calculated because a dedicated Japanese word segmentation process has not yet been implemented.

## 6. Linguistic Feature Extraction

The project implements rule-based linguistic feature extraction.

The current feature categories include:

### 6.1 Fillers

Examples include:

- English: um, uh, erm, you know
- Japanese: えー, ええと, あの, なんか

### 6.2 Repetitions

The system identifies selected patterns of repeated words or character sequences.

### 6.3 Proper-Noun Candidates

English proper-noun candidates are identified using capitalization patterns.

Japanese candidates are identified using selected lexical and suffix-based rules.

These are candidate extraction methods rather than comprehensive named entity recognition systems.

### 6.4 Numerical Expressions

The system identifies numerical expressions, including Arabic numerals, percentages, dates, and selected measurement units.

The extracted features are compared between reference transcriptions and ASR hypotheses.

Because the extraction methods are rule-based, the outputs may contain false positives and false negatives.

## 7. Manual Error Annotation

Manual annotation is used to examine selected ASR errors in greater detail.

The annotation records include:

- Audio ID
- Language
- Error type
- Reference transcription
- ASR hypothesis
- Reference span
- Hypothesis span
- Review status
- Annotation notes

The current error categories include:

- Homophone substitution
- Kanji substitution
- Lexical substitution
- Semantic substitution
- Script variation
- Normalization variation

The review process distinguishes between text-level inspection and audio-verified annotation.

This distinction helps prevent uncertain cases from being treated as confirmed recognition errors.

## 8. Statistical Analysis

Pearson correlation and Spearman rank correlation are used to explore relationships between selected features and ASR error rates.

The analysis is conducted separately by language:

- English: WER
- Japanese: CER

Bonferroni correction is applied when conducting multiple correlation tests.

The statistical analysis is exploratory. Correlation coefficients are not interpreted as evidence of causal relationships.

## 9. Software and Tools

The project uses the following technologies:

| Tool | Purpose |
|---|---|
| Python | Main programming language |
| Faster-Whisper | Automatic speech recognition |
| Pandas | Data processing |
| NumPy | Numerical computation |
| SciPy | Statistical analysis |
| SoundFile | Audio file processing |
| JiWER | ASR evaluation |
| Streamlit | Interactive dashboard |
| Plotly | Data visualization |

## 10. Reproducibility

The project stores intermediate and final outputs in CSV format.

Important outputs include:

- ASR transcription results
- Evaluation results
- Acoustic feature records
- Linguistic feature records
- Manual error annotations
- Statistical analysis results

The analysis scripts are organized separately from the interactive dashboard to support reproducibility and future extension.