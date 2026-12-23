# VoiceLens
### A Multilingual Speech Data Quality and Linguistic Analysis Platform

VoiceLens is a computational linguistics project designed to investigate how linguistic and acoustic characteristics are associated with Automatic Speech Recognition (ASR) performance.

The project currently focuses on English and Japanese speech data. It combines speech recognition, linguistic feature extraction, acoustic analysis, ASR evaluation, and manual error annotation in an interactive research dashboard.

## 1. Research Questions

- How does ASR performance differ between English and Japanese in the selected dataset?
- What types of recognition errors occur in multilingual speech transcription?
- Are linguistic features, such as fillers, repetitions, proper nouns, and numbers, associated with ASR error rates?
- Are acoustic characteristics, such as audio duration and low-energy frame ratio, associated with recognition performance?

## 2. Key Features

| Module | Description |
|---|---|
| Speech Recognition | Transcribes English and Japanese audio using Faster-Whisper |
| Batch Processing | Processes multiple audio files and exports transcription results |
| ASR Evaluation | Calculates WER and CER |
| Acoustic Analysis | Extracts duration, speech-related measurements, and low-energy frame ratio |
| Linguistic Analysis | Identifies fillers, repetitions, proper-noun candidates, and numerical expressions |
| Error Analysis | Organizes and categorizes recognition errors |
| Manual Annotation | Supports human review and annotation of ASR errors |
| Research Dashboard | Visualizes recognition performance and exploratory statistical findings |

## 3. Dataset

The current prototype uses samples from Google FLEURS:

- English: `en_us`
- Japanese: `ja_jp`
- Current sample size: 60 audio samples
- 30 samples per language

Dataset source: [Google FLEURS](https://huggingface.co/datasets/google/fleurs)

Please refer to the dataset's CC-BY-4.0 license and attribution requirements.

Raw audio files are not included in this repository.

## 4. Technology Stack

- Python
- Faster-Whisper
- Streamlit
- Pandas and NumPy
- SciPy
- SoundFile
- Plotly
- JiWER

## 5. Evaluation Metrics

- Word Error Rate (WER): used for English evaluation.
- Character Error Rate (CER): used for English and Japanese character-level evaluation.

English and Japanese results should be interpreted with consideration of their different writing systems and evaluation conventions.

## 6. Preliminary Findings

Based on the current 60-sample experiment:

| Metric | Result |
|---|---:|
| English mean WER | 8.63% |
| English mean CER | 3.60% |
| Japanese mean CER | 14.64% |

The project also explores relationships between acoustic and linguistic features and ASR error rates.

These results are exploratory and should not be generalized beyond the current sample without further validation.

## 7. Project Structure

```text
VoiceLens/
├── modules/
├── data/
├── results/
├── docs/
├── error_dashboard.py
├── batch_asr.py
├── analyze_linguistic_features.py
└── README.md
```

## 8. Running the Project

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the dashboard:

```bash
streamlit run error_dashboard.py
```

Some analysis pages require the corresponding CSV files in the `results/` directory. Raw audio data and model files are not included in the repository.

## 9. Limitations

- The current dataset contains only 60 samples.
- Automatic linguistic feature extraction is rule-based and may produce false positives and false negatives.
- Japanese CER and English WER are not directly comparable.
- Correlation does not establish causation.
- The low-energy frame ratio is a heuristic measure, not a validated voice activity detection result.

## 10. Future Work

- Expand the multilingual dataset.
- Improve Japanese linguistic feature extraction.
- Introduce more systematic human annotation.
- Compare multiple ASR models.
- Explore more robust speech segmentation and acoustic measurements.
- Develop more detailed error classification and data quality evaluation workflows.

## 11. Project Objective

VoiceLens demonstrates a workflow combining computational linguistics, multilingual speech processing, data quality analysis, and human-in-the-loop annotation.

It is intended as a research and portfolio project exploring the intersection of language data, speech AI, and model evaluation.