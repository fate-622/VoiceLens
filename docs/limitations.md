# Research Limitations

## 1. Limited Dataset Size

The current experiment uses 60 audio samples, with 30 English samples and 30 Japanese samples.

Although this dataset is sufficient for developing and demonstrating the analysis workflow, it is too small to support broad generalizations about multilingual ASR performance.

The observed error patterns and statistical relationships may be sensitive to individual recordings.

Future work should expand the dataset and include more speakers, recording conditions, and linguistic contexts.

## 2. Limited Language Coverage

The current prototype focuses on English and Japanese.

These two languages provide an initial opportunity to examine differences in writing systems and transcription evaluation.

However, the findings cannot be generalized to other languages without further experiments.

Future versions may include additional languages and language-specific processing methods.

## 3. ASR Model Limitations

The current experiment uses Faster-Whisper with a Whisper Small model.

The results therefore reflect the behavior of one particular ASR configuration.

They do not represent the performance of all speech recognition systems.

Different model sizes, decoding settings, training data, and language-specific adaptations may produce different results.

Future work should compare multiple ASR models under consistent experimental conditions.

## 4. Limitations of Evaluation Metrics

WER and CER measure transcription differences at different linguistic levels.

WER depends on word segmentation, while CER evaluates character-level differences.

Japanese writing conventions, including kanji, hiragana, katakana, and mixed-script expressions, introduce additional normalization challenges.

Consequently, English WER and Japanese CER should not be treated as directly interchangeable measures.

The current results should be interpreted within the evaluation conventions used for each language.

## 5. Rule-Based Linguistic Feature Extraction

The current linguistic feature extraction system relies on predefined rules and lexical patterns.

This approach is relatively transparent and easy to implement, but it has several limitations:

- Fillers may be missed if they are not included in the predefined vocabulary.
- Ordinary words may be incorrectly identified as fillers.
- Repetition detection may fail to capture complex disfluencies.
- Capitalization-based proper-noun detection may produce false positives.
- Japanese proper-noun candidates may be incomplete.
- Numerical expressions may appear in different written forms.

Therefore, automatically extracted linguistic features should be treated as candidate annotations rather than fully verified linguistic labels.

Future work could incorporate more advanced linguistic processing, named entity recognition, and human-in-the-loop validation.

## 6. Acoustic Feature Limitations

The current acoustic analysis extracts audio duration, character-based speech rate, and a heuristic low-energy frame ratio.

The low-energy frame ratio is calculated using relative RMS energy thresholds.

It is not equivalent to validated voice activity detection or manually annotated pauses.

The measure may be influenced by recording gain, background noise, microphone characteristics, and other recording conditions.

In addition, character-based speech rate is not directly comparable across languages with different writing systems.

Future work should incorporate validated speech activity detection, more detailed acoustic measurements, and manual verification of selected recordings.

## 7. Limited Manual Annotation

Manual error annotation has been conducted on selected samples rather than the entire dataset.

The annotation process also involves judgment when distinguishing between lexical substitutions, semantic substitutions, homophones, and orthographic variations.

Without multiple independent annotators, inter-annotator agreement cannot currently be evaluated.

Future work should establish a more systematic annotation guideline and involve multiple annotators where possible.

## 8. Statistical Limitations

The current correlation analyses are exploratory.

The relatively small sample size limits statistical power and the reliability of estimated relationships.

Potential confounding variables, including transcript length, lexical complexity, speaking style, and recording conditions, may influence the observed associations.

Multiple statistical tests also increase the risk of false-positive findings. Bonferroni correction is used for selected multiple-testing procedures, but it does not eliminate all analytical limitations.

Most importantly, correlation does not establish causation.

The current results should not be interpreted as evidence that a particular linguistic or acoustic feature directly causes ASR errors.

## 9. Data and Reproducibility Considerations

The original FLEURS audio files are not included in the public repository.

Users who wish to reproduce the experiments need to obtain the dataset separately and follow its license and attribution requirements.

Differences in software versions, model configurations, and preprocessing settings may also affect experimental results.

Future releases should provide more detailed environment specifications, data preparation scripts, and reproducibility instructions.

## 10. Future Improvements

The following improvements are planned:

1. Expand the dataset to include more samples and additional languages.
2. Compare different ASR models and model configurations.
3. Improve Japanese linguistic feature extraction.
4. Introduce more systematic manual annotation and inter-annotator agreement analysis.
5. Implement validated voice activity detection.
6. Improve text normalization for multilingual evaluation.
7. Conduct more robust statistical analyses with appropriate controls.
8. Develop a more comprehensive data quality evaluation framework.

## 11. Conclusion

VoiceLens is currently a prototype for multilingual speech data quality analysis.

Its main contribution is the integration of ASR evaluation, linguistic feature extraction, acoustic analysis, and manual error annotation into a single workflow.

The current findings provide a basis for further investigation, but they should be interpreted within the limitations of the dataset, methods, and experimental design.