# Research Findings

## 1. Overview

This section presents the preliminary findings from the current VoiceLens experiment.

The analysis is based on 60 speech samples from the Google FLEURS dataset, including 30 English samples and 30 Japanese samples.

The project examines ASR performance, recognition error patterns, acoustic characteristics, and their potential relationships.

The findings should be interpreted as exploratory because of the limited sample size.

## 2. ASR Performance

The current Faster-Whisper experiment produced the following results:

| Language | Metric | Mean Error Rate |
|---|---|---:|
| English | WER | 8.63% |
| English | CER | 3.60% |
| Japanese | CER | 14.64% |

The English results indicate an average sample-level WER of 8.63%.

The Japanese results show an average sample-level CER of 14.64%.

These metrics are based on individual sample evaluations followed by averaging.

English WER and Japanese CER are not directly equivalent. Differences in writing systems, tokenization, and normalization conventions should be considered when interpreting cross-language performance.

Therefore, the results describe the performance observed in this particular dataset rather than establishing that the ASR system is inherently better at one language.

## 3. Recognition Error Patterns

Manual inspection identified several types of recognition errors in Japanese transcripts.

Examples include:

### 3.1 Homophone Substitution

In sample `ja_027`, the reference expression:

`地殻`

was transcribed as:

`近く`

The two expressions share the same pronunciation but have different meanings and written forms.

This illustrates a potential difficulty in distinguishing homophones through contextual language modeling and transcription.

### 3.2 Kanji Substitution

In sample `ja_006`, the reference expression:

`群島`

was transcribed as:

`軍頭`

This is an example of a kanji substitution.

### 3.3 Lexical Substitution

In sample `ja_006`, the reference expression:

`湖`

was transcribed as:

`水海`

This represents a lexical substitution.

### 3.4 Script Variation

In sample `ja_006`, the reference expression:

`ヨット`

was transcribed as:

`よっと`

The pronunciation is similar, but the writing systems differ.

This type of variation should be distinguished from errors that change the lexical meaning.

### 3.5 Normalization Variation

In sample `ja_027`, expressions such as:

`70 km`

and

`70キロメートル`

were represented differently.

Such cases highlight the importance of consistent text normalization when evaluating Japanese ASR output.

## 4. Acoustic Feature Analysis

The project extracted audio duration, character-based speech rate, and low-energy frame ratio.

The current descriptive statistics are:

| Feature | English Mean | Japanese Mean |
|---|---:|---:|
| Audio duration (seconds) | 9.644 | 12.118 |
| Characters per second | 11.512 | 3.914 |
| Low-energy frame ratio | 0.099 | 0.125 |

These values describe the selected samples.

Character-based speech rate is affected by differences in writing systems and therefore should not be interpreted as a direct comparison of speaking speed between English and Japanese.

The low-energy frame ratio is a heuristic energy-based measure, not a validated measure of silence or pause duration.

## 5. Acoustic Features and ASR Error Rates

Pearson and Spearman correlations were calculated separately for each language.

### 5.1 English

The analysis examined the relationships between English WER and:

- Audio duration
- Low-energy frame ratio
- Words per minute

None of the examined relationships reached statistical significance in the current sample.

The results do not provide sufficient evidence that these acoustic measurements are associated with English WER in this dataset.

### 5.2 Japanese

The initial analysis found a negative correlation between audio duration and CER:

- Pearson correlation: r = -0.5047, p = 0.0045
- Spearman correlation: ρ = -0.4517, p = 0.0122

However, audio duration was strongly correlated with reference character count:

- Pearson correlation: r = 0.8265, p < 0.001

A partial correlation analysis was therefore conducted.

After controlling for character count, the relationship between duration and CER was no longer statistically significant:

- Partial correlation: r = -0.2534
- p = 0.184657

This suggests that the initial relationship may partly reflect the association between recording duration and transcript length.

It does not establish that longer recordings improve recognition accuracy.

The relationship between low-energy frame ratio and Japanese CER was not statistically significant in the current sample.

## 6. Linguistic Feature Analysis

The project has implemented rule-based extraction of:

- Fillers
- Repetitions
- Proper-noun candidates
- Numerical expressions

The system compares these features in reference transcriptions and ASR hypotheses.

The next analytical step is to investigate whether the extracted linguistic features are associated with WER or CER.

Until the correlation analysis has been completed and its output reviewed, no statistical conclusion about these relationships is reported here.

## 7. Preliminary Discussion

The current experiment provides several observations.

First, ASR errors are not limited to simple spelling differences. Japanese transcription errors may involve homophones, kanji substitutions, lexical substitutions, and script variation.

Second, evaluation results are influenced by language-specific writing and normalization conventions. Cross-language comparisons therefore require careful metric selection.

Third, acoustic measurements may be associated with ASR error rates in an initial analysis, but these relationships need to be interpreted alongside transcript length and other potential confounding variables.

Finally, combining automatic analysis with human annotation provides a more informative approach to speech data quality assessment than relying on a single error-rate metric.

## 8. Summary

The current VoiceLens experiment demonstrates a workflow for multilingual speech recognition evaluation and error analysis.

The preliminary results highlight the importance of:

- Language-specific ASR evaluation
- Linguistically informed error classification
- Consistent text normalization
- Human verification of automatic annotations
- Cautious interpretation of statistical associations

Further experiments with larger datasets and more systematic annotation are required before broader conclusions can be drawn.