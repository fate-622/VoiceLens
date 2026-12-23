
import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path

# ==================================
# 1. 页面设置
# ==================================

st.set_page_config(
    page_title="VoiceLens | Speech Intelligence",
    page_icon="🎙️",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent

ASR_FILE = BASE_DIR / "data/annotations/asr_results.csv"
EVAL_FILE = BASE_DIR / "results/evaluation_results.csv"
ERROR_FILE = BASE_DIR / "data/annotations/error_analysis.csv"
AUDIO_FEATURE_FILE = BASE_DIR / "results/audio_features.csv"
CORRELATION_FILE = (
    BASE_DIR / "results/acoustic_analysis/correlation_results.csv"
)

st.title("🎙️ VoiceLens")
st.caption(
    "MULTILINGUAL SPEECH DATA QUALITY "
    "& LINGUISTIC ANALYSIS"
)

# ==================================
# 2. 数据读取
# ==================================

@st.cache_data
def read_csv_safe(path):
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame()


def load_data():

    asr = read_csv_safe(ASR_FILE)
    evaluation = read_csv_safe(EVAL_FILE)
    errors = read_csv_safe(ERROR_FILE)
    audio_features = read_csv_safe(AUDIO_FEATURE_FILE)
    correlations = read_csv_safe(CORRELATION_FILE)

    if asr.empty or evaluation.empty:
        raise ValueError("ASR or evaluation data is empty.")

    data = pd.merge(
        asr,
        evaluation,
        on=["audio_id", "language"],
        how="left",
        suffixes=("", "_eval")
    )

    if "language" not in errors.columns:
        errors["language"] = ""

    return data, errors, audio_features, correlations


try:
    data, errors, audio_features, correlations = load_data()

except Exception as e:
    st.error(f"Data loading failed: {e}")
    st.stop()


# ==================================
# 3. 数据预处理
# ==================================

for col in ["WER", "CER"]:
    if col in data.columns:
        data[col] = pd.to_numeric(
            data[col], errors="coerce"
        )

data["primary_error_rate"] = data.apply(
    lambda row: (
        row["WER"] if row["language"] == "en"
        else row["CER"] if row["language"] == "ja"
        else None
    ),
    axis=1
)

if not audio_features.empty:
    data = data.merge(
        audio_features,
        on=["audio_id", "language"],
        how="left",
        suffixes=("", "_audio")
    )

# ==================================
# 4. 侧边栏筛选
# ==================================

st.sidebar.title("VoiceLens Navigation")

page = st.sidebar.radio(
    "Explore Modules",
    [
        "Overview",
        "ASR Performance",
        "Acoustic Analysis",
        "Error Analysis",
        "Manual Annotation"
    ]
)

language_filter = st.sidebar.selectbox(
    "Language Filter",
    ["All", "English", "Japanese"]
)

if language_filter == "English":
    filtered_data = data[data["language"] == "en"].copy()

elif language_filter == "Japanese":
    filtered_data = data[data["language"] == "ja"].copy()

else:
    filtered_data = data.copy()


# ==================================
# 5. 公共辅助函数
# ==================================

def show_metric(label, value, help_text=None):
    st.metric(label, value, help=help_text)


def format_percent(value):
    if pd.isna(value):
        return "N/A"
    return f"{value:.2%}"


def show_text_comparison(reference, hypothesis):

    left, right = st.columns(2)

    with left:
        st.markdown("**Reference Text**")
        st.info(str(reference))

    with right:
        st.markdown("**ASR Hypothesis**")
        st.warning(str(hypothesis))


# ==================================
# 6. Overview
# ==================================

if page == "Overview":

    st.header("01 | Dataset Overview")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Samples", len(data))

    c2.metric(
        "English Samples",
        len(data[data["language"] == "en"])
    )

    c3.metric(
        "Japanese Samples",
        len(data[data["language"] == "ja"])
    )

    c4.metric(
        "Annotated Records",
        len(errors)
    )

    st.divider()

    st.subheader("Dataset Distribution")

    distribution = (
        data.groupby("language")
        .size()
        .reset_index(name="Samples")
    )

    fig = px.bar(
        distribution,
        x="language",
        y="Samples",
        color="language",
        text="Samples",
        title="Samples by Language"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Annotation Progress")

    if not errors.empty:

        reviewed_ids = errors.loc[
            errors["review_status"].isin(
                ["audio_verified", "text_reviewed"]
            ),
            "audio_id"
        ].dropna().unique()

        audio_verified_ids = errors.loc[
            errors["review_status"] == "audio_verified",
            "audio_id"
        ].dropna().unique()

        pending = max(
            len(data) - len(reviewed_ids), 0
        )

        p1, p2, p3 = st.columns(3)

        p1.metric(
            "Audio Verified",
            len(audio_verified_ids)
        )

        p2.metric(
            "Reviewed Samples",
            len(reviewed_ids)
        )

        p3.metric(
            "Not Yet Reviewed",
            pending
        )

        st.progress(
            min(len(reviewed_ids) / len(data), 1.0)
            if len(data) else 0
        )

    else:
        st.info("No annotation records available.")

    st.divider()

    st.subheader("Project Description")

    st.markdown("""
    VoiceLens is a multilingual speech data analysis platform.

    It investigates how linguistic and acoustic characteristics
    relate to automatic speech recognition performance.

    **Current research scope:**

    - English and Japanese speech samples
    - ASR performance evaluation
    - Acoustic feature extraction
    - Recognition error analysis
    - Human annotation and quality review
    """)


# ==================================
# 7. ASR Performance
# ==================================

elif page == "ASR Performance":

    st.header("02 | ASR Performance")

    st.caption(
        "English performance is evaluated using WER. "
        "Japanese performance is evaluated using CER."
    )

    en = data[data["language"] == "en"]
    ja = data[data["language"] == "ja"]

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "English Mean WER",
        format_percent(en["WER"].mean())
    )

    c2.metric(
        "English Mean CER",
        format_percent(en["CER"].mean())
    )

    c3.metric(
        "Japanese Mean CER",
        format_percent(ja["CER"].mean())
    )

    st.divider()

    st.subheader("Error Rate Distribution")

    metric_choice = st.selectbox(
        "Select Metric",
        ["WER", "CER"]
    )

    plot_data = data.dropna(
        subset=[metric_choice]
    ).copy()

    fig = px.box(
        plot_data,
        x="language",
        y=metric_choice,
        color="language",
        points="all",
        title=f"{metric_choice} Distribution"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.caption(
        "WER and CER are different evaluation metrics. "
        "Cross-language comparisons require caution."
    )

    st.subheader("Sample-level Performance")

    display_columns = [
        col for col in [
            "audio_id",
            "language",
            "WER",
            "CER",
            "reference_text",
            "hypothesis_text"
        ]
        if col in filtered_data.columns
    ]

    st.dataframe(
        filtered_data[display_columns],
        use_container_width=True,
        hide_index=True
    )


# ==================================
# 8. Acoustic Analysis
# ==================================

elif page == "Acoustic Analysis":

    st.header("03 | Acoustic Feature Analysis")

    if audio_features.empty:
        st.warning(
            "Audio feature file not found. "
            "Please run extract_audio_features.py first."
        )

    else:

        st.caption(
            "Acoustic features are exploratory measurements "
            "and should not be interpreted as direct indicators "
            "of speaker emotion or identity."
        )

        numeric_features = [
            col for col in [
                "duration_seconds",
                "chars_per_second",
                "words_per_minute",
                "silence_ratio"
            ]
            if col in filtered_data.columns
        ]

        if numeric_features:

            feature_choice = st.selectbox(
                "Select Acoustic Feature",
                numeric_features
            )

            fig = px.box(
                filtered_data.dropna(
                    subset=[feature_choice]
                ),
                x="language",
                y=feature_choice,
                color="language",
                points="all",
                title=f"{feature_choice} by Language"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            st.subheader("Feature Summary")

            summary = (
                filtered_data.groupby("language")[
                    numeric_features
                ]
                .mean(numeric_only=True)
                .reset_index()
            )

            st.dataframe(
                summary,
                use_container_width=True,
                hide_index=True
            )

        st.divider()

        st.subheader("Acoustic Features and ASR Errors")

        if "duration_seconds" in filtered_data.columns:

            valid = filtered_data.dropna(
                subset=[
                    "duration_seconds",
                    "primary_error_rate"
                ]
            )

            if not valid.empty:

                fig = px.scatter(
                    valid,
                    x="duration_seconds",
                    y="primary_error_rate",
                    color="language",
                    hover_data=["audio_id"],
                    title="Audio Duration vs. ASR Error Rate"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

        st.subheader("Correlation Analysis")

        if not correlations.empty:

            st.dataframe(
                correlations,
                use_container_width=True,
                hide_index=True
            )

        else:
            st.info(
                "Correlation results are not available."
            )

        st.caption(
            "Correlations describe associations, not causal effects. "
            "Japanese duration and CER should be interpreted "
            "with reference text length in mind."
        )


# ==================================
# 9. Error Analysis
# ==================================

elif page == "Error Analysis":

    st.header("04 | Recognition Error Analysis")

    if errors.empty:

        st.info("No error annotations available.")

    else:

        valid_errors = errors[
            errors["error_type"].notna()
            & (
                errors["error_type"].astype(str).str.strip()
                != ""
            )
        ].copy()

        if not valid_errors.empty:

            st.subheader("Error Type Distribution")

            summary = (
                valid_errors.groupby(
                    ["language", "error_type"]
                )
                .size()
                .reset_index(name="count")
            )

            fig = px.bar(
                summary,
                x="error_type",
                y="count",
                color="language",
                barmode="group",
                text="count",
                title="Annotated Error Types"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            st.dataframe(
                summary,
                use_container_width=True,
                hide_index=True
            )

        st.divider()

    st.subheader("High Error Samples")

    if "primary_error_rate" in filtered_data.columns:

        high_error = filtered_data.sort_values(
            "primary_error_rate",
            ascending=False
        )

        st.dataframe(
            high_error[
                [
                    "audio_id",
                    "language",
                    "primary_error_rate",
                    "reference_text",
                    "hypothesis_text"
                ]
            ],
            use_container_width=True,
            hide_index=True
        )


# ==================================
# 10. Manual Annotation
# ==================================

elif page == "Manual Annotation":

    st.header("05 | Interactive Manual Review")

    language = st.selectbox(
        "Audio Language",
        ["English", "Japanese"]
    )

    language_code = (
        "en" if language == "English" else "ja"
    )

    language_data = data[
        data["language"] == language_code
    ].copy()

    language_data = language_data.sort_values(
        "primary_error_rate",
        ascending=False
    )

    if language_data.empty:

        st.warning("No samples available.")

    else:

        selected_id = st.selectbox(
            "Select Audio Sample",
            language_data["audio_id"].tolist()
        )

        sample = data[
            data["audio_id"] == selected_id
        ].iloc[0]

        audio_file = (
            BASE_DIR
            / "data"
            / "raw"
            / language_code
            / f"{selected_id}.wav"
        )

        if audio_file.exists():

            st.audio(
                str(audio_file),
                format="audio/wav"
            )

        else:

            st.warning("Audio file not found.")

        show_text_comparison(
            sample["reference_text"],
            sample["hypothesis_text"]
        )

        m1, m2 = st.columns(2)

        m1.metric(
            "WER",
            format_percent(sample["WER"])
        )

        m2.metric(
            "CER",
            format_percent(sample["CER"])
        )

        st.subheader("Existing Annotations")

        sample_errors = errors[
            errors["audio_id"] == selected_id
        ]

        if not sample_errors.empty:

            st.dataframe(
                sample_errors,
                use_container_width=True,
                hide_index=True
            )

        else:

            st.info("No annotations for this sample.")

        st.divider()

        st.subheader("Add New Annotation")

        error_options = [
            "homophone_substitution",
            "kanji_substitution",
            "lexical_substitution",
            "semantic_substitution",
            "script_variation",
            "normalization_variation",
            "deletion",
            "insertion",
            "other"
        ]

        with st.form("annotation_form"):

            error_type = st.selectbox(
                "Error Type",
                error_options
            )

            reference_span = st.text_input(
                "Reference Span"
            )

            hypothesis_span = st.text_input(
                "Hypothesis Span"
            )

            review_status = st.selectbox(
                "Review Status",
                [
                    "audio_verified",
                    "text_reviewed",
                    "needs_normalization",
                    "pending"
                ]
            )

            notes = st.text_area("Annotation Notes")

            submitted = st.form_submit_button(
                "Save Annotation"
            )

            if submitted:

                if (
                    not reference_span.strip()
                    or not hypothesis_span.strip()
                ):

                    st.error(
                        "Please enter both text spans."
                    )

                else:

                    duplicate = False

                    if not errors.empty:

                        duplicate = (
                            (errors["audio_id"] == selected_id)
                            & (
                                errors["error_type"]
                                == error_type
                            )
                            & (
                                errors["reference_span"]
                                == reference_span
                            )
                            & (
                                errors["hypothesis_span"]
                                == hypothesis_span
                            )
                        ).any()

                    if duplicate:

                        st.warning(
                            "This annotation already exists."
                        )

                    else:

                        new_row = pd.DataFrame([{
                            "audio_id": selected_id,
                            "language": language_code,
                            "error_type": error_type,
                            "reference_text": str(
                                sample["reference_text"]
                            ),
                            "hypothesis_text": str(
                                sample["hypothesis_text"]
                            ),
                            "reference_span": reference_span,
                            "hypothesis_span": hypothesis_span,
                            "review_status": review_status,
                            "notes": notes
                        }])

                        updated_errors = pd.concat(
                            [errors, new_row],
                            ignore_index=True
                        )

                        updated_errors.to_csv(
                            ERROR_FILE,
                            index=False,
                            encoding="utf-8-sig"
                        )

                        st.cache_data.clear()

                        st.success(
                            "Annotation saved successfully!"
                        )

                        st.rerun()

        st.divider()

        st.subheader("Export Annotations")

        if not errors.empty:

            export_data = errors.to_csv(
                index=False
            ).encode("utf-8-sig")

            st.download_button(
                "Download Annotation CSV",
                data=export_data,
                file_name="voicelens_error_annotations.csv",
                mime="text/csv"
            )

        else:

            st.info("No annotations available.")


# ==================================
# 11. 页脚
# ==================================

st.divider()

st.caption(
    "VoiceLens | Multilingual Speech Data Quality & Linguistic Analysis"
)
