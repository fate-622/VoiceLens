import difflib
import html
import re
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
from modules.research_dashboard import render_research_page


# =========================================================
# 1. PAGE CONFIGURATION AND PATHS
# =========================================================

st.set_page_config(
    page_title="VoiceLens | Speech Intelligence",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent

ASR_FILE = BASE_DIR / "data/annotations/asr_results.csv"
EVAL_FILE = BASE_DIR / "results/evaluation_results.csv"
ERROR_FILE = BASE_DIR / "data/annotations/error_analysis.csv"
AUDIO_FEATURE_FILE = BASE_DIR / "results/audio_features.csv"
CORRELATION_FILE = (
    BASE_DIR / "results/acoustic_analysis/correlation_results.csv"
)

BLUE = "#38BDF8"
PURPLE = "#A78BFA"
GREEN = "#34D399"
ORANGE = "#FBBF24"

LANGUAGE_COLORS = {"en": BLUE, "ja": PURPLE}
PLOT_TEMPLATE = "plotly_dark"


# =========================================================
# 2. DARK THEME
# =========================================================

st.markdown("""
<style>
.stApp {
    background-color: #0B1220;
    color: #E5E7EB;
}
[data-testid="stSidebar"] {
    background-color: #111C2E;
    border-right: 1px solid #263449;
}
[data-testid="stSidebar"] * {
    color: #CBD5E1;
}
h1, h2, h3 {
    color: #F1F5F9 !important;
    font-weight: 650 !important;
}
p, label {
    color: #CBD5E1;
}
[data-testid="stMetric"] {
    background: #142136;
    border: 1px solid #263B55;
    border-radius: 10px;
    padding: 17px;
}
[data-testid="stMetricLabel"] {
    color: #94A3B8 !important;
}
[data-testid="stMetricValue"] {
    color: #38BDF8 !important;
}
[data-testid="stMetricDelta"] {
    color: #34D399 !important;
}
div[data-testid="stVerticalBlockBorderWrapper"] {
    border-color: #263449 !important;
}
.stButton button, .stDownloadButton button,
.stFormSubmitButton button {
    background-color: #087EA4;
    color: white;
    border: none;
    border-radius: 7px;
}
.stButton button:hover, .stDownloadButton button:hover,
.stFormSubmitButton button:hover {
    background-color: #0EA5E9;
    color: white;
}
[data-baseweb="select"] > div {
    background-color: #172438;
    border-color: #334155;
    color: #E5E7EB;
}
[data-testid="stDataFrame"] {
    border: 1px solid #263449;
    border-radius: 8px;
}
[data-testid="stAudio"] {
    background: #172438;
    border-radius: 8px;
    padding: 8px;
}
hr {
    border-color: #263449;
}
.diff-panel {
    background: #142136;
    border: 1px solid #263B55;
    border-radius: 8px;
    padding: 16px;
    min-height: 150px;
    color: #E5E7EB;
    line-height: 2;
    overflow-wrap: anywhere;
    white-space: pre-wrap;
}
.diff-equal { color: #CBD5E1; }
.diff-delete {
    color: #FCA5A5;
    background: rgba(239, 68, 68, 0.18);
    text-decoration: line-through;
    border-radius: 3px;
}
.diff-insert {
    color: #7DD3FC;
    background: rgba(56, 189, 248, 0.18);
    border-radius: 3px;
}
</style>
""", unsafe_allow_html=True)


# =========================================================
# 3. DATA LOADING
# =========================================================

@st.cache_data
def read_csv_safe(path_string):
    path = Path(path_string)
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path, encoding="utf-8-sig")
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def load_data():
    asr = read_csv_safe(str(ASR_FILE))
    evaluation = read_csv_safe(str(EVAL_FILE))
    errors = read_csv_safe(str(ERROR_FILE))
    features = read_csv_safe(str(AUDIO_FEATURE_FILE))
    correlations = read_csv_safe(str(CORRELATION_FILE))

    if asr.empty:
        raise ValueError(f"ASR data is missing or empty: {ASR_FILE}")

    required_asr = {"audio_id", "language"}
    if not required_asr.issubset(asr.columns):
        raise ValueError(
            "asr_results.csv must contain audio_id and language columns."
        )

    # If evaluation data is unavailable, keep ASR records visible.
    if not evaluation.empty and {"audio_id", "language"}.issubset(evaluation.columns):
        data = pd.merge(
            asr,
            evaluation,
            on=["audio_id", "language"],
            how="left",
            suffixes=("", "_eval")
        )
    else:
        data = asr.copy()

    return data, errors, features, correlations


try:
    data, errors, features, correlations = load_data()
except Exception as exc:
    st.error(f"Data loading failed: {exc}")
    st.stop()


# =========================================================
# 4. DATA PREPARATION
# =========================================================

for column in ["WER", "CER"]:
    if column not in data.columns:
        data[column] = pd.NA
    data[column] = pd.to_numeric(data[column], errors="coerce")

for column in ["reference_text", "hypothesis_text"]:
    if column not in data.columns:
        data[column] = ""

data["language"] = data["language"].astype(str).str.lower()
data["audio_id"] = data["audio_id"].astype(str)

data["primary_error_rate"] = data.apply(
    lambda row: (
        row["WER"] if row["language"] == "en"
        else row["CER"] if row["language"] == "ja"
        else pd.NA
    ),
    axis=1
)

if not features.empty and {"audio_id", "language"}.issubset(features.columns):
    features["audio_id"] = features["audio_id"].astype(str)
    features["language"] = features["language"].astype(str).str.lower()
    # Avoid duplicate feature columns if the ASR/evaluation file already has them.
    feature_columns = [
        col for col in features.columns
        if col not in data.columns or col in ["audio_id", "language"]
    ]
    feature_subset = features[feature_columns].drop_duplicates(
        subset=["audio_id", "language"]
    )
    data = data.merge(
        feature_subset,
        on=["audio_id", "language"],
        how="left"
    )

if "duration_seconds" not in data.columns:
    data["duration_seconds"] = pd.NA


# =========================================================
# 5. COMMON HELPERS
# =========================================================

def style_fig(fig, height=380):
    fig.update_layout(
        template=PLOT_TEMPLATE,
        paper_bgcolor="#0B1220",
        plot_bgcolor="#111C2E",
        font=dict(color="#CBD5E1", family="Arial"),
        title_font=dict(color="#F1F5F9", size=17),
        height=height,
        margin=dict(l=25, r=25, t=55, b=25),
        legend=dict(bgcolor="rgba(0,0,0,0)")
    )
    fig.update_xaxes(gridcolor="#263449", zerolinecolor="#263449")
    fig.update_yaxes(gridcolor="#263449", zerolinecolor="#263449")
    return fig


def section_title(number, title, description=None):
    st.markdown(
        f"### <span style='color:{BLUE}'>{number}</span> {title}",
        unsafe_allow_html=True
    )
    if description:
        st.caption(description)


def format_percent(value):
    try:
        if pd.isna(value):
            return "N/A"
        return f"{float(value):.2%}"
    except (TypeError, ValueError):
        return "N/A"


def safe_text(value):
    return "" if pd.isna(value) else str(value)


def show_text_comparison(reference, hypothesis):
    left, right = st.columns(2)
    with left:
        st.markdown("**REFERENCE TEXT**")
        st.info(safe_text(reference) or "(empty)")
    with right:
        st.markdown("**ASR HYPOTHESIS**")
        st.warning(safe_text(hypothesis) or "(empty)")


def build_diff_html(reference, hypothesis, language):
    """Word-level alignment for English; character-level for Japanese."""
    reference = safe_text(reference)
    hypothesis = safe_text(hypothesis)

    if language == "en":
        tokenize = lambda text: re.findall(
            r"\w+|[^\w\s]+|\s+", text, flags=re.UNICODE
        )
    else:
        tokenize = list

    ref_tokens = tokenize(reference)
    hyp_tokens = tokenize(hypothesis)

    matcher = difflib.SequenceMatcher(
        None, ref_tokens, hyp_tokens, autojunk=False
    )

    ref_parts, hyp_parts = [], []

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        ref_text = "".join(ref_tokens[i1:i2])
        hyp_text = "".join(hyp_tokens[j1:j2])

        if tag == "equal":
            ref_parts.append(
                f'<span class="diff-equal">{html.escape(ref_text)}</span>'
            )
            hyp_parts.append(
                f'<span class="diff-equal">{html.escape(hyp_text)}</span>'
            )
        elif tag == "delete":
            ref_parts.append(
                f'<span class="diff-delete">{html.escape(ref_text)}</span>'
            )
        elif tag == "insert":
            hyp_parts.append(
                f'<span class="diff-insert">{html.escape(hyp_text)}</span>'
            )
        elif tag == "replace":
            ref_parts.append(
                f'<span class="diff-delete">{html.escape(ref_text)}</span>'
            )
            hyp_parts.append(
                f'<span class="diff-insert">{html.escape(hyp_text)}</span>'
            )

    return "".join(ref_parts), "".join(hyp_parts)


def show_highlighted_comparison(reference, hypothesis, language):
    ref_html, hyp_html = build_diff_html(
        reference, hypothesis, language
    )
    left, right = st.columns(2)

    with left:
        st.markdown("**REFERENCE TEXT**")
        st.markdown(
            f'<div class="diff-panel">{ref_html or "(empty)"}</div>',
            unsafe_allow_html=True
        )

    with right:
        st.markdown("**ASR HYPOTHESIS**")
        st.markdown(
            f'<div class="diff-panel">{hyp_html or "(empty)"}</div>',
            unsafe_allow_html=True
        )

    st.caption(
        "Legend: red = reference text not matched; blue = ASR-inserted text. "
        "Automatic alignment is a review aid, not a verified annotation."
    )


def get_status_by_audio(error_data):
    status_by_audio = {}

    if (
        error_data.empty
        or "audio_id" not in error_data.columns
        or "review_status" not in error_data.columns
    ):
        return status_by_audio

    for audio_id, group in error_data.groupby("audio_id"):
        statuses = sorted({
            str(value).strip()
            for value in group["review_status"].dropna()
            if str(value).strip()
        })

        if len(statuses) == 0:
            status_by_audio[str(audio_id)] = "pending"
        elif len(statuses) == 1:
            status_by_audio[str(audio_id)] = statuses[0]
        else:
            status_by_audio[str(audio_id)] = "Multiple statuses"

    return status_by_audio


def save_error_annotations(updated_errors):
    """Write annotations safely while retaining the existing CSV columns."""
    ERROR_FILE.parent.mkdir(parents=True, exist_ok=True)
    temp_file = ERROR_FILE.with_suffix(".csv.tmp")
    updated_errors.to_csv(
        temp_file, index=False, encoding="utf-8-sig"
    )
    temp_file.replace(ERROR_FILE)
    st.cache_data.clear()


# =========================================================
# 6. SIDEBAR
# =========================================================

st.sidebar.markdown("""
<div style="padding: 10px 0 20px 0;">
    <div style="font-size: 27px; font-weight: 750; color: #38BDF8;">
        ◈ VoiceLens
    </div>
    <div style="font-size: 10px; letter-spacing: 2px; color: #94A3B8;">
        SPEECH INTELLIGENCE LAB
    </div>
</div>
""", unsafe_allow_html=True)

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Overview",
        "ASR Performance",
        "Acoustic Analysis",
        "Error Analysis",
        "Case Explorer",
        "Manual Annotation"
        "Linguistic Analysis",
        "Research Findings"
    ]
)

st.sidebar.divider()

language_filter = st.sidebar.selectbox(
    "LANGUAGE FILTER",
    ["All", "English", "Japanese"]
)

st.sidebar.divider()
st.sidebar.markdown("**PROJECT STATUS**")
st.sidebar.markdown(
    "<span style='color:#34D399'>●</span> Data loaded",
    unsafe_allow_html=True
)
st.sidebar.caption("English + Japanese | FLEURS Dataset")

if language_filter == "English":
    filtered_data = data[data["language"] == "en"].copy()
elif language_filter == "Japanese":
    filtered_data = data[data["language"] == "ja"].copy()
else:
    filtered_data = data.copy()


# =========================================================
# 7. HEADER
# =========================================================

st.markdown(
    "<div style='font-size:12px; color:#38BDF8; "
    "letter-spacing:2px; font-weight:700;'>"
    "MULTILINGUAL SPEECH ANALYTICS</div>",
    unsafe_allow_html=True
)
st.title("VoiceLens")
st.caption("Multilingual Speech Data Quality & Linguistic Analysis")
st.divider()


# =========================================================
# 8. OVERVIEW
# =========================================================

if page == "Overview":
    section_title(
        "01", "Dataset Overview",
        "A high-level view of the multilingual speech dataset."
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("TOTAL SAMPLES", len(data))
    c2.metric("ENGLISH", len(data[data["language"] == "en"]))
    c3.metric("JAPANESE", len(data[data["language"] == "ja"]))
    c4.metric("ANNOTATION RECORDS", len(errors))

    st.divider()
    left, right = st.columns(2)

    with left:
        st.subheader("Language Distribution")
        distribution = (
            data.groupby("language").size()
            .reset_index(name="Samples")
        )
        fig = px.pie(
            distribution,
            names="language",
            values="Samples",
            hole=0.65,
            color="language",
            color_discrete_map=LANGUAGE_COLORS
        )
        style_fig(fig, 350)
        st.plotly_chart(fig, use_container_width=True)

    with right:
        st.subheader("ASR Error Rates")
        en = data[data["language"] == "en"]
        ja = data[data["language"] == "ja"]
        metric_data = pd.DataFrame({
            "Language": ["English", "Japanese"],
            "Metric": ["WER", "CER"],
            "Error Rate": [
                en["WER"].mean() * 100,
                ja["CER"].mean() * 100
            ]
        })
        fig = px.bar(
            metric_data,
            x="Language",
            y="Error Rate",
            color="Language",
            text="Error Rate",
            color_discrete_sequence=[BLUE, PURPLE]
        )
        fig.update_traces(
            texttemplate="%{text:.2f}%",
            textposition="outside"
        )
        style_fig(fig, 350)
        st.plotly_chart(fig, use_container_width=True)
        st.caption(
            "English uses WER; Japanese uses CER. "
            "These metrics are not directly comparable."
        )

    st.divider()
    section_title(
        "02", "Annotation Progress",
        "Unique audio samples with completed review."
    )

    if not errors.empty:
        status_map = get_status_by_audio(errors)
        reviewed_statuses = {"audio_verified", "text_reviewed"}
        reviewed_ids = [
            audio_id for audio_id, status in status_map.items()
            if status in reviewed_statuses
        ]
        verified_ids = [
            audio_id for audio_id, status in status_map.items()
            if status == "audio_verified"
        ]
        pending = max(len(data) - len(reviewed_ids), 0)

        a, b, c = st.columns(3)
        a.metric("AUDIO VERIFIED", len(verified_ids))
        b.metric("REVIEWED SAMPLES", len(reviewed_ids))
        c.metric("PENDING SAMPLES", pending)

        progress = len(reviewed_ids) / len(data) if len(data) else 0
        st.progress(min(progress, 1.0))
        st.caption(f"Review completion: {progress:.1%}")
    else:
        st.info("No annotations available.")

    st.divider()
    st.subheader("About VoiceLens")
    st.markdown("""
VoiceLens is a multilingual speech data quality and linguistic analysis platform.

It investigates how linguistic and acoustic characteristics relate to
automatic speech recognition performance.

**Research scope**
- English and Japanese speech
- ASR performance evaluation
- Acoustic feature extraction
- Recognition error analysis
- Human annotation and quality review
""")


# =========================================================
# 9. ASR PERFORMANCE
# =========================================================

elif page == "ASR Performance":
    section_title(
        "02", "ASR Performance",
        "Recognition accuracy and sample-level error distribution."
    )

    en = data[data["language"] == "en"]
    ja = data[data["language"] == "ja"]

    c1, c2, c3 = st.columns(3)
    c1.metric("ENGLISH MEAN WER", format_percent(en["WER"].mean()))
    c2.metric("ENGLISH MEAN CER", format_percent(en["CER"].mean()))
    c3.metric("JAPANESE MEAN CER", format_percent(ja["CER"].mean()))

    st.divider()
    metric_choice = st.selectbox(
        "Select evaluation metric", ["WER", "CER"]
    )
    plot_data = filtered_data.dropna(subset=[metric_choice])

    if not plot_data.empty:
        fig = px.box(
            plot_data,
            x="language",
            y=metric_choice,
            color="language",
            points="all",
            color_discrete_map=LANGUAGE_COLORS,
            title=f"{metric_choice} Distribution"
        )
        style_fig(fig)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info(f"No valid {metric_choice} values for this filter.")

    st.caption(
        "WER and CER measure different aspects of recognition errors. "
        "Avoid direct numerical comparison across languages."
    )

    st.divider()
    st.subheader("Sample-level Results")
    sort_order = st.selectbox(
        "Sort samples",
        ["Highest error first", "Lowest error first"]
    )
    results = filtered_data.sort_values(
        "primary_error_rate",
        ascending=(sort_order == "Lowest error first"),
        na_position="last"
    )
    columns = [
        col for col in [
            "audio_id", "language", "WER", "CER",
            "reference_text", "hypothesis_text"
        ] if col in results.columns
    ]
    st.dataframe(results[columns], use_container_width=True, hide_index=True)


# =========================================================
# 10. ACOUSTIC ANALYSIS
# =========================================================

elif page == "Acoustic Analysis":
    section_title(
        "03", "Acoustic Analysis",
        "Exploring acoustic characteristics and their association with ASR errors."
    )

    if features.empty:
        st.warning(
            "Audio features not found. Run extract_audio_features.py first."
        )
    else:
        acoustic_columns = [
            col for col in [
                "duration_seconds", "chars_per_second",
                "words_per_minute", "silence_ratio"
            ] if col in filtered_data.columns
        ]

        if acoustic_columns:
            feature_choice = st.selectbox(
                "Select acoustic feature", acoustic_columns
            )
            feature_data = filtered_data.dropna(
                subset=[feature_choice]
            )

            if not feature_data.empty:
                fig = px.box(
                    feature_data,
                    x="language",
                    y=feature_choice,
                    color="language",
                    points="all",
                    color_discrete_map=LANGUAGE_COLORS,
                    title=f"{feature_choice} Distribution"
                )
                style_fig(fig)
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("No valid values for this feature.")

            summary = (
                filtered_data.groupby("language")[acoustic_columns]
                .mean(numeric_only=True)
                .reset_index()
            )
            st.subheader("Acoustic Feature Summary")
            st.dataframe(summary, use_container_width=True, hide_index=True)

        st.divider()
        st.subheader("Duration vs. Recognition Error")

        if "duration_seconds" in filtered_data.columns:
            valid = filtered_data.dropna(
                subset=["duration_seconds", "primary_error_rate"]
            )
            if not valid.empty:
                fig = px.scatter(
                    valid,
                    x="duration_seconds",
                    y="primary_error_rate",
                    color="language",
                    hover_data=["audio_id"],
                    color_discrete_map=LANGUAGE_COLORS
                )
                style_fig(fig)
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("No complete duration/error pairs available.")

        st.divider()
        st.subheader("Correlation Results")
        if not correlations.empty:
            st.dataframe(
                correlations, use_container_width=True, hide_index=True
            )
        else:
            st.info("Correlation results are not available.")

        st.info(
            "Interpretation note: correlations describe associations, not "
            "causation. The Japanese duration-CER association was no longer "
            "statistically significant after controlling for reference text length."
        )
        st.caption(
            "The low-energy frame ratio is a heuristic measure, "
            "not a validated speech-pause or VAD measurement."
        )


# =========================================================
# 11. ERROR ANALYSIS
# =========================================================

elif page == "Error Analysis":
    section_title(
        "04", "Recognition Error Analysis",
        "Understanding recurring linguistic error patterns."
    )

    if not errors.empty and "error_type" in errors.columns:
        valid_errors = errors[
            errors["error_type"].notna()
            & (errors["error_type"].astype(str).str.strip() != "")
        ].copy()

        if "language" in valid_errors.columns:
            valid_errors["language"] = (
                valid_errors["language"].astype(str).str.lower()
            )

        if language_filter == "English":
            valid_errors = valid_errors[
                valid_errors["language"] == "en"
            ]
        elif language_filter == "Japanese":
            valid_errors = valid_errors[
                valid_errors["language"] == "ja"
            ]

        if not valid_errors.empty:
            summary = (
                valid_errors.groupby(["language", "error_type"])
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
                color_discrete_map=LANGUAGE_COLORS,
                title="Annotated Error Categories"
            )
            style_fig(fig)
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(summary, use_container_width=True, hide_index=True)
            st.caption(
                "Counts refer to annotation records, not necessarily "
                "unique independent error events."
            )
        else:
            st.info("No classified errors available for this language filter.")
    else:
        st.info("No annotations available.")

    st.divider()
    st.subheader("High Error Samples")
    high_error = filtered_data.sort_values(
        "primary_error_rate", ascending=False, na_position="last"
    )
    display_cols = [
        col for col in [
            "audio_id", "language", "primary_error_rate",
            "reference_text", "hypothesis_text"
        ] if col in high_error.columns
    ]
    st.dataframe(
        high_error[display_cols],
        use_container_width=True,
        hide_index=True
    )


# =========================================================
# 12. CASE EXPLORER
# =========================================================

elif page == "Case Explorer":
    section_title(
        "05", "ASR Error Case Explorer",
        "Inspect individual speech samples through audio playback, "
        "transcription alignment and human error annotations."
    )

    case_data = filtered_data.dropna(subset=["audio_id"]).copy()

    if case_data.empty:
        st.warning("No samples available under the current language filter.")
    else:
        sort_option = st.selectbox(
            "Case selection order",
            ["Highest error first", "Lowest error first", "Audio ID"],
            key="case_sort_option"
        )

        if sort_option == "Highest error first":
            case_data = case_data.sort_values(
                "primary_error_rate", ascending=False, na_position="last"
            )
        elif sort_option == "Lowest error first":
            case_data = case_data.sort_values(
                "primary_error_rate", ascending=True, na_position="last"
            )
        else:
            case_data = case_data.sort_values("audio_id")

        case_options = case_data["audio_id"].astype(str).tolist()
        selected_case = st.selectbox(
            "Audio ID", case_options, key="case_explorer_audio_id"
        )

        sample = case_data[
            case_data["audio_id"].astype(str) == selected_case
        ].iloc[0]

        language_code = str(sample["language"])
        reference = safe_text(sample.get("reference_text", ""))
        hypothesis = safe_text(sample.get("hypothesis_text", ""))

        st.divider()
        st.subheader("Sample Information")

        info1, info2, info3, info4 = st.columns(4)
        info1.metric("AUDIO ID", selected_case)
        info2.metric(
            "LANGUAGE",
            "English" if language_code == "en" else "Japanese"
        )

        duration = sample.get("duration_seconds", pd.NA)
        info3.metric(
            "DURATION",
            f"{float(duration):.2f} s"
            if pd.notna(duration) else "N/A"
        )
        info4.metric(
            "ERROR RATE",
            format_percent(sample.get("primary_error_rate", pd.NA))
        )

        st.divider()
        st.subheader("Original Audio")

        audio_file = (
            BASE_DIR / "data" / "raw" / language_code
            / f"{selected_case}.wav"
        )
        if audio_file.exists():
            st.audio(str(audio_file), format="audio/wav")
        else:
            st.warning(f"Audio file not found: {audio_file}")

        st.divider()
        st.subheader("Recognition Metrics")
        metric1, metric2 = st.columns(2)
        metric1.metric("WER", format_percent(sample.get("WER", pd.NA)))
        metric2.metric("CER", format_percent(sample.get("CER", pd.NA)))

        if language_code == "en":
            st.caption("WER is the primary evaluation metric for this English sample.")
        elif language_code == "ja":
            st.caption("CER is the primary evaluation metric for this Japanese sample.")

        st.divider()
        st.subheader("Reference vs. ASR Hypothesis")
        show_highlighted_comparison(reference, hypothesis, language_code)

        st.divider()
        st.subheader("Human-Reviewed Error Records")

        if not errors.empty and "audio_id" in errors.columns:
            case_errors = errors[
                errors["audio_id"].astype(str) == selected_case
            ].copy()
        else:
            case_errors = pd.DataFrame()

        if not case_errors.empty:
            useful_columns = [
                col for col in [
                    "error_type", "reference_span", "hypothesis_span",
                    "review_status", "notes"
                ] if col in case_errors.columns
            ]
            st.dataframe(
                case_errors[useful_columns],
                use_container_width=True,
                hide_index=True
            )

            if "error_type" in case_errors.columns:
                st.markdown("**Error Categories**")
                for error_type, count in case_errors["error_type"].value_counts().items():
                    st.markdown(f"- `{error_type}`: {count} annotation record(s)")

            if "review_status" in case_errors.columns:
                statuses = (
                    case_errors["review_status"].dropna().astype(str).unique().tolist()
                )
                st.caption("Review status: " + ", ".join(statuses))

            case_csv = case_errors.to_csv(index=False).encode("utf-8-sig")
            st.download_button(
                "Export This Case's Annotations",
                data=case_csv,
                file_name=f"{selected_case}_annotations.csv",
                mime="text/csv",
                key=f"export_{selected_case}"
            )
        else:
            st.info(
                "No human error annotations have been recorded "
                "for this sample yet."
            )

        st.divider()
        st.subheader("Review Notes")
        st.markdown("""
- **Acoustic similarity:** Does the recognized expression sound similar to the reference?
- **Lexical accuracy:** Has a word or named entity been replaced?
- **Orthographic variation:** Is the difference only in writing system, spelling or normalization?
- **Semantic impact:** Does the recognition error change the sentence meaning?
""")
        st.info(
            "The automatic text alignment identifies possible differences. "
            "Listen to the original audio before confirming an error category."
        )
        st.caption(
            "To add or update annotations, open Manual Annotation in the sidebar."
        )


# =========================================================
# 13. MANUAL ANNOTATION
# =========================================================

elif page == "Manual Annotation":
    section_title(
        "06", "Human Review Workspace",
        "Search, filter, listen, compare, annotate and export speech recognition errors."
    )

    st.subheader("Find Samples")
    search_text = st.text_input(
        "Search by audio ID or text",
        placeholder="e.g. ja_027, 地殻, or a phrase from the transcript"
    )

    col1, col2 = st.columns(2)
    with col1:
        review_filter = st.multiselect(
            "Review Status",
            [
                "audio_verified", "text_reviewed",
                "needs_normalization", "pending",
                "No annotation", "Multiple statuses"
            ],
            default=[]
        )
    with col2:
        sort_choice = st.selectbox(
            "Sort Samples",
            ["Highest error first", "Lowest error first", "Audio ID"]
        )

    if language_filter == "English":
        available_languages = ["English"]
        default_languages = ["English"]
    elif language_filter == "Japanese":
        available_languages = ["Japanese"]
        default_languages = ["Japanese"]
    else:
        available_languages = ["English", "Japanese"]
        default_languages = ["English", "Japanese"]

    selected_languages = st.multiselect(
        "Languages",
        available_languages,
        default=default_languages
    )
    language_map = {"English": "en", "Japanese": "ja"}
    selected_codes = [language_map[item] for item in selected_languages]

    status_by_audio = get_status_by_audio(errors)

    review_data = data.copy()
    review_data["review_status_display"] = (
        review_data["audio_id"].map(status_by_audio).fillna("No annotation")
    )
    review_data = review_data[review_data["language"].isin(selected_codes)]

    if search_text.strip():
        query = search_text.strip()
        search_mask = (
            review_data["audio_id"].astype(str).str.contains(
                query, case=False, na=False
            )
            | review_data["reference_text"].astype(str).str.contains(
                query, case=False, na=False
            )
            | review_data["hypothesis_text"].astype(str).str.contains(
                query, case=False, na=False
            )
        )
        review_data = review_data[search_mask]

    if review_filter:
        review_data = review_data[
            review_data["review_status_display"].isin(review_filter)
        ]

    if sort_choice == "Highest error first":
        review_data = review_data.sort_values(
            "primary_error_rate", ascending=False, na_position="last"
        )
    elif sort_choice == "Lowest error first":
        review_data = review_data.sort_values(
            "primary_error_rate", ascending=True, na_position="last"
        )
    else:
        review_data = review_data.sort_values("audio_id")

    st.caption(f"Matching samples: {len(review_data)} / {len(data)}")

    display_columns = [
        col for col in [
            "audio_id", "language", "primary_error_rate",
            "review_status_display", "WER", "CER"
        ] if col in review_data.columns
    ]
    st.dataframe(
        review_data[display_columns],
        use_container_width=True,
        hide_index=True
    )

    if review_data.empty:
        st.warning("No samples match the current search and filters.")
    else:
        st.divider()
        st.subheader("Sample Review")

        selected_id = st.selectbox(
            "Select audio sample",
            review_data["audio_id"].astype(str).tolist()
        )
        sample = data[
            data["audio_id"].astype(str) == str(selected_id)
        ].iloc[0]
        language_code = sample["language"]

        audio_file = (
            BASE_DIR / "data" / "raw" / language_code
            / f"{selected_id}.wav"
        )

        st.markdown("**AUDIO PLAYER**")
        if audio_file.exists():
            st.audio(str(audio_file), format="audio/wav")
        else:
            st.warning("Audio file not found.")

        st.divider()
        st.markdown("**TRANSCRIPTION COMPARISON**")
        show_text_comparison(
            sample["reference_text"], sample["hypothesis_text"]
        )

        c1, c2, c3 = st.columns(3)
        c1.metric("WER", format_percent(sample["WER"]))
        c2.metric("CER", format_percent(sample["CER"]))
        c3.metric(
            "REVIEW STATUS",
            status_by_audio.get(selected_id, "No annotation")
        )

        st.divider()
        st.subheader("Existing Annotations")

        if not errors.empty and "audio_id" in errors.columns:
            sample_errors = errors[
                errors["audio_id"].astype(str) == str(selected_id)
            ]
        else:
            sample_errors = pd.DataFrame()

        if not sample_errors.empty:
            st.dataframe(
                sample_errors, use_container_width=True, hide_index=True
            )
        else:
            st.info("No annotations for this sample.")

        st.divider()
        st.subheader("New Annotation")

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
            error_type = st.selectbox("Error Type", error_options)
            reference_span = st.text_input("Reference Span")
            hypothesis_span = st.text_input("Hypothesis Span")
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
            submitted = st.form_submit_button("Save Annotation")

            if submitted:
                if not reference_span.strip() or not hypothesis_span.strip():
                    st.error("Please enter both text spans.")
                else:
                    duplicate = False
                    required_columns = [
                        "audio_id", "error_type",
                        "reference_span", "hypothesis_span"
                    ]

                    if (
                        not errors.empty
                        and all(col in errors.columns for col in required_columns)
                    ):
                        duplicate = (
                            (errors["audio_id"].astype(str) == str(selected_id))
                            & (errors["error_type"].astype(str) == error_type)
                            & (errors["reference_span"].astype(str) == reference_span)
                            & (errors["hypothesis_span"].astype(str) == hypothesis_span)
                        ).any()

                    if duplicate:
                        st.warning("This annotation already exists.")
                    else:
                        new_row = {
                            "audio_id": selected_id,
                            "language": language_code,
                            "error_type": error_type,
                            "reference_text": safe_text(sample["reference_text"]),
                            "hypothesis_text": safe_text(sample["hypothesis_text"]),
                            "reference_span": reference_span,
                            "hypothesis_span": hypothesis_span,
                            "review_status": review_status,
                            "notes": notes
                        }

                        updated_errors = pd.concat(
                            [errors, pd.DataFrame([new_row])],
                            ignore_index=True,
                            sort=False
                        )

                        save_error_annotations(updated_errors)
                        st.success("Annotation saved successfully!")
                        st.rerun()

        st.divider()
        st.subheader("Export Annotations")

        if not errors.empty:
            export_data = errors.to_csv(index=False).encode("utf-8-sig")
            st.download_button(
                "Download Annotation CSV",
                data=export_data,
                file_name="voicelens_error_annotations.csv",
                mime="text/csv"
            )
        else:
            st.info("No annotations available.")

elif page in [
    "Linguistic Analysis",
    "Research Findings"
]:
    render_research_page(page)


# =========================================================
# 14. FOOTER
# =========================================================

st.divider()
st.markdown("""
<div style="text-align:center; padding: 12px 0;">
    <span style="color:#38BDF8; font-weight:700;">◈ VoiceLens</span>
    <span style="color:#64748B; font-size:12px;">
        &nbsp; | &nbsp; Multilingual Speech Intelligence Lab
    </span>
</div>
""", unsafe_allow_html=True)
