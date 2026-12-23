import os
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px


# ==================================================
# Common helpers
# ==================================================

def load_csv(path):
    if not os.path.exists(path):
        return None

    try:
        df = pd.read_csv(path)
        if df.empty:
            return None
        return df
    except Exception as exc:
        st.warning(f"Unable to read {path}: {exc}")
        return None


def show_missing_file(path):
    st.info(
        f"Analysis data is not available yet: {path}"
    )


def numeric_columns(df, excluded=None):
    excluded = excluded or []

    return [
        col for col in df.select_dtypes(
            include="number"
        ).columns
        if col not in excluded
    ]


# ==================================================
# Linguistic Analysis
# ==================================================

def show_linguistic_analysis():

    st.title("Linguistic Feature Analysis")

    st.caption(
        "Exploring linguistic patterns in reference "
        "transcripts and ASR outputs."
    )

    feature_path = "results/linguistic_features.csv"

    df = load_csv(feature_path)

    if df is None:
        show_missing_file(feature_path)
        return

    if "language" not in df.columns:
        st.error("Missing required column: language")
        return

    st.subheader("Dataset Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric("Samples", len(df))
    col2.metric(
        "Languages",
        df["language"].nunique()
    )

    feature_cols = numeric_columns(
        df,
        excluded=["audio_id"]
    )

    col3.metric(
        "Numeric Features",
        len(feature_cols)
    )

    st.divider()

    # Feature distribution
    st.subheader("Feature Distribution")

    if feature_cols:

        selected_feature = st.selectbox(
            "Select a linguistic feature",
            feature_cols
        )

        fig = px.box(
            df,
            x="language",
            y=selected_feature,
            color="language",
            points="all",
            title=f"{selected_feature} by Language"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    else:
        st.warning(
            "No numeric linguistic features found."
        )

    # Language comparison
    st.subheader("Language Comparison")

    if feature_cols:

        grouped = (
            df.groupby("language")[feature_cols]
            .mean()
            .reset_index()
        )

        st.dataframe(
            grouped,
            use_container_width=True
        )

    st.subheader("Feature Records")

    st.dataframe(
        df,
        use_container_width=True
    )


# ==================================================
# Research Findings
# ==================================================

def show_research_findings():

    st.title("Research Findings")

    st.caption(
        "Exploratory analysis of linguistic and "
        "acoustic factors associated with ASR errors."
    )

    corr_path = (
        "results/linguistic_analysis/"
        "linguistic_error_correlations.csv"
    )

    acoustic_path = (
        "results/acoustic_analysis/"
        "correlation_results.csv"
    )

    linguistic = load_csv(corr_path)
    acoustic = load_csv(acoustic_path)

    # ----------------------------------------------
    # Linguistic correlations
    # ----------------------------------------------

    st.header("1. Linguistic Features and ASR Errors")

    if linguistic is None:

        show_missing_file(corr_path)

    else:

        required = {
            "language",
            "feature",
            "pearson_r",
            "spearman_r"
        }

        if required.issubset(linguistic.columns):

            st.dataframe(
                linguistic,
                use_container_width=True
            )

            fig = px.bar(
                linguistic,
                x="feature",
                y="pearson_r",
                color="language",
                barmode="group",
                title="Pearson Correlation with ASR Error Rate"
            )

            fig.add_hline(
                y=0,
                line_dash="dash"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        else:

            st.warning(
                "The linguistic correlation file "
                "does not contain the expected columns."
            )

    st.divider()

    # ----------------------------------------------
    # Acoustic correlations
    # ----------------------------------------------

    st.header("2. Acoustic Features and ASR Errors")

    if acoustic is None:

        show_missing_file(acoustic_path)

    else:

        st.dataframe(
            acoustic,
            use_container_width=True
        )

        if {
            "feature",
            "pearson_r",
            "language"
        }.issubset(acoustic.columns):

            fig = px.bar(
                acoustic,
                x="feature",
                y="pearson_r",
                color="language",
                barmode="group",
                title="Acoustic Feature Correlations"
            )

            fig.add_hline(
                y=0,
                line_dash="dash"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

    st.divider()

    # ----------------------------------------------
    # Research limitations
    # ----------------------------------------------

    st.header("3. Research Limitations")

    st.markdown("""
    - The current dataset contains 60 audio samples,
      with 30 samples for each language.
    - Correlation does not establish causality.
    - Automatic linguistic feature extraction may
      introduce annotation errors.
    - English WER and Japanese CER are not directly
      equivalent measures.
    - The observed relationships should be interpreted
      as exploratory findings rather than general conclusions.
    """)


# ==================================================
# Main dispatcher
# ==================================================

def render_research_page(page):

    if page == "Linguistic Analysis":
        show_linguistic_analysis()

    elif page == "Research Findings":
        show_research_findings()