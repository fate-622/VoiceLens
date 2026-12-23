
import streamlit as st
import pandas as pd
import plotly.express as px

# ==============================
# 1. 页面基础设置
# ==============================

st.set_page_config(
    page_title="VoiceLens | Multilingual Speech Analysis",
    page_icon="🎙️",
    layout="wide"
)

# ==============================
# 2. 页面标题
# ==============================

st.title("VoiceLens")
st.subheader("Multilingual Speech Data Quality & Linguistic Analysis Platform")

st.markdown("""
VoiceLens is a lightweight platform for multilingual speech analysis.

It focuses on:
- Speech recognition quality
- Linguistic feature analysis
- Multilingual ASR evaluation
- Audio and text comparison

**Supported languages:** English and Japanese
""")

st.divider()

# ==============================
# 3. 项目概览
# ==============================

st.header("Project Overview")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Supported Languages", "2")

with col2:
    st.metric("Analysis Modules", "5")

with col3:
    st.metric("Project Status", "Development")

st.divider()

# ==============================
# 4. 功能模块
# ==============================

st.header("Analysis Modules")

modules = [
    {
        "name": "Speech Recognition",
        "description": "Convert audio into text using an ASR model.",
        "status": "Planned"
    },
    {
        "name": "Audio Feature Analysis",
        "description": "Analyze speech rate, pauses and acoustic features.",
        "status": "Planned"
    },
    {
        "name": "Linguistic Analysis",
        "description": "Identify fillers, repetitions and linguistic patterns.",
        "status": "Planned"
    },
    {
        "name": "ASR Evaluation",
        "description": "Evaluate recognition performance using WER and CER.",
        "status": "Planned"
    },
    {
        "name": "Multimodal Analysis",
        "description": "Compare audio information with textual transcripts.",
        "status": "Planned"
    }
]

for module in modules:
    with st.expander(module["name"]):
        st.write(module["description"])
        st.caption(f"Status: {module['status']}")

st.divider()

# ==============================
# 5. 研究目标
# ==============================

st.header("Research Objectives")

st.markdown("""
The main research question is:

**How do linguistic characteristics and acoustic factors
influence multilingual automatic speech recognition performance?**

The project will explore:

1. Differences between English and Japanese ASR performance.
2. The influence of fillers and repeated expressions.
3. The relationship between speech characteristics and recognition errors.
4. The value of combining audio and text information.
""")

st.divider()

# ==============================
# 6. 当前开发进度
# ==============================

st.header("Development Progress")

progress = pd.DataFrame({
    "Module": [
        "Project Setup",
        "Web Interface",
        "Speech Recognition",
        "Linguistic Analysis",
        "ASR Evaluation",
        "Multimodal Analysis"
    ],
    "Progress": [
        100, 0, 0, 0, 0, 0
    ]
})

st.dataframe(
    progress,
    use_container_width=True,
    hide_index=True
)

st.progress(0.15)

st.caption("VoiceLens | Personal Computational Linguistics Project")
