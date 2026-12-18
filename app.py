
import os
import sys
import io
import json
import uuid
import textwrap
import html

from pathlib import Path
from contextlib import redirect_stdout

import pandas as pd
import streamlit as st


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent
UPLOAD_DIR = PROJECT_ROOT / "data" / "uploads"

os.chdir(PROJECT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT))

from src.generic_orchestrator import run_generic_pipeline


# ============================================================
# 2. STREAMLIT CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="CoDataAI | Intelligence Workspace",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# 3. HTML RENDERING
# ============================================================

def render_html(markup):
    st.html(textwrap.dedent(markup).strip())


# ============================================================
# 4. CODATAAI CUSTOM UI THEME
# ============================================================

render_html("""
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@400;500;600;700;800&display=swap');

:root {
    --bg: #080D17;
    --sidebar: #0C1422;
    --surface: #111D2E;
    --surface2: #172940;
    --surface3: #1C314B;

    --sky: #65C8FF;
    --sky-light: #A3E0FF;
    --sky-dark: #258CCB;
    --sky-soft: rgba(101, 200, 255, 0.12);

    --text: #F2F7FC;
    --muted: #91A6BA;
    --border: #243B53;
    --success: #53D6A5;
}

/* ============================================================
   GLOBAL APPLICATION
============================================================ */

html,
body,
[data-testid="stApp"],
[data-testid="stAppViewContainer"],
[data-testid="stMain"] {
    font-family: 'DM Sans', sans-serif !important;
    background: var(--bg) !important;
    color: var(--text) !important;
    font-size: 14px !important;
    line-height: 1.65 !important;
}

[data-testid="stMain"] {
    background:
        radial-gradient(
            ellipse at 80% 0%,
            rgba(45, 130, 190, 0.08),
            transparent 38%
        ),
        var(--bg) !important;
}

[data-testid="stHeader"] {
    background: rgba(8, 13, 23, 0.92) !important;
}

h1, h2, h3, h4, h5, h6,
.brand-name,
.page-heading-title,
.landing-title,
[data-testid="stMetricValue"] {
    font-family: 'Manrope', sans-serif !important;
    color: #F4F8FC !important;
    letter-spacing: -0.5px !important;
}

h1 {
    font-size: 32px !important;
    font-weight: 800 !important;
}

h2 {
    font-size: 25px !important;
    font-weight: 800 !important;
}

h3 {
    font-size: 19px !important;
    font-weight: 700 !important;
}

h4 {
    font-size: 16px !important;
    font-weight: 700 !important;
}

p, li, label {
    font-family: 'DM Sans', sans-serif !important;
    font-size: 14px !important;
    line-height: 1.7 !important;
    color: #D4E0EC;
}

[data-testid="stCaptionContainer"] {
    color: var(--muted) !important;
    font-size: 12px !important;
}

/* ============================================================
   SIDEBAR
============================================================ */

[data-testid="stSidebar"] {
    background: var(--sidebar) !important;
    border-right: 1px solid #20344A !important;
}

[data-testid="stSidebar"] > div:first-child,
[data-testid="stSidebarContent"] {
    background: var(--sidebar) !important;
}

[data-testid="stSidebarContent"] {
    padding: 20px 17px 18px 17px !important;
}

.brand-wrapper {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 8px 4px 20px 4px;
}

.brand-logo {
    width: 46px;
    height: 46px;
    min-width: 46px;
    border-radius: 14px;
    background: linear-gradient(145deg, #75D4FF, #248BCB);
    display: flex;
    align-items: center;
    justify-content: center;
    color: #071522;
    font-size: 25px;
    font-weight: 900;
    box-shadow: 0 6px 22px rgba(57, 174, 235, 0.22);
}

.brand-name {
    font-family: 'Manrope', sans-serif !important;
    font-size: 23px !important;
    font-weight: 800 !important;
    letter-spacing: -1px !important;
}

.brand-caption {
    color: var(--sky);
    font-size: 9px;
    font-weight: 800;
    letter-spacing: 1.8px;
    margin-top: 3px;
}

.workspace-card {
    background: linear-gradient(135deg, #111F30, #14263A);
    border: 1px solid #29445F;
    border-radius: 13px;
    padding: 15px;
    margin: 7px 0 22px 0;
    transition: all 0.2s ease;
}

.workspace-card:hover {
    border-color: #4C9CCB;
    background: #172B40;
}

.workspace-icon {
    width: 42px;
    height: 42px;
    min-width: 42px;
    border-radius: 12px;
    background: #173B55;
    color: var(--sky-light);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 21px;
}

.workspace-title {
    color: #EAF5FF;
    font-size: 13px;
    font-weight: 700;
}

.workspace-description {
    color: #8EA9C0;
    font-size: 11px;
    margin-top: 4px;
}

.nav-section {
    color: #6F91AD;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 1.7px;
    padding: 17px 9px 8px 9px;
    text-transform: uppercase;
}

[data-testid="stSidebar"] .stButton {
    margin-top: 3px !important;
    margin-bottom: 3px !important;
}

[data-testid="stSidebar"] .stButton > button {
    width: 100% !important;
    min-height: 45px !important;
    background: transparent !important;
    color: #A8BBD0 !important;
    border: 1px solid transparent !important;
    border-radius: 10px !important;
    text-align: left !important;
    justify-content: flex-start !important;
    padding: 10px 13px !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 13px !important;
    font-weight: 600 !important;
    transition: all 0.18s ease !important;
    box-shadow: none !important;
}

[data-testid="stSidebar"] .stButton > button:hover {
    background: #14283B !important;
    color: #EAF7FF !important;
    border-color: #294D6B !important;
    transform: translateX(2px);
}

[data-testid="stSidebar"] .stButton > button[kind="primary"] {
    background: linear-gradient(100deg, #174D70, #153B59) !important;
    color: #A9E4FF !important;
    border: 1px solid #347BA6 !important;
    border-left: 4px solid #76D2FF !important;
    border-radius: 10px !important;
    font-weight: 700 !important;
    box-shadow: 0 5px 17px rgba(0, 0, 0, 0.15) !important;
}

[data-testid="stSidebar"] hr {
    border-color: #23384D !important;
    margin-top: 17px !important;
    margin-bottom: 15px !important;
}

/* ============================================================
   PAGE HEADER
============================================================ */

.page-heading {
    background:
        radial-gradient(
            ellipse at 90% 10%,
            rgba(64, 164, 220, 0.13),
            transparent 48%
        ),
        linear-gradient(120deg, #111E2F, #14263B);
    border: 1px solid #29435D;
    border-radius: 14px;
    padding: 23px 25px;
    margin-bottom: 25px;
}

.page-heading-title {
    font-family: 'Manrope', sans-serif !important;
    font-size: 27px !important;
    font-weight: 800 !important;
    letter-spacing: -0.8px !important;
    color: #F4F8FC !important;
}

.page-heading-description {
    color: #A4B9CC;
    font-family: 'DM Sans', sans-serif;
    font-size: 14px;
    margin-top: 7px;
    line-height: 1.7;
}

/* ============================================================
   LANDING HERO
============================================================ */

.landing-hero {
    background:
        radial-gradient(
            ellipse at 85% 15%,
            rgba(71, 179, 235, 0.19),
            transparent 43%
        ),
        linear-gradient(130deg, #101D2D, #142B43 65%, #102238);
    border: 1px solid #2A4C69;
    border-radius: 19px;
    padding: 44px;
    margin-bottom: 26px;
    box-shadow: 0 12px 35px rgba(0, 0, 0, 0.14);
}

.landing-tag {
    color: #80D6FF;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 2px;
    margin-bottom: 17px;
}

.landing-eyebrow {
    color: #9ABDD5;
    font-size: 10px;
    letter-spacing: 2px;
    font-weight: 700;
    margin-bottom: 12px;
}

.landing-title {
    font-family: 'Manrope', sans-serif !important;
    font-size: clamp(36px, 4vw, 49px) !important;
    line-height: 1.18 !important;
    letter-spacing: -1.5px !important;
    font-weight: 800 !important;
    color: #FFFFFF !important;
}

.landing-title span {
    color: #78D1FF;
}

.landing-description {
    max-width: 650px;
    margin-top: 18px;
    font-family: 'DM Sans', sans-serif;
    font-size: 14px;
    line-height: 1.8;
    color: #B4C9DA;
}

/* ============================================================
   METRIC CARDS
============================================================ */

[data-testid="stMetric"] {
    background: linear-gradient(145deg, #111F30, #14263A) !important;
    border: 1px solid #29435B !important;
    border-radius: 13px !important;
    padding: 15px !important;
    box-shadow: 0 5px 18px rgba(0, 0, 0, 0.10);
}

[data-testid="stMetricLabel"] {
    color: #A6BED1 !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 12px !important;
    font-weight: 600 !important;
}

[data-testid="stMetricValue"] {
    font-family: 'Manrope', sans-serif !important;
    font-size: 27px !important;
    font-weight: 800 !important;
    color: #F1F8FF !important;
}

[data-testid="stMetricDelta"] {
    font-size: 11px !important;
}

/* ============================================================
   CONTAINERS AND CARDS
============================================================ */

[data-testid="stVerticalBlockBorderWrapper"] {
    background: #111D2D !important;
    border: 1px solid #263E56 !important;
    border-radius: 13px !important;
}

[data-testid="stExpander"] {
    background: #101C2B !important;
    border: 1px solid #29435B !important;
    border-radius: 11px !important;
}

[data-testid="stExpander"] summary {
    color: #DDEEFF !important;
    font-weight: 600 !important;
}

/* ============================================================
   INPUTS
============================================================ */

.stTextInput input,
.stNumberInput input,
.stTextArea textarea {
    background: #111F30 !important;
    color: #F0F7FD !important;
    border: 1px solid #35516B !important;
    border-radius: 9px !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 14px !important;
}

.stTextInput input:focus,
.stNumberInput input:focus,
.stTextArea textarea:focus {
    border-color: #69C8F5 !important;
    box-shadow: 0 0 0 1px #69C8F5 !important;
}

[data-baseweb="select"] > div {
    background: #111F30 !important;
    border-color: #35516B !important;
    color: #EAF5FF !important;
    border-radius: 9px !important;
    font-family: 'DM Sans', sans-serif !important;
}

[data-testid="stFileUploader"] {
    background: #111F30 !important;
    border: 1px dashed #426987 !important;
    border-radius: 12px !important;
    padding: 10px !important;
}

[data-testid="stFileUploader"] section {
    background: transparent !important;
}

/* ============================================================
   BUTTONS
============================================================ */

.stButton > button,
.stDownloadButton > button {
    border-radius: 9px !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 13px !important;
    font-weight: 700 !important;
    transition: all 0.18s ease !important;
}

[data-testid="stMain"] .stButton > button[kind="primary"],
[data-testid="stMain"] .stDownloadButton > button {
    background: linear-gradient(110deg, #3AA9E5, #2388C4) !important;
    color: #061522 !important;
    border: 1px solid #69C8F5 !important;
    box-shadow: 0 4px 15px rgba(49, 163, 222, 0.15) !important;
}

[data-testid="stMain"] .stButton > button[kind="primary"]:hover,
[data-testid="stMain"] .stDownloadButton > button:hover {
    background: linear-gradient(110deg, #83D8FF, #43AEE7) !important;
    border-color: #A4E4FF !important;
    transform: translateY(-1px);
}

[data-testid="stMain"] .stButton > button[kind="secondary"] {
    background: #14263A !important;
    color: #C7DDED !important;
    border: 1px solid #35516B !important;
}

[data-testid="stMain"] .stButton > button[kind="secondary"]:hover {
    background: #1B344D !important;
    border-color: #69C8F5 !important;
}

/* ============================================================
   DATA TABLES
============================================================ */

[data-testid="stDataFrame"] {
    border: 1px solid #29435B !important;
    border-radius: 10px !important;
    overflow: hidden;
}

[data-testid="stTable"] {
    border: 1px solid #29435B !important;
}

/* ============================================================
   ALERTS AND PROGRESS
============================================================ */

[data-testid="stAlert"] {
    background: #12243A !important;
    border: 1px solid #315675 !important;
    border-radius: 10px !important;
}

.stProgress > div > div > div {
    background: #58BDF0 !important;
}

/* ============================================================
   TABS
============================================================ */

button[data-baseweb="tab"] {
    color: #A8BED1 !important;
    font-weight: 600 !important;
    font-family: 'DM Sans', sans-serif !important;
}

button[data-baseweb="tab"][aria-selected="true"] {
    color: #79D2FF !important;
    border-bottom-color: #69C8F5 !important;
}

/* ============================================================
   SCROLLBAR
============================================================ */

::-webkit-scrollbar {
    width: 8px;
    height: 8px;
}

::-webkit-scrollbar-track {
    background: #0A1320;
}

::-webkit-scrollbar-thumb {
    background: #29465F;
    border-radius: 10px;
}

::-webkit-scrollbar-thumb:hover {
    background: #4386B0;
}

/* ============================================================
   FOOTER
============================================================ */

.footer-text {
    text-align: center;
    color: #829DB3;
    font-family: 'DM Sans', sans-serif;
    font-size: 12px;
    padding: 16px;
    letter-spacing: 0.2px;
}

/* ============================================================
   FINAL TYPOGRAPHY OVERRIDE
============================================================ */

html,
body,
[data-testid="stApp"],
[data-testid="stAppViewContainer"],
[data-testid="stMain"],
[data-testid="stSidebar"] {
    font-family: 'DM Sans', sans-serif !important;
}

h1, h2, h3, h4, h5, h6,
.brand-name,
.page-heading-title,
.landing-title,
[data-testid="stMetricValue"] {
    font-family: 'Manrope', sans-serif !important;
}

p, li, label,
input, textarea {
    font-family: 'DM Sans', sans-serif !important;
}

</style>
""")


# ============================================================
# 5. SESSION STATE
# ============================================================

if "pipeline_summary" not in st.session_state:
    st.session_state.pipeline_summary = None

if "pipeline_logs" not in st.session_state:
    st.session_state.pipeline_logs = ""

if "pipeline_error" not in st.session_state:
    st.session_state.pipeline_error = None

if "uploaded_dataset" not in st.session_state:
    st.session_state.uploaded_dataset = None


# ============================================================
# 6. HELPER FUNCTIONS
# ============================================================

def read_uploaded_dataset(uploaded_file):

    file_bytes = uploaded_file.getvalue()
    extension = Path(uploaded_file.name).suffix.lower()

    if extension == ".csv":
        try:
            return pd.read_csv(
                io.BytesIO(file_bytes),
                encoding="utf-8-sig"
            )
        except UnicodeDecodeError:
            return pd.read_csv(
                io.BytesIO(file_bytes),
                encoding="cp1252"
            )

    if extension in [".xlsx", ".xls"]:
        return pd.read_excel(io.BytesIO(file_bytes))

    raise ValueError("Unsupported file format.")


def resolve_path(path):

    path = Path(path)

    if not path.is_absolute():
        path = PROJECT_ROOT / path

    return path


def load_json(path):

    path = resolve_path(path)

    if not path.exists():
        return None

    try:
        with open(path, "r", encoding="utf-8") as file:
            return json.load(file)
    except (json.JSONDecodeError, OSError):
        return None


def get_run_directory(summary):

    summary_path = resolve_path(
        summary["pipeline_summary_path"]
    )

    return summary_path.parent


def get_evaluation(summary):

    ml_info = summary.get("machine_learning")

    if not ml_info:
        return None

    evaluation_path = ml_info.get("evaluation_path")

    if not evaluation_path:
        return None

    return load_json(evaluation_path)


def get_explainability_report(summary):

    run_dir = get_run_directory(summary)

    report_path = (
        run_dir
        / "reports"
        / "explainability"
        / "shap_explanation_report.json"
    )

    return load_json(report_path)


def find_report_value(data, possible_keys):

    if isinstance(data, dict):

        for key, value in data.items():

            normalized_key = (
                str(key)
                .lower()
                .replace("-", "_")
                .replace(" ", "_")
            )

            if normalized_key in possible_keys:
                return value

        for value in data.values():

            result = find_report_value(
                value,
                possible_keys
            )

            if result is not None:
                return result

    elif isinstance(data, list):

        for item in data:

            result = find_report_value(
                item,
                possible_keys
            )

            if result is not None:
                return result

    return None


def page_heading(title, description):

    safe_title = html.escape(str(title))
    safe_description = html.escape(str(description))

    render_html(f"""
        <div class="page-heading">
            <div class="page-heading-title">
                {safe_title}
            </div>
            <div class="page-heading-description">
                {safe_description}
            </div>
        </div>
    """)


# ============================================================
# 7. CODATAAI SIDEBAR NAVIGATION
# ============================================================

if "selected_page" not in st.session_state:
    st.session_state.selected_page = "Overview"


def navigate_to(page):
    st.session_state.selected_page = page


def sidebar_item(label, icon, page):

    active = st.session_state.selected_page == page

    button_type = "primary" if active else "secondary"

    if st.button(
        f"{icon}    {label}",
        key=f"navigation_{page}",
        use_container_width=True,
        type=button_type
    ):
        navigate_to(page)
        st.rerun()


with st.sidebar:

    render_html("""
    <div class="brand-wrapper">

        <div class="brand-logo">◇</div>

        <div>
            <div class="brand-name">CoDataAI</div>
            <div class="brand-caption">INTELLIGENCE PLATFORM</div>
        </div>

    </div>
    """)

    render_html("""
    <div class="workspace-card">

        <div style="display:flex;align-items:center;gap:11px;">

            <div class="workspace-icon">◈</div>

            <div style="flex:1;">
                <div class="workspace-title">
                    Analytics workspace
                </div>

                <div class="workspace-description">
                    Intelligent data operations
                </div>
            </div>

            <div style="color:#77CFFF;font-size:20px;">›</div>

        </div>

    </div>
    """)

    render_html('<div class="nav-section">Workspace</div>')

    sidebar_item("Overview", "▦", "Overview")

    render_html('<div class="nav-section">Data operations</div>')

    sidebar_item("Data Upload", "↥", "Data Upload")
    sidebar_item("Data Analysis", "◫", "Data Analysis")

    render_html('<div class="nav-section">Model intelligence</div>')

    sidebar_item("Machine Learning", "⌘", "Machine Learning")
    sidebar_item("Explainable AI", "✧", "Explainable AI")

    render_html('<div class="nav-section">Reports & insights</div>')

    sidebar_item("Visualizations", "▥", "Visualizations")
    sidebar_item("Research Report", "▤", "Research Report")
    sidebar_item("Agent Logs", "◷", "Agent Logs")

    st.divider()

    render_html("""
    <div style="padding:9px 7px 14px 7px;">

        <div style="
            display:flex;
            align-items:center;
            gap:10px;
            padding:10px 7px;
            color:#AFC5D8;
            font-size:12px;
            font-weight:600;
        ">
            <span style="font-size:17px;color:#79CEFA;">ⓘ</span>
            Help & configuration
        </div>

        <div style="
            border-top:1px solid #263D52;
            margin-top:10px;
            padding-top:14px;
            color:#829DB3;
            font-size:10px;
            line-height:1.9;
        ">
            <span style="color:#75D0FF;">◈</span>
            &nbsp; Multi-agent analytics framework
            <br>
            &nbsp;&nbsp;&nbsp; Version 1.0
        </div>

    </div>
    """)


selected_page = st.session_state.selected_page


# ============================================================
# 8. GLOBAL PAGE HEADER
# ============================================================

if selected_page == "Overview":

    render_html("""
    <div class="landing-hero">

        <div class="landing-tag">
            ✦ NEXT-GENERATION DATA INTELLIGENCE
        </div>

        <div class="landing-eyebrow">
            COLLABORATIVE MULTI-AGENT AI FRAMEWORK
        </div>

        <div class="landing-title">
            Turn Raw Data Into<br>
            <span>Intelligent Decisions.</span>
        </div>

        <div class="landing-description">
            Meet your AI analytics team. CoDataAI brings together
            intelligent agents to understand, clean, analyze,
            model and explain complex datasets — automatically.
        </div>

    </div>
    """)

else:

    render_html("""
    <div style="
        padding:15px 0 20px 0;
        border-bottom:1px solid #263D52;
        margin-bottom:24px;">

        <div style="
            font-size:10px;
            color:#75CFFF;
            font-weight:800;
            letter-spacing:2px;">
            CODATAAI / INTELLIGENCE WORKSPACE
        </div>

        <div style="
            font-family:'Manrope',sans-serif;
            font-size:24px;
            color:#F2F8FD;
            font-weight:800;
            margin-top:7px;">
            Your Analytics Workspace
        </div>

    </div>
    """)


# ============================================================
# 9. DATA UPLOAD PAGE
# ============================================================

if selected_page == "Data Upload":

    page_heading(
        "Dataset Workspace",
        "Upload, preview and configure your automated analytics pipeline."
    )

    st.info(
        "Upload a tabular dataset. No fixed column names "
        "or industry-specific schema are required."
    )

    uploaded_file = st.file_uploader(
        "Choose CSV or Excel file",
        type=["csv", "xlsx", "xls"],
        help="Upload a tabular dataset for automated analysis."
    )

    preview_df = None

    if uploaded_file is not None:

        try:

            preview_df = read_uploaded_dataset(uploaded_file)

            if preview_df.empty:

                st.error("The uploaded dataset is empty.")
                preview_df = None

            elif len(preview_df.columns) < 2:

                st.error(
                    "Please upload a dataset with at least two columns."
                )
                preview_df = None

            elif len(preview_df) < 5:

                st.error(
                    "Please upload a dataset containing at least 5 records."
                )
                preview_df = None

            elif preview_df.columns.duplicated().any():

                st.error(
                    "Duplicate column names were detected. "
                    "Please correct them before uploading."
                )
                preview_df = None

            else:

                st.session_state.uploaded_dataset = uploaded_file.name

                st.success(
                    f"Successfully loaded: {uploaded_file.name}"
                )

                col1, col2, col3, col4 = st.columns(4)

                col1.metric(
                    "Total Records",
                    f"{len(preview_df):,}"
                )

                col2.metric(
                    "Total Columns",
                    len(preview_df.columns)
                )

                col3.metric(
                    "Missing Values",
                    int(preview_df.isnull().sum().sum())
                )

                col4.metric(
                    "Duplicate Rows",
                    int(preview_df.duplicated().sum())
                )

                st.subheader("Dataset Preview")

                st.dataframe(
                    preview_df.head(15),
                    use_container_width=True
                )

                with st.expander("View Column Data Types"):

                    dtype_df = pd.DataFrame({
                        "Column": preview_df.columns,
                        "Data Type": [
                            str(dtype)
                            for dtype in preview_df.dtypes
                        ],
                        "Missing Values": [
                            int(value)
                            for value in preview_df.isnull().sum()
                        ],
                        "Unique Values": [
                            int(preview_df[column].nunique())
                            for column in preview_df.columns
                        ]
                    })

                    st.dataframe(
                        dtype_df,
                        use_container_width=True
                    )

        except ImportError:

            st.error(
                "An Excel-reading dependency is missing. "
                "Install openpyxl for XLSX or xlrd for XLS files."
            )

        except Exception as error:

            st.error(
                f"Unable to read the uploaded dataset: {error}"
            )

    if preview_df is not None:

        st.divider()

        st.subheader("Configure Analytics Pipeline")

        target_options = [
            "No target - Descriptive Analytics Only"
        ] + list(preview_df.columns)

        selected_target = st.selectbox(
            "Select prediction target (optional)",
            target_options,
            help=(
                "Choose a target column to enable supervised "
                "machine learning. Otherwise, descriptive "
                "analytics will run."
            )
        )

        target_column = (
            None
            if selected_target == "No target - Descriptive Analytics Only"
            else selected_target
        )

        if target_column is not None:

            task_type = st.selectbox(
                "Machine Learning Task",
                [
                    "auto",
                    "classification",
                    "regression"
                ],
                index=0
            )

        else:

            task_type = "auto"

            st.info(
                "Machine learning will be skipped because "
                "no prediction target was selected."
            )

        st.divider()

        st.subheader("Execute CoDataAI")

        run_button = st.button(
            "Run Analytics Pipeline",
            type="primary",
            use_container_width=True
        )

        if run_button:

            UPLOAD_DIR.mkdir(
                parents=True,
                exist_ok=True
            )

            unique_name = (
                f"{Path(uploaded_file.name).stem}_"
                f"{uuid.uuid4().hex[:8]}"
                f"{Path(uploaded_file.name).suffix.lower()}"
            )

            upload_path = UPLOAD_DIR / unique_name

            upload_path.write_bytes(
                uploaded_file.getvalue()
            )

            log_buffer = io.StringIO()

            try:

                with st.spinner(
                    "CoDataAI agents are analysing your dataset..."
                ):

                    with redirect_stdout(log_buffer):

                        result = run_generic_pipeline(
                            input_path=upload_path,
                            target_column=target_column,
                            task_type=task_type
                        )

                st.session_state.pipeline_summary = result
                st.session_state.pipeline_logs = log_buffer.getvalue()
                st.session_state.pipeline_error = None

                st.success(
                    "CoDataAI pipeline completed successfully!"
                )

                st.balloons()

            except Exception as error:

                st.session_state.pipeline_logs = log_buffer.getvalue()
                st.session_state.pipeline_error = str(error)
                st.session_state.pipeline_summary = None

                st.error(
                    f"Pipeline execution failed: {error}"
                )

                with st.expander("Error details"):
                    st.exception(error)

    if st.session_state.pipeline_logs:

        with st.expander("Latest Pipeline Execution Logs"):
            st.text(st.session_state.pipeline_logs)


# ============================================================
# 10. LOAD PIPELINE RESULTS
# ============================================================

summary = st.session_state.pipeline_summary


# ============================================================
# 11. OVERVIEW PAGE
# ============================================================

if selected_page == "Overview":

    if summary is None:

        st.markdown("### Welcome to your intelligence workspace")

        st.write(
            "Your AI analytics team is ready. Start by uploading "
            "a dataset and launching your first automated analysis."
        )

        col1, col2, col3 = st.columns(3)

        with col1:

            with st.container(border=True):

                st.markdown("### 01 · Understand")

                st.write(
                    "Discover data structure, feature types, "
                    "missing values and statistical patterns."
                )

        with col2:

            with st.container(border=True):

                st.markdown("### 02 · Predict")

                st.write(
                    "Train and compare machine learning models "
                    "for classification and regression."
                )

        with col3:

            with st.container(border=True):

                st.markdown("### 03 · Explain")

                st.write(
                    "Understand model behaviour through SHAP "
                    "feature importance and explainability."
                )

        st.divider()

        st.subheader("Your AI Analytics Team")

        agent_cols = st.columns(4)

        agents = [
            ("01", "Data Understanding"),
            ("02", "Data Cleaning"),
            ("03", "Statistical Analysis"),
            ("04", "Feature Engineering"),
            ("05", "Machine Learning"),
            ("06", "Explainable AI"),
            ("07", "Visualization"),
            ("08", "Report Generation")
        ]

        for index, (number, name) in enumerate(agents):

            with agent_cols[index % 4]:

                with st.container(border=True):

                    st.caption("AGENT " + number)
                    st.markdown("**" + name + "**")

        st.divider()

        st.info(
            "To begin, select Data Upload from the sidebar."
        )

    else:

        dataset_info = summary["dataset"]
        ml_info = summary.get("machine_learning")

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Original Records",
            f"{dataset_info['original_records']:,}"
        )

        col2.metric(
            "Engineered Columns",
            dataset_info["engineered_columns"]
        )

        col3.metric(
            "Cleaned Records",
            f"{dataset_info['cleaned_records']:,}"
        )

        col4.metric(
            "Charts Generated",
            summary["visualization"]["charts_generated"]
        )

        st.divider()

        st.subheader("Pipeline Status")

        st.success(summary["pipeline_status"])

        st.write("**Run ID:**", summary["run_id"])

        st.write(
            "**Target Column:**",
            summary.get("target_column") or "Not selected"
        )

        st.write(
            "**Agents Completed:**",
            ", ".join(summary["agents_completed"])
        )

        if ml_info:

            st.subheader("Machine Learning Summary")

            st.write(
                "**Task:**",
                ml_info["task_type"]
            )

            st.write(
                "**Selected Model:**",
                ml_info["selected_model"]
            )

            evaluation = get_evaluation(summary)

            if evaluation:

                metrics = evaluation.get(
                    "final_test_metrics", {}
                )

                if ml_info["task_type"] == "classification":

                    col1, col2, col3 = st.columns(3)

                    col1.metric(
                        "Accuracy",
                        f"{metrics.get('accuracy', 0):.2%}"
                    )

                    col2.metric(
                        "F1-score",
                        f"{metrics.get('f1_score', 0):.2%}"
                    )

                    col3.metric(
                        "ROC-AUC",
                        f"{metrics.get('roc_auc', 0):.2%}"
                    )

                else:

                    col1, col2, col3 = st.columns(3)

                    col1.metric(
                        "MAE",
                        f"{metrics.get('mae', 0):,.2f}"
                    )

                    col2.metric(
                        "RMSE",
                        f"{metrics.get('rmse', 0):,.2f}"
                    )

                    col3.metric(
                        "R² Score",
                        f"{metrics.get('r2_score', 0):.4f}"
                    )

        else:

            st.info(
                "This run contains descriptive analytics only."
            )


# ============================================================
# 12. DATA ANALYSIS PAGE
# ============================================================

elif selected_page == "Data Analysis":

    page_heading(
        "Statistical Analysis",
        "Explore dataset structure, descriptive statistics, distributions and outliers."
    )

    if summary is None:

        st.info("Run the pipeline first to view statistical analysis.")

    else:

        run_dir = get_run_directory(summary)

        statistical_path = (
            run_dir / "reports" / "statistical_report.json"
        )

        statistical_report = load_json(statistical_path)

        if not statistical_report:

            st.warning("Statistical report is not available.")

        else:

            st.subheader("Dataset Profile")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Total Records",
                f"{statistical_report.get('total_records', 0):,}"
            )

            col2.metric(
                "Total Columns",
                statistical_report.get("total_columns", 0)
            )

            col3.metric(
                "Missing Values",
                statistical_report.get("total_missing_values", 0)
            )

            st.divider()

            st.subheader("Column Categories")

            category_mapping = {
                "Numerical": statistical_report.get("numeric_columns", []),
                "Categorical": statistical_report.get("categorical_columns", []),
                "Identifiers": statistical_report.get("identifier_columns", []),
                "Datetime": statistical_report.get("datetime_columns", [])
            }

            category_columns = st.columns(2)

            for index, (category, columns_list) in enumerate(
                category_mapping.items()
            ):

                with category_columns[index % 2]:

                    with st.container(border=True):

                        st.markdown(f"**{category}**")

                        st.metric(
                            "Number of columns",
                            len(columns_list)
                        )

                        if columns_list:
                            st.write(", ".join(map(str, columns_list)))
                        else:
                            st.caption("No columns detected.")

            st.divider()

            st.subheader("Numerical Descriptive Statistics")

            numerical_statistics = statistical_report.get(
                "numerical_statistics", {}
            )

            if numerical_statistics:

                numerical_df = pd.DataFrame(
                    numerical_statistics
                ).T

                numerical_df.index.name = "Feature"
                numerical_df = numerical_df.reset_index()

                st.dataframe(
                    numerical_df,
                    use_container_width=True,
                    hide_index=True
                )

            else:

                st.info("No numerical statistics available.")

            st.divider()

            st.subheader("Categorical Statistics")

            categorical_stats = statistical_report.get(
                "categorical_statistics", {}
            )

            if categorical_stats:

                for column, values in categorical_stats.items():

                    with st.expander(
                        f"{column}",
                        expanded=False
                    ):

                        col1, col2 = st.columns(2)

                        col1.metric(
                            "Unique Values",
                            values.get("unique_values", 0)
                        )

                        col2.metric(
                            "Most Frequent Value",
                            str(
                                values.get(
                                    "most_frequent_value",
                                    "N/A"
                                )
                            )
                        )

                        frequencies = values.get(
                            "top_frequencies", {}
                        )

                        if isinstance(frequencies, dict) and frequencies:

                            frequency_df = pd.DataFrame(
                                list(frequencies.items()),
                                columns=["Category", "Frequency"]
                            )

                            frequency_df["Frequency"] = pd.to_numeric(
                                frequency_df["Frequency"],
                                errors="coerce"
                            )

                            st.dataframe(
                                frequency_df,
                                use_container_width=True,
                                hide_index=True
                            )

                            st.bar_chart(
                                frequency_df.set_index("Category")
                            )

                        elif isinstance(frequencies, list) and frequencies:

                            st.write(frequencies)

                        else:

                            st.caption(
                                "No frequency information available."
                            )

            else:

                st.info("No categorical statistics available.")

            st.divider()

            st.subheader("Potential Outliers")

            outlier_stats = statistical_report.get(
                "outlier_statistics", {}
            )

            if outlier_stats:

                outlier_rows = []

                for column, values in outlier_stats.items():

                    outlier_rows.append({
                        "Feature": column,
                        "Lower Limit": values.get("lower_limit"),
                        "Upper Limit": values.get("upper_limit"),
                        "Outlier Count": values.get("outlier_count", 0)
                    })

                outlier_df = pd.DataFrame(outlier_rows)

                st.dataframe(
                    outlier_df,
                    use_container_width=True,
                    hide_index=True
                )

                total_outliers = sum(
                    row["Outlier Count"]
                    for row in outlier_rows
                )

                st.metric(
                    "Total Potential Outliers",
                    f"{total_outliers:,}"
                )

                if total_outliers > 0:

                    st.warning(
                        "Potential outliers were detected. "
                        "Review them before making conclusions."
                    )

                else:

                    st.success(
                        "No potential outliers were detected using the IQR method."
                    )

            else:

                st.info("No outlier statistics available.")

            st.divider()

            st.subheader("Target Analysis")

            target_stats = statistical_report.get(
                "target_statistics"
            )

            if target_stats:

                target_name = target_stats.get(
                    "target_column", "Unknown"
                )

                target_type = target_stats.get(
                    "target_type", "Unknown"
                )

                col1, col2 = st.columns(2)

                col1.metric("Target Column", target_name)

                col2.metric(
                    "Detected Task",
                    target_type.title()
                )

                if target_type == "classification":

                    counts = target_stats.get("counts", {})

                    percentages = target_stats.get(
                        "percentages", {}
                    )

                    if counts:

                        distribution_df = pd.DataFrame({
                            "Class": list(counts.keys()),
                            "Customers": list(counts.values()),
                            "Percentage": [
                                percentages.get(label, 0)
                                for label in counts.keys()
                            ]
                        })

                        st.markdown("#### Class Distribution")

                        chart_col, table_col = st.columns([1.2, 1])

                        with chart_col:

                            st.bar_chart(
                                distribution_df.set_index("Class")[
                                    "Customers"
                                ]
                            )

                        with table_col:

                            st.dataframe(
                                distribution_df,
                                use_container_width=True,
                                hide_index=True
                            )

                        st.markdown("#### Class Balance")

                        for _, row in distribution_df.iterrows():

                            st.write(
                                f"**{row['Class']}** — "
                                f"{row['Percentage']:.2f}%"
                            )

                            st.progress(
                                min(
                                    max(
                                        float(row["Percentage"]) / 100,
                                        0.0
                                    ),
                                    1.0
                                )
                            )

                        if len(distribution_df) == 2:

                            majority = distribution_df[
                                "Percentage"
                            ].max()

                            minority = distribution_df[
                                "Percentage"
                            ].min()

                            if minority > 0 and majority / minority >= 2:

                                st.warning(
                                    "Class imbalance detected. "
                                    "Consider this when evaluating "
                                    "classification performance."
                                )

                    else:

                        st.info("Class distribution is unavailable.")

                elif target_type == "regression":

                    regression_stats = target_stats.get(
                        "descriptive_statistics", {}
                    )

                    if regression_stats:

                        regression_df = pd.DataFrame(
                            regression_stats,
                            index=["Value"]
                        ).T

                        regression_df.index.name = "Statistic"

                        st.dataframe(
                            regression_df,
                            use_container_width=True
                        )

                    else:

                        st.info(
                            "Regression statistics are unavailable."
                        )

            else:

                st.info(
                    "No target column was selected. "
                    "Only descriptive analytics are displayed."
                )


# ============================================================
# 13. MACHINE LEARNING PAGE
# ============================================================

elif selected_page == "Machine Learning":

    page_heading(
        "Machine Learning",
        "Compare models, evaluate predictive performance and inspect generalization."
    )

    if summary is None:

        st.info("Run the pipeline first.")

    else:

        ml_info = summary.get("machine_learning")

        if ml_info is None:

            st.info(
                "No machine learning results are available. "
                "Select a target column and run the pipeline."
            )

        else:

            evaluation = get_evaluation(summary)

            st.subheader("Model Information")

            col1, col2 = st.columns(2)

            col1.metric(
                "Task",
                ml_info.get("task_type", "N/A").title()
            )

            col2.metric(
                "Selected Model",
                ml_info.get("selected_model", "N/A")
            )

            if evaluation:

                label_mapping = evaluation.get(
                    "label_mapping", {}
                )

                st.caption(
                    "Class mapping: " +
                    " | ".join(
                        f"{label} = {code}"
                        for label, code in label_mapping.items()
                    )
                )

            st.divider()

            comparison_path = resolve_path(
                ml_info["comparison_path"]
            )

            if comparison_path.exists():

                comparison_df = pd.read_csv(comparison_path)

                st.subheader("Model Comparison")

                st.dataframe(
                    comparison_df,
                    use_container_width=True,
                    hide_index=True
                )

                if ml_info["task_type"] == "classification":

                    if "cv_f1_mean" in comparison_df.columns:

                        chart_df = comparison_df[
                            ["model", "cv_f1_mean"]
                        ].set_index("model")

                        st.markdown(
                            "#### Cross-Validation F1-score"
                        )

                        st.bar_chart(
                            chart_df,
                            horizontal=True
                        )

                elif "cv_rmse_mean" in comparison_df.columns:

                    chart_df = comparison_df[
                        ["model", "cv_rmse_mean"]
                    ].set_index("model")

                    st.markdown("#### Cross-Validation RMSE")

                    st.bar_chart(
                        chart_df,
                        horizontal=True
                    )

            if evaluation:

                metrics = evaluation.get(
                    "final_test_metrics", {}
                )

                st.divider()

                st.subheader("Final Test Results")

                if ml_info["task_type"] == "classification":

                    metric_names = [
                        ("Accuracy", "accuracy"),
                        ("Precision", "precision"),
                        ("Recall", "recall"),
                        ("F1 Score", "f1_score"),
                        ("ROC-AUC", "roc_auc"),
                        ("Average Precision", "average_precision")
                    ]

                    columns = st.columns(3)

                    for index, (label, key) in enumerate(metric_names):

                        value = metrics.get(key)

                        with columns[index % 3]:

                            st.metric(
                                label,
                                f"{value:.2%}"
                                if value is not None else "N/A"
                            )

                    st.divider()

                    st.subheader("Confusion Matrix")

                    matrix = metrics.get("confusion_matrix")

                    label_mapping = evaluation.get(
                        "label_mapping", {}
                    )

                    if matrix:

                        class_labels = [
                            label
                            for label, code in sorted(
                                label_mapping.items(),
                                key=lambda item: item[1]
                            )
                        ]

                        if len(class_labels) != len(matrix):

                            class_labels = [
                                str(i)
                                for i in range(len(matrix))
                            ]

                        matrix_df = pd.DataFrame(
                            matrix,
                            index=[
                                f"Actual {label}"
                                for label in class_labels
                            ],
                            columns=[
                                f"Predicted {label}"
                                for label in class_labels
                            ]
                        )

                        st.dataframe(
                            matrix_df.style.background_gradient(
                                cmap="Blues"
                            ).format("{:,.0f}"),
                            use_container_width=True
                        )

                        st.caption(
                            "Rows represent actual classes. "
                            "Columns represent predicted classes."
                        )

                    st.divider()

                    st.subheader("Classification Report")

                    report_text = evaluation.get(
                        "classification_report"
                    )

                    if report_text:

                        st.code(
                            report_text,
                            language="text"
                        )

                    st.divider()

                    st.subheader("Performance Interpretation")

                    precision = metrics.get("precision")
                    recall = metrics.get("recall")
                    f1 = metrics.get("f1_score")
                    specificity = metrics.get("specificity")

                    if precision is not None and recall is not None:

                        st.write(
                            f"- The model correctly identifies "
                            f"{recall:.2%} of actual positive cases."
                        )

                        st.write(
                            f"- Of all predicted positive cases, "
                            f"{precision:.2%} are actually positive."
                        )

                    if specificity is not None:

                        st.write(
                            f"- Specificity: {specificity:.2%}."
                        )

                    if f1 is not None:

                        st.write(
                            f"- F1-score: {f1:.2%}."
                        )

                else:

                    metric_names = [
                        ("MAE", "mae"),
                        ("RMSE", "rmse"),
                        ("R² Score", "r2_score")
                    ]

                    columns = st.columns(3)

                    for index, (label, key) in enumerate(metric_names):

                        value = metrics.get(key)

                        with columns[index]:

                            st.metric(
                                label,
                                f"{value:,.4f}"
                                if value is not None else "N/A"
                            )

            st.divider()

            st.subheader("Model Generalization")

            if evaluation:

                status = evaluation.get(
                    "overfitting_status",
                    "Not available"
                )

                st.write(f"**Status:** {status}")

                st.caption(
                    evaluation.get(
                        "overfitting_note",
                        "Training and validation comparison."
                    )
                )

                st.download_button(
                    "Download Model Evaluation JSON",
                    data=json.dumps(evaluation, indent=4),
                    file_name="codatai_model_evaluation.json",
                    mime="application/json"
                )


# ============================================================
# 14. EXPLAINABLE AI PAGE
# ============================================================

elif selected_page == "Explainable AI":

    page_heading(
        "Explainable AI",
        "Understand model decisions using SHAP feature attribution and explainability."
    )

    if summary is None:

        st.info("Run the CoDataAI pipeline first.")

    else:

        ml_info = summary.get("machine_learning")

        if ml_info is None:

            st.info(
                "Explainable AI is unavailable because this run "
                "did not include machine learning."
            )

        else:

            run_dir = get_run_directory(summary)

            explainability_dir = (
                run_dir / "reports" / "explainability"
            )

            report_path = (
                explainability_dir / "shap_explanation_report.json"
            )

            importance_path = (
                explainability_dir / "shap_feature_importance.csv"
            )

            importance_plot_path = (
                explainability_dir / "shap_feature_importance.png"
            )

            summary_plot_path = (
                explainability_dir / "shap_summary_plot.png"
            )

            shap_report = get_explainability_report(summary)

            if shap_report is None:

                st.warning(
                    "SHAP explanation report was not found. "
                    "Check the pipeline execution logs."
                )

            else:

                status = find_report_value(
                    shap_report,
                    {
                        "status",
                        "explanation_status",
                        "execution_status"
                    }
                )

                if status is None:
                    status = "Report generated"

                status_text = str(status).upper()

                st.subheader("Explanation Status")

                if status_text in [
                    "COMPLETED",
                    "SUCCESS",
                    "SUCCESSFUL"
                ]:

                    st.success(
                        f"SHAP explanation status: {status}"
                    )

                elif status_text in ["FAILED", "ERROR"]:

                    st.error(
                        f"SHAP explanation status: {status}"
                    )

                else:

                    st.info(
                        f"SHAP explanation status: {status}"
                    )

                st.divider()

                st.subheader("Model Information")

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Selected Model",
                    ml_info.get("selected_model", "N/A")
                )

                col2.metric(
                    "Task Type",
                    ml_info.get("task_type", "N/A").title()
                )

                col3.metric(
                    "Target Column",
                    summary.get("target_column") or "N/A"
                )

                st.divider()

                st.subheader("Explanation Statistics")

                rows_explained = find_report_value(
                    shap_report,
                    {
                        "rows_explained",
                        "samples_explained",
                        "explained_rows",
                        "sample_size"
                    }
                )

                original_features = find_report_value(
                    shap_report,
                    {
                        "original_features",
                        "original_feature_count",
                        "input_features",
                        "number_of_original_features"
                    }
                )

                transformed_features = find_report_value(
                    shap_report,
                    {
                        "transformed_features",
                        "transformed_feature_count",
                        "number_of_transformed_features",
                        "feature_count"
                    }
                )

                background_rows = find_report_value(
                    shap_report,
                    {
                        "background_rows",
                        "background_size",
                        "background_samples"
                    }
                )

                stat1, stat2, stat3, stat4 = st.columns(4)

                stat1.metric(
                    "Rows Explained",
                    rows_explained
                    if rows_explained is not None else "N/A"
                )

                stat2.metric(
                    "Original Features",
                    original_features
                    if original_features is not None else "N/A"
                )

                stat3.metric(
                    "Transformed Features",
                    transformed_features
                    if transformed_features is not None else "N/A"
                )

                stat4.metric(
                    "Background Rows",
                    background_rows
                    if background_rows is not None else "N/A"
                )

                st.caption(
                    "SHAP explanations use sampled records and "
                    "background data to estimate feature contributions."
                )

                st.divider()

                st.subheader("Global SHAP Feature Importance")

                if importance_path.exists():

                    importance_df = pd.read_csv(importance_path)

                    if not importance_df.empty:

                        st.markdown("#### Ranked Feature Importance")

                        st.dataframe(
                            importance_df,
                            use_container_width=True,
                            hide_index=True
                        )

                        feature_column = next(
                            (
                                column
                                for column in importance_df.columns
                                if str(column).lower() in [
                                    "feature",
                                    "feature_name",
                                    "features",
                                    "column"
                                ]
                            ),
                            None
                        )

                        numeric_columns = [
                            column
                            for column in importance_df.columns
                            if pd.api.types.is_numeric_dtype(
                                importance_df[column]
                            )
                        ]

                        importance_column = next(
                            (
                                column
                                for column in numeric_columns
                                if any(
                                    word in str(column).lower()
                                    for word in [
                                        "importance",
                                        "mean_abs",
                                        "shap",
                                        "score"
                                    ]
                                )
                            ),
                            numeric_columns[0]
                            if numeric_columns else None
                        )

                        if (
                            feature_column is not None
                            and importance_column is not None
                        ):

                            chart_df = importance_df[
                                [feature_column, importance_column]
                            ].copy()

                            chart_df[importance_column] = pd.to_numeric(
                                chart_df[importance_column],
                                errors="coerce"
                            )

                            chart_df = (
                                chart_df
                                .dropna()
                                .sort_values(
                                    importance_column,
                                    ascending=True
                                )
                                .tail(20)
                            )

                            if not chart_df.empty:

                                st.markdown(
                                    "#### Top 20 Important Features"
                                )

                                st.bar_chart(
                                    chart_df.set_index(feature_column),
                                    horizontal=True
                                )

                    else:

                        st.info(
                            "The SHAP feature importance file is empty."
                        )

                else:

                    st.warning(
                        "SHAP feature importance CSV was not found."
                    )

                st.divider()

                st.subheader("SHAP Feature Importance Visualization")

                if importance_plot_path.exists():

                    st.image(
                        str(importance_plot_path),
                        caption="Global SHAP Feature Importance",
                        use_container_width=True
                    )

                else:

                    st.info(
                        "SHAP feature importance image is unavailable."
                    )

                st.divider()

                st.subheader("SHAP Summary Plot")

                if summary_plot_path.exists():

                    st.image(
                        str(summary_plot_path),
                        caption="SHAP Summary Plot",
                        use_container_width=True
                    )

                    st.caption(
                        "The summary plot shows the distribution "
                        "of SHAP contributions for the sampled records. "
                        "It helps identify how features influence "
                        "model predictions."
                    )

                else:

                    st.info("SHAP summary plot is unavailable.")

                st.divider()

                st.subheader("Download Explainability Results")

                download_col1, download_col2 = st.columns(2)

                with download_col1:

                    if report_path.exists():

                        st.download_button(
                            "Download SHAP Report",
                            data=report_path.read_bytes(),
                            file_name="codatai_shap_report.json",
                            mime="application/json",
                            use_container_width=True
                        )

                    if importance_path.exists():

                        st.download_button(
                            "Download Feature Importance CSV",
                            data=importance_path.read_bytes(),
                            file_name="codatai_shap_feature_importance.csv",
                            mime="text/csv",
                            use_container_width=True
                        )

                with download_col2:

                    if importance_plot_path.exists():

                        st.download_button(
                            "Download Feature Importance Plot",
                            data=importance_plot_path.read_bytes(),
                            file_name="codatai_shap_feature_importance.png",
                            mime="image/png",
                            use_container_width=True
                        )

                    if summary_plot_path.exists():

                        st.download_button(
                            "Download SHAP Summary Plot",
                            data=summary_plot_path.read_bytes(),
                            file_name="codatai_shap_summary_plot.png",
                            mime="image/png",
                            use_container_width=True
                        )


# ============================================================
# 15. VISUALIZATION PAGE
# ============================================================

elif selected_page == "Visualizations":

    page_heading(
        "Visualization Gallery",
        "Explore visual patterns and relationships discovered in your dataset."
    )

    if summary is None:

        st.info("Run the pipeline first.")

    else:

        visualization_dir = resolve_path(
            summary["visualization"]["visualization_directory"]
        )

        chart_files = sorted(
            visualization_dir.glob("*.png")
        )

        if chart_files:

            st.write(
                f"Total charts generated: {len(chart_files)}"
            )

            for start in range(0, len(chart_files), 2):

                columns = st.columns(2)

                for index, column in enumerate(columns):

                    chart_index = start + index

                    if chart_index >= len(chart_files):
                        continue

                    chart_path = chart_files[chart_index]

                    with column:

                        st.subheader(
                            chart_path.stem.replace(
                                "_", " "
                            ).title()
                        )

                        st.image(
                            str(chart_path),
                            use_container_width=True
                        )

        else:

            st.info("No visualizations were generated.")


# ============================================================
# 16. RESEARCH REPORT PAGE
# ============================================================

elif selected_page == "Research Report":

    page_heading(
        "Research Report",
        "Review and download the complete analytics results generated by CoDataAI."
    )

    if summary is None:

        st.info("Run the pipeline first.")

    else:

        report_path = resolve_path(
            summary["reports"]["analytics_report"]
        )

        if report_path.exists():

            report_content = report_path.read_text(
                encoding="utf-8"
            )

            st.success(
                "Analytics report generated successfully."
            )

            with st.expander(
                "Preview Analytics Report",
                expanded=True
            ):

                st.markdown(report_content)

            st.download_button(
                "Download Analytics Report",
                data=report_content,
                file_name="codatai_analytics_report.md",
                mime="text/markdown",
                use_container_width=True
            )

        summary_path = resolve_path(
            summary["pipeline_summary_path"]
        )

        if summary_path.exists():

            summary_content = summary_path.read_text(
                encoding="utf-8"
            )

            st.download_button(
                "Download Pipeline Summary",
                data=summary_content,
                file_name="codatai_pipeline_summary.json",
                mime="application/json",
                use_container_width=True
            )

        run_dir = get_run_directory(summary)

        for filename, label in [
            ("cleaned_dataset.csv", "Cleaned Dataset"),
            ("engineered_dataset.csv", "Engineered Dataset")
        ]:

            file_path = run_dir / "processed" / filename

            if file_path.exists():

                st.download_button(
                    f"Download {label}",
                    data=file_path.read_bytes(),
                    file_name=filename,
                    mime="text/csv"
                )


# ============================================================
# 17. AGENT LOGS PAGE
# ============================================================

elif selected_page == "Agent Logs":

    page_heading(
        "Agent Execution Logs",
        "Inspect the execution history and activity of your multi-agent system."
    )

    if summary is None:

        st.info("No pipeline execution is available yet.")

    else:

        st.success(
            "Pipeline status: " + summary["pipeline_status"]
        )

        st.subheader("Agents Completed")

        for agent in summary["agents_completed"]:

            st.write("✓", agent)

        st.divider()

        st.subheader("Execution Details")

        if st.session_state.pipeline_logs:

            st.text_area(
                "Pipeline Logs",
                value=st.session_state.pipeline_logs,
                height=500
            )

            st.download_button(
                "Download Execution Logs",
                data=st.session_state.pipeline_logs,
                file_name="codatai_execution_logs.txt",
                mime="text/plain"
            )

        else:

            st.info("No execution logs are available.")


# ============================================================
# 18. FOOTER
# ============================================================

st.divider()

render_html("""
<div class="footer-text">

    <strong style="color:#79D2FF;">CoDataAI</strong>

    &nbsp; | &nbsp;

    Collaborative Multi-Agent Analytics Framework

    &nbsp; | &nbsp;

    Final-Year Research Project

</div>
""")
