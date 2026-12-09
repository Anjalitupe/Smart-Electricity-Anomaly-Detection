# ==============================================================================
# SMARTENERGY: SMART ELECTRICITY CONSUMPTION ANOMALY DETECTION SYSTEM
# Enterprise SaaS Web Application for Historical Energy Telemetry & Anomaly Intelligence
# Machine Learning: Unsupervised Isolation Forest (100 Trees, 5% Contamination)
# ==============================================================================

import html
import json
import os
import sys
from datetime import datetime
import pandas as pd
import numpy as np
import joblib
import streamlit as st
import streamlit.components.v1 as components
import altair as alt
import database as db
import preprocessing as prep
import prediction as pred_engine

# ------------------------------------------------------------------------------
# 1. Page Configuration & Professional Styling System
# ------------------------------------------------------------------------------

st.set_page_config(
    page_title="SmartEnergy | Electricity Anomaly Detection",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Enterprise SaaS Light-Theme Design System (White, Mint & Emerald Palette)
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');

    /* Global Base */
    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    }

    .stApp {
        background-color: #f8fafc;
        color: #1e293b;
    }

    .block-container {
        padding-top: 1.25rem;
        padding-bottom: 2.5rem;
        max-width: 1440px;
    }

    /* Subtle Entrance Animation */
    @keyframes fadeIn {
        from {
            opacity: 0;
            transform: translateY(3px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }

    .page-header, .summary-band, .result-card-normal,
    .result-card-anomaly, .profile-card, .workflow-card {
        animation: fadeIn 0.2s cubic-bezier(0.16, 1, 0.3, 1) forwards;
    }

    /* Typography */
    h1, h2, h3, h4, h5, h6 {
        color: #0f172a;
        font-weight: 700;
        letter-spacing: -0.025em;
    }

    h1 {
        font-size: 1.85rem !important;
        line-height: 1.25 !important;
        margin-bottom: 0.25rem !important;
    }

    h2 {
        font-size: 1.25rem !important;
        margin-top: 0.5rem !important;
        margin-bottom: 0.35rem !important;
    }

    h3 {
        font-size: 1.02rem !important;
        margin-top: 0.35rem !important;
        color: #0f172a !important;
    }

    p, span, label {
        color: #334155;
    }

    /* Page Contextual Header */
    .page-header {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 1.2rem 1.5rem;
        margin-bottom: 1.25rem;
        display: flex;
        justify-content: space-between;
        align-items: center;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.03);
    }

    .page-header-content {
        max-width: 860px;
    }

    .brand-badge {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        background: #ecfdf5;
        color: #047857;
        font-size: 0.72rem;
        font-weight: 700;
        padding: 0.2rem 0.6rem;
        border-radius: 9999px;
        border: 1px solid #a7f3d0;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        margin-bottom: 0.35rem;
    }

    .page-header-title {
        font-size: 1.65rem;
        font-weight: 800;
        color: #0f172a;
        margin: 0;
        letter-spacing: -0.025em;
    }

    .page-header-subtitle {
        font-size: 0.88rem;
        color: #64748b;
        margin-top: 0.25rem;
        margin-bottom: 0;
        line-height: 1.45;
    }

    .header-status-pill {
        background: #ecfdf5;
        border: 1px solid #a7f3d0;
        color: #065f46;
        font-size: 0.78rem;
        font-weight: 600;
        padding: 0.35rem 0.8rem;
        border-radius: 9999px;
        display: flex;
        align-items: center;
        gap: 7px;
        white-space: nowrap;
    }

    .status-dot-active {
        width: 7px;
        height: 7px;
        border-radius: 50%;
        background: #10b981;
        box-shadow: 0 0 0 3px rgba(16, 185, 129, 0.2);
    }

    /* Executive Telemetry Summary Band */
    .summary-band {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 1rem 1.35rem;
        margin-bottom: 1.25rem;
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 1.25rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.03);
    }

    .summary-item {
        padding: 0.2rem 0.5rem;
        border-right: 1px solid #f1f5f9;
    }

    .summary-item:last-child {
        border-right: none;
    }

    .summary-label {
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #64748b;
        margin-bottom: 0.25rem;
    }

    .summary-value {
        font-size: 1.65rem;
        font-weight: 800;
        color: #0f172a;
        line-height: 1.2;
        letter-spacing: -0.03em;
    }

    .summary-unit {
        font-size: 0.9rem;
        font-weight: 600;
        color: #64748b;
    }

    .summary-caption {
        font-size: 0.74rem;
        color: #94a3b8;
        margin-top: 0.25rem;
    }

    /* Streamlit Container Border Override (Proper Card Surface Without Empty Panels) */
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background: #ffffff !important;
        border: 1px solid #e2e8f0 !important;
        border-radius: 12px !important;
        padding: 1.2rem 1.35rem !important;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.03) !important;
        margin-bottom: 1rem !important;
    }

    /* Highlight Feed Items */
    .highlight-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 0.6rem 0.75rem;
        border-radius: 8px;
        background: #f8fafc;
        border: 1px solid #f1f5f9;
        margin-bottom: 0.45rem;
        font-size: 0.82rem;
    }

    .highlight-row:hover {
        background: #f1f5f9;
    }

    .highlight-time {
        font-weight: 600;
        color: #334155;
    }

    .highlight-power {
        font-weight: 700;
        color: #0f172a;
    }

    .highlight-score {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.76rem;
        color: #dc2626;
        font-weight: 600;
    }

    /* Result Cards */
    .result-card-normal {
        background: #f0fdf4;
        border: 1px solid #bbf7d0;
        border-left: 4px solid #10b981;
        border-radius: 10px;
        padding: 1.2rem 1.35rem;
        margin-bottom: 0.85rem;
    }

    .result-card-anomaly {
        background: #fef2f2;
        border: 1px solid #fecaca;
        border-left: 4px solid #ef4444;
        border-radius: 10px;
        padding: 1.2rem 1.35rem;
        margin-bottom: 0.85rem;
    }

    .status-badge-normal {
        display: inline-flex;
        align-items: center;
        gap: 5px;
        background: #dcfce7;
        color: #15803d;
        font-size: 0.74rem;
        font-weight: 700;
        padding: 0.2rem 0.6rem;
        border-radius: 9999px;
        border: 1px solid #bbf7d0;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 0.5rem;
    }

    .status-badge-anomaly {
        display: inline-flex;
        align-items: center;
        gap: 5px;
        background: #fee2e2;
        color: #b91c1c;
        font-size: 0.74rem;
        font-weight: 700;
        padding: 0.2rem 0.6rem;
        border-radius: 9999px;
        border: 1px solid #fecaca;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 0.5rem;
    }

    /* Notice & Callout */
    .notice-box {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-left: 3px solid #0d9488;
        border-radius: 8px;
        padding: 0.75rem 1rem;
        font-size: 0.78rem;
        color: #475569;
        line-height: 1.45;
        margin-top: 0.85rem;
    }

    /* Workflow Cards */
    .workflow-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 1rem 0.9rem;
        text-align: center;
        height: 100%;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.02);
        transition: transform 0.15s ease, border-color 0.15s ease;
    }

    .workflow-card:hover {
        transform: translateY(-2px);
        border-color: #10b981;
    }

    .workflow-num {
        font-size: 0.68rem;
        font-weight: 800;
        color: #0d9488;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin-bottom: 0.25rem;
    }

    .workflow-name {
        font-size: 0.88rem;
        font-weight: 700;
        color: #0f172a;
        margin-bottom: 0.25rem;
    }

    .workflow-text {
        font-size: 0.76rem;
        color: #64748b;
        line-height: 1.35;
    }

    /* Profile Cards */
    .profile-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 1.25rem 1.45rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.03);
        margin-bottom: 1.15rem;
    }

    .profile-card-title {
        font-size: 0.98rem;
        font-weight: 700;
        color: #0f172a;
        margin-bottom: 0.75rem;
        padding-bottom: 0.4rem;
        border-bottom: 1px solid #f1f5f9;
        display: flex;
        align-items: center;
        gap: 8px;
    }

    .profile-info-row {
        display: flex;
        justify-content: space-between;
        padding: 0.45rem 0;
        font-size: 0.84rem;
        border-bottom: 1px solid #f8fafc;
    }

    .profile-info-label {
        color: #64748b;
        font-weight: 500;
    }

    .profile-info-val {
        color: #0f172a;
        font-weight: 600;
        text-align: right;
    }

    /* Custom SaaS Navigation Sidebar */
    section[data-testid="stSidebar"] {
        background-color: #ffffff !important;
        border-right: 1px solid #e2e8f0 !important;
    }

    section[data-testid="stSidebar"] .block-container {
        padding-top: 1.5rem !important;
        padding-bottom: 1.5rem !important;
    }

    /* Redesign Streamlit Radio as Professional SaaS Tabs */
    div[data-testid="stRadio"] > div {
        gap: 4px !important;
    }

    div[data-testid="stRadio"] label {
        background: transparent !important;
        border: 1px solid transparent !important;
        border-left: 3px solid transparent !important;
        border-radius: 8px !important;
        padding: 0.6rem 0.85rem !important;
        cursor: pointer !important;
        transition: all 0.15s ease-in-out !important;
        display: flex !important;
        align-items: center !important;
        font-weight: 500 !important;
        font-size: 0.88rem !important;
        color: #334155 !important;
        margin-bottom: 2px !important;
    }

    div[data-testid="stRadio"] label:hover {
        background: #f0fdf4 !important;
        color: #065f46 !important;
    }

    /* Selected state: subtle mint background with emerald left indicator */
    div[data-testid="stRadio"] label:has(input:checked),
    div[data-testid="stRadio"] label[data-checked="true"] {
        background: #ecfdf5 !important;
        border-color: #a7f3d0 !important;
        border-left: 4px solid #059669 !important;
        color: #065f46 !important;
        font-weight: 700 !important;
        box-shadow: 0 1px 2px rgba(16, 185, 129, 0.06) !important;
    }

    /* Hide the native radio bullet circle across all engines */
    div[data-testid="stRadio"] label div[data-testid="stRadioButton"],
    div[data-testid="stRadio"] label div[role="radio"],
    div[data-testid="stRadio"] label input[type="radio"] {
        display: none !important;
        visibility: hidden !important;
        width: 0 !important;
        height: 0 !important;
        margin: 0 !important;
        opacity: 0 !important;
    }

    /* ==========================================================================
       BUTTON STYLING SYSTEM (LIGHT THEME CONSISTENCY)
       ========================================================================== */

    /* 1. Standard Secondary / Preset / Profile Sign Out Buttons (Pale Green Theme) */
    div.stButton button,
    div[data-testid="stButton"] button,
    button[data-testid="stBaseButton-secondary"] {
        background-color: #f0fdf4 !important;
        color: #166534 !important;
        border: 1px solid #d1fae5 !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
        padding: 0.5rem 1rem !important;
        transition: all 0.16s ease !important;
        font-size: 0.86rem !important;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.02) !important;
    }

    div.stButton button *,
    div[data-testid="stButton"] button *,
    button[data-testid="stBaseButton-secondary"] * {
        color: #166534 !important;
    }

    div.stButton button:hover,
    div[data-testid="stButton"] button:hover,
    button[data-testid="stBaseButton-secondary"]:hover {
        background-color: #dcfce7 !important;
        border-color: #a7f3d0 !important;
        color: #166534 !important;
    }

    div.stButton button:hover *,
    div[data-testid="stButton"] button:hover *,
    button[data-testid="stBaseButton-secondary"]:hover * {
        color: #166534 !important;
    }

    /* 2. Primary Action Buttons (Check Consumption, CSV Export) */
    div.stButton button[kind="primary"],
    div[data-testid="stButton"] button[kind="primary"],
    button[data-testid="stBaseButton-primary"],
    div.stDownloadButton button,
    div[data-testid="stDownloadButton"] button {
        background-color: #ccfbf1 !important;
        color: #115e59 !important;
        border: 1px solid #99f6e4 !important;
        box-shadow: 0 1px 3px rgba(13, 148, 136, 0.08) !important;
        border-radius: 8px !important;
        font-weight: 700 !important;
        padding: 0.5rem 1rem !important;
        transition: all 0.16s ease !important;
        font-size: 0.86rem !important;
    }

    div.stButton button[kind="primary"] *,
    div[data-testid="stButton"] button[kind="primary"] *,
    button[data-testid="stBaseButton-primary"] *,
    div.stDownloadButton button *,
    div[data-testid="stDownloadButton"] button * {
        color: #115e59 !important;
    }

    div.stButton button[kind="primary"]:hover,
    div[data-testid="stButton"] button[kind="primary"]:hover,
    button[data-testid="stBaseButton-primary"]:hover,
    div.stDownloadButton button:hover,
    div[data-testid="stDownloadButton"] button:hover {
        background-color: #99f6e4 !important;
        border-color: #5eead4 !important;
        color: #0f766e !important;
        box-shadow: 0 2px 6px rgba(13, 148, 136, 0.15) !important;
    }

    div.stButton button[kind="primary"]:hover *,
    div[data-testid="stButton"] button[kind="primary"]:hover *,
    button[data-testid="stBaseButton-primary"]:hover *,
    div.stDownloadButton button:hover *,
    div[data-testid="stDownloadButton"] button:hover * {
        color: #0f766e !important;
    }

    /* 3. Dedicated Login Form Submit Button */
    div[data-testid="stFormSubmitButton"] button,
    div.stFormSubmitButton button,
    div[data-testid="stForm"] div[data-testid="stFormSubmitButton"] button,
    div[data-testid="stForm"] div.stFormSubmitButton button,
    button[data-testid="stBaseButton-secondaryFormSubmit"],
    button[data-testid="stBaseButton-primaryFormSubmit"] {
        background-color: #d1fae5 !important;
        color: #065f46 !important;
        border: 1px solid #a7f3d0 !important;
        font-weight: 700 !important;
        border-radius: 8px !important;
        padding: 0.5rem 1rem !important;
        box-shadow: 0 1px 3px rgba(16, 185, 129, 0.08) !important;
        transition: all 0.16s ease !important;
    }

    div[data-testid="stFormSubmitButton"] button *,
    div.stFormSubmitButton button *,
    div[data-testid="stForm"] div[data-testid="stFormSubmitButton"] button *,
    div[data-testid="stForm"] div.stFormSubmitButton button *,
    button[data-testid="stBaseButton-secondaryFormSubmit"] *,
    button[data-testid="stBaseButton-primaryFormSubmit"] * {
        color: #065f46 !important;
    }

    div[data-testid="stFormSubmitButton"] button:hover,
    div.stFormSubmitButton button:hover,
    div[data-testid="stForm"] div[data-testid="stFormSubmitButton"] button:hover,
    div[data-testid="stForm"] div.stFormSubmitButton button:hover,
    button[data-testid="stBaseButton-secondaryFormSubmit"]:hover,
    button[data-testid="stBaseButton-primaryFormSubmit"]:hover {
        background-color: #a7f3d0 !important;
        border-color: #6ee7b7 !important;
        color: #065f46 !important;
    }

    div[data-testid="stFormSubmitButton"] button:hover *,
    div.stFormSubmitButton button:hover *,
    div[data-testid="stForm"] div[data-testid="stFormSubmitButton"] button:hover *,
    div[data-testid="stForm"] div.stFormSubmitButton button:hover *,
    button[data-testid="stBaseButton-secondaryFormSubmit"]:hover *,
    button[data-testid="stBaseButton-primaryFormSubmit"]:hover * {
        color: #065f46 !important;
    }

    /* 4. Sidebar Sign Out Button */
    section[data-testid="stSidebar"] div.stButton button,
    section[data-testid="stSidebar"] div[data-testid="stButton"] button,
    section[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"] {
        background-color: #f0fdf4 !important;
        color: #166534 !important;
        border: 1px solid #d1fae5 !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
        padding: 0.5rem 1rem !important;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.02) !important;
        transition: all 0.16s ease !important;
    }

    section[data-testid="stSidebar"] div.stButton button *,
    section[data-testid="stSidebar"] div[data-testid="stButton"] button *,
    section[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"] * {
        color: #166534 !important;
    }

    section[data-testid="stSidebar"] div.stButton button:hover,
    section[data-testid="stSidebar"] div[data-testid="stButton"] button:hover,
    section[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"]:hover {
        background-color: #dcfce7 !important;
        border-color: #a7f3d0 !important;
        color: #166534 !important;
    }

    section[data-testid="stSidebar"] div.stButton button:hover *,
    section[data-testid="stSidebar"] div[data-testid="stButton"] button:hover *,
    section[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"]:hover * {
        color: #166534 !important;
    }

    /* Input Fields */
    div[data-testid="stTextInput"] input,
    div[data-testid="stNumberInput"] input,
    div[data-testid="stSelectbox"] select {
        border-radius: 8px !important;
        border: 1px solid #cbd5e1 !important;
        font-size: 0.88rem !important;
    }

    div[data-testid="stTextInput"] input:focus,
    div[data-testid="stNumberInput"] input:focus {
        border-color: #059669 !important;
        box-shadow: 0 0 0 3px rgba(5, 150, 105, 0.12) !important;
    }

    /* Interactive Sliders (Teal / Emerald Palette) */
    div[data-testid="stSlider"] [role="slider"] {
        background-color: #0d9488 !important;
        border-color: #0d9488 !important;
    }

    div[data-testid="stSlider"] div[data-baseweb="slider"] div[role="presentation"] > div:first-child {
        background-color: #99f6e4 !important;
    }

    /* Dataframe tables */
    div[data-testid="stDataFrame"] {
        border: 1px solid #e2e8f0 !important;
        border-radius: 10px !important;
        overflow: hidden !important;
    }

    /* Custom SaaS Footer */
    .custom-footer {
        text-align: center;
        padding: 2rem 0 1rem 0;
        color: #94a3b8;
        font-size: 0.78rem;
        border-top: 1px solid #e2e8f0;
        margin-top: 3.5rem;
        line-height: 1.55;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# ------------------------------------------------------------------------------
# 2. Resource & Dataset Loaders (Cached for Instant Rendering)
# ------------------------------------------------------------------------------

MODEL_PATH = os.path.join("model", "isolation_forest_model.pkl")
MODEL_V2_PATH = os.path.join("model", "anomaly_detector_v2.pkl")
EVAL_REPORT_PATH = os.path.join("model", "evaluation_report.json")
DATASET_PATH = os.path.join("data", "household_power_consumption.txt")


@st.cache_resource
def load_trained_model():
    """
    Loads and caches the preserved Version 1 (6-feature) Isolation Forest model.
    Cached via @st.cache_resource so it is loaded into memory only once.
    """
    return pred_engine.load_v1_model(MODEL_PATH)


@st.cache_resource
def load_v2_model_bundle():
    """
    Lazily loads and caches the Version 2 time-series anomaly detection bundle
    only when Version 2 historical monitoring is requested.
    """
    if not os.path.exists(MODEL_V2_PATH):
        return None
    return pred_engine.load_v2_bundle(MODEL_V2_PATH)


@st.cache_data
def load_and_preprocess_dataset():
    """
    Loads and preprocesses 100,000 observations from the UCI electricity dataset
    via the shared preprocessing pipeline and computes Version 1 batch predictions.
    Version 2 time-series predictions are lazily loaded via `load_v2_historical_dataset()`
    only when requested, keeping cold application startup fast.
    """
    df, _ = prep.load_and_prepare_v1(filepath=DATASET_PATH, nrows=100000)
    model = load_trained_model()
    return pred_engine.predict_batch_v1(model, df)


@st.cache_data
def load_v2_historical_dataset():
    """
    Lazily computes and caches Version 2 causal time-series features and anomaly
    predictions (requiring 60 prior observations) when selected in Anomaly Monitoring.
    """
    df = load_and_preprocess_dataset()
    v2_bundle = load_v2_model_bundle()
    if v2_bundle is not None and len(df) > prep.V2_WARMUP_ROWS:
        return pred_engine.predict_historical_v2(df, v2_bundle=v2_bundle, use_tuned_threshold=False)
    out = df.copy()
    out["V2_Available"] = False
    out["V2_Prediction"] = 0
    out["V2_Anomaly_Score"] = np.nan
    out["V2_Status"] = "Unavailable"
    return out


@st.cache_data
def get_overview_aggregates():
    """
    Computes and caches Overview KPIs, hourly resampled time-series, top-5 outliers,
    and diurnal chart DataFrames once per session cache lifecycle.
    """
    data = load_and_preprocess_dataset()
    total_readings = int(len(data))
    average_power = float(data["Global_active_power"].mean())
    maximum_power = float(data["Global_active_power"].max())
    std_power = float(data["Global_active_power"].std())
    median_power = float(data["Global_active_power"].median())

    is_anom = (data["Prediction"] == -1).astype(np.int32)
    potential_anomalies = int(is_anom.sum())
    anomaly_percentage = (potential_anomalies / total_readings) * 100.0 if total_readings else 0.0

    ts_work = pd.DataFrame({
        "DateTime": data["DateTime"],
        "Global_active_power": data["Global_active_power"],
        "Is_Anomaly": is_anom,
        "Anomaly_Score": data["Anomaly_Score"],
    })
    hourly_df = (
        ts_work.set_index("DateTime")
        .resample("1h")
        .agg({
            "Global_active_power": "mean",
            "Is_Anomaly": "sum",
            "Anomaly_Score": "min",
        })
        .dropna()
        .reset_index()
    )
    hourly_df.columns = ["DateTime", "Active_Power", "Anomaly_Count", "Min_Score"]
    hourly_df["Anomaly_Count"] = hourly_df["Anomaly_Count"].astype(int)
    hourly_df["Status"] = np.where(
        hourly_df["Anomaly_Count"] > 0,
        "⚠️ Potential Anomaly (" + hourly_df["Anomaly_Count"].astype(str) + " flagged)",
        "Normal Baseline",
    )

    top_anomalies = data.nsmallest(5, "Anomaly_Score")[
        ["Date", "Time", "Hour", "Global_active_power", "Anomaly_Score"]
    ].copy()

    hourly_avg = data.groupby("Hour")["Global_active_power"].mean().reset_index()
    hourly_avg.columns = ["Hour", "Average_Power"]

    hourly_anom = (
        data[data["Prediction"] == -1]
        .groupby("Hour")
        .size()
        .reindex(range(24), fill_value=0)
        .reset_index()
    )
    hourly_anom.columns = ["Hour", "Count"]

    status_df = data["Status"].value_counts().reset_index()
    status_df.columns = ["Status", "Count"]
    status_df["Percentage"] = (status_df["Count"] / total_readings * 100).round(2)

    weekday_mean = float(data.loc[data["Weekend"] == 0, "Global_active_power"].mean())
    weekend_mean = float(data.loc[data["Weekend"] == 1, "Global_active_power"].mean())

    return {
        "total_readings": total_readings,
        "average_power": average_power,
        "maximum_power": maximum_power,
        "std_power": std_power,
        "median_power": median_power,
        "potential_anomalies": potential_anomalies,
        "anomaly_percentage": anomaly_percentage,
        "hourly_df": hourly_df,
        "top_anomalies": top_anomalies,
        "hourly_avg": hourly_avg,
        "hourly_anom": hourly_anom,
        "status_df": status_df,
        "weekday_mean": weekday_mean,
        "weekend_mean": weekend_mean,
    }


@st.cache_data
def get_analytics_diurnal_stats():
    """Caches diurnal hourly and day-of-week averages for the Analytics page."""
    data = load_and_preprocess_dataset()
    hourly_avg = data.groupby("Hour")["Global_active_power"].mean().reset_index()
    hourly_avg.columns = ["Hour", "Average_Power"]

    dow_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    dow_avg = data.groupby("Day_of_Week")["Global_active_power"].mean().reset_index()
    dow_avg["Day_Name"] = dow_avg["Day_of_Week"].map(lambda d: dow_names[int(d)])
    dow_avg["Is_Weekend"] = np.where(dow_avg["Day_of_Week"] >= 5, "Weekend", "Weekday")
    return hourly_avg, dow_avg, dow_names


@st.cache_data
def load_evaluation_report():
    """Loads and caches the structured model evaluation JSON report if present."""
    if not os.path.exists(EVAL_REPORT_PATH):
        return None
    with open(EVAL_REPORT_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def configure_animated_chart(chart):
    """
    Configures SVG rendering for Altair / Vega-Lite charts to enable
    crisp rendering while preserving interactive tooltips, zoom, and pan.
    """
    if chart is not None:
        chart.usermeta = {"embedOptions": {"renderer": "svg"}}
    return chart


ANOMALY_EXPORT_COLUMNS = [
    "Date",
    "Time",
    "Global_active_power",
    "Hour",
    "Day_of_Week",
    "Weekend",
    "Active_Score",
    "Severity_Tier",
    "Active_Status",
]


def prepare_anomaly_csv_export(filtered_df: pd.DataFrame) -> bytes:
    """
    Formats filtered anomaly surveillance rows into UTF-8 CSV bytes with
    standardized column names. Safely handles empty DataFrames by emitting
    a valid header-only CSV payload.
    """
    if filtered_df is None or filtered_df.empty:
        empty_df = pd.DataFrame(columns=[
            "Date", "Time", "Active Power (kW)", "Hour", "Day_of_Week",
            "Weekend", "Anomaly_Score", "Severity_Tier", "Status",
        ])
        return empty_df.to_csv(index=False).encode("utf-8")

    cols_present = [c for c in ANOMALY_EXPORT_COLUMNS if c in filtered_df.columns]
    export_df = filtered_df[cols_present].rename(columns={
        "Global_active_power": "Active Power (kW)",
        "Active_Score": "Anomaly_Score",
        "Active_Status": "Status",
    }).copy()
    if "Active Power (kW)" in export_df.columns:
        export_df["Active Power (kW)"] = pd.to_numeric(export_df["Active Power (kW)"], errors="coerce").round(4)
    if "Anomaly_Score" in export_df.columns:
        export_df["Anomaly_Score"] = pd.to_numeric(export_df["Anomaly_Score"], errors="coerce").round(6)
    return export_df.to_csv(index=False).encode("utf-8")


def prepare_history_csv_export(history_df: pd.DataFrame) -> bytes:
    """
    Formats persistent manual consumption check history into UTF-8 CSV bytes.
    Safely handles empty DataFrames by returning a header-only CSV payload.
    """
    if history_df is None or history_df.empty:
        empty_df = pd.DataFrame(columns=[
            "id", "Timestamp", "Operator", "Power (kW)", "Hour", "Day",
            "Month", "Day_of_Week", "Weekend", "Status", "Decision Score", "Preset",
        ])
        return empty_df.to_csv(index=False).encode("utf-8")
    return history_df.to_csv(index=False).encode("utf-8")


# ------------------------------------------------------------------------------
# 3. Session State & Authentication Initialization
# ------------------------------------------------------------------------------

# Safe database initialization (idempotent; preserves existing records)
db.init_db()

if "authenticated" not in st.session_state:
    st.session_state.authenticated = False

if "username" not in st.session_state:
    st.session_state.username = ""

if "user_role" not in st.session_state:
    st.session_state.user_role = "Energy Analyst"

if "user_id" not in st.session_state:
    st.session_state.user_id = None

if "last_preset_used" not in st.session_state:
    st.session_state.last_preset_used = None

if "sample_power" not in st.session_state:
    st.session_state.sample_power = 1.6

if "sample_hour" not in st.session_state:
    st.session_state.sample_hour = 14

if "sample_day" not in st.session_state:
    st.session_state.sample_day = 15

if "sample_month" not in st.session_state:
    st.session_state.sample_month = 6

if "sample_day_of_week" not in st.session_state:
    st.session_state.sample_day_of_week = 2

if "sample_weekend" not in st.session_state:
    st.session_state.sample_weekend = 0

if "nav_selection" not in st.session_state:
    st.session_state.nav_selection = "Overview"


# ------------------------------------------------------------------------------
# 4. View Component: Dedicated SaaS Sign-In Portal (Polished Single Card)
# ------------------------------------------------------------------------------

def render_login_page():
    """
    Renders a cohesive, modern authentication portal.
    Features a balanced split layout with brand showcase on left and
    a single, beautifully aligned authentication card on right with light-mint button.
    """
    st.markdown(
        """
        <style>
        section[data-testid="stSidebar"],
        [data-testid="stSidebarCollapsedControl"],
        [data-testid="stExpandSidebarButton"] {
            display: none !important;
            visibility: hidden !important;
            width: 0 !important;
        }
        .stApp {
            background: linear-gradient(145deg, #f0fdf4 0%, #ecfdf5 45%, #f8fafc 100%) !important;
        }
        .login-hero-card {
            background: #ffffff;
            border: 1px solid #d1fae5;
            border-radius: 16px;
            padding: 2.25rem 2.2rem;
            box-shadow: 0 4px 20px -4px rgba(16, 185, 129, 0.08);
            height: 100%;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
        }
        /* Make the Streamlit form on the login page act as the cohesive authentication card */
        div[data-testid="stForm"] {
            background: #ffffff !important;
            border: 1px solid #e2e8f0 !important;
            border-radius: 16px !important;
            padding: 2.25rem 2.25rem 1.75rem 2.25rem !important;
            box-shadow: 0 10px 25px -5px rgba(15, 23, 42, 0.05), 0 4px 10px -3px rgba(15, 23, 42, 0.02) !important;
        }
        /* Login Sign In Button - Pale Mint & Emerald */
        div[data-testid="stFormSubmitButton"] button,
        div.stFormSubmitButton button,
        div[data-testid="stForm"] div[data-testid="stFormSubmitButton"] button,
        div[data-testid="stForm"] div.stFormSubmitButton button,
        button[data-testid="stBaseButton-secondaryFormSubmit"],
        button[data-testid="stBaseButton-primaryFormSubmit"] {
            background-color: #d1fae5 !important;
            color: #065f46 !important;
            border: 1px solid #a7f3d0 !important;
            font-weight: 700 !important;
            border-radius: 8px !important;
            padding: 0.5rem 1rem !important;
            box-shadow: 0 1px 3px rgba(16, 185, 129, 0.08) !important;
            transition: all 0.16s ease !important;
        }
        div[data-testid="stFormSubmitButton"] button *,
        div.stFormSubmitButton button *,
        div[data-testid="stForm"] div[data-testid="stFormSubmitButton"] button *,
        div[data-testid="stForm"] div.stFormSubmitButton button *,
        button[data-testid="stBaseButton-secondaryFormSubmit"] *,
        button[data-testid="stBaseButton-primaryFormSubmit"] * {
            color: #065f46 !important;
        }
        div[data-testid="stFormSubmitButton"] button:hover,
        div.stFormSubmitButton button:hover,
        div[data-testid="stForm"] div[data-testid="stFormSubmitButton"] button:hover,
        div[data-testid="stForm"] div.stFormSubmitButton button:hover,
        button[data-testid="stBaseButton-secondaryFormSubmit"]:hover,
        button[data-testid="stBaseButton-primaryFormSubmit"]:hover {
            background-color: #a7f3d0 !important;
            border-color: #6ee7b7 !important;
            color: #065f46 !important;
        }
        div[data-testid="stFormSubmitButton"] button:hover *,
        div.stFormSubmitButton button:hover *,
        div[data-testid="stForm"] div[data-testid="stFormSubmitButton"] button:hover *,
        div[data-testid="stForm"] div.stFormSubmitButton button:hover *,
        button[data-testid="stBaseButton-secondaryFormSubmit"]:hover *,
        button[data-testid="stBaseButton-primaryFormSubmit"]:hover * {
            color: #065f46 !important;
        }
        .brand-mark {
            display: flex;
            align-items: center;
            gap: 12px;
            margin-bottom: 1.25rem;
        }
        .brand-icon {
            width: 44px;
            height: 44px;
            border-radius: 10px;
            background: linear-gradient(135deg, #059669 0%, #0d9488 100%);
            display: flex;
            align-items: center;
            justify-content: center;
            color: #ffffff;
            font-size: 1.4rem;
            box-shadow: 0 4px 12px rgba(5, 150, 105, 0.25);
        }
        .brand-title {
            font-size: 1.55rem;
            font-weight: 800;
            color: #0f172a;
            letter-spacing: -0.03em;
            line-height: 1.1;
        }
        .brand-tagline {
            font-size: 0.74rem;
            font-weight: 700;
            color: #059669;
            text-transform: uppercase;
            letter-spacing: 0.07em;
        }
        .tech-pill {
            display: flex;
            align-items: flex-start;
            gap: 10px;
            padding: 0.65rem 0.85rem;
            background: #f8fafc;
            border: 1px solid #e2e8f0;
            border-radius: 8px;
            margin-top: 0.65rem;
        }
        .tech-pill-dot {
            width: 8px;
            height: 8px;
            border-radius: 50%;
            background: #10b981;
            margin-top: 5px;
            flex-shrink: 0;
        }
        </style>
        """,
        unsafe_allow_html=True
    )

    st.markdown("<div style='height: 2rem;'></div>", unsafe_allow_html=True)
    hero_col, login_col = st.columns([1.1, 1], gap="large")

    with hero_col:
        # Left Panel: Brand & Technical Showcase
        st.markdown(
            """
<div class="login-hero-card">
<div>
  <div class="brand-mark">
    <div class="brand-icon">⚡</div>
    <div>
      <div class="brand-title">SmartEnergy</div>
      <div class="brand-tagline">Anomaly Intelligence Console</div>
    </div>
  </div>
  <h2 style="font-size: 1.65rem !important; font-weight: 800; color: #0f172a; line-height: 1.3; margin-bottom: 0.7rem; letter-spacing: -0.025em;">
    Historical Electricity Telemetry & Unsupervised Anomaly Detection
  </h2>
  <p style="font-size: 0.9rem; color: #475569; line-height: 1.55; margin-bottom: 1.15rem;">
    Enterprise intelligence platform analyzing historical smart meter observations, identifying abnormal load variations, and profiling diurnal consumption cycles using machine learning.
  </p>
  <!-- Clean SVG Telemetry Baseline Illustration -->
  <div style="background: #f0fdf4; border: 1px solid #d1fae5; border-radius: 12px; padding: 14px 16px; margin-bottom: 1.15rem;">
    <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
      <span style="font-size: 0.74rem; font-weight: 700; color: #047857; text-transform: uppercase; letter-spacing: 0.06em;">Baseline Model Envelope</span>
      <span style="font-size: 0.72rem; font-weight: 600; color: #059669; background: #ffffff; padding: 2px 8px; border-radius: 9999px; border: 1px solid #a7f3d0;">Isolation Forest Active</span>
    </div>
    <svg viewBox="0 0 380 75" style="width: 100%; height: 68px; display: block;" xmlns="http://www.w3.org/2000/svg">
      <defs>
        <linearGradient id="loadGrad" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stop-color="#059669" stop-opacity="0.25"/>
          <stop offset="100%" stop-color="#059669" stop-opacity="0.0"/>
        </linearGradient>
      </defs>
      <line x1="0" y1="20" x2="380" y2="20" stroke="#d1fae5" stroke-width="1" stroke-dasharray="3 3"/>
      <line x1="0" y1="50" x2="380" y2="50" stroke="#d1fae5" stroke-width="1" stroke-dasharray="3 3"/>
      <path d="M 0,55 Q 35,50 70,38 T 140,42 T 205,14 T 275,44 T 345,48 L 380,46 L 380,75 L 0,75 Z" fill="url(#loadGrad)"/>
      <path d="M 0,55 Q 35,50 70,38 T 140,42 T 205,14 T 275,44 T 345,48 L 380,46" fill="none" stroke="#059669" stroke-width="2.2" stroke-linecap="round"/>
      <circle cx="205" cy="14" r="4.5" fill="#dc2626"/>
      <circle cx="205" cy="14" r="9" fill="none" stroke="#dc2626" stroke-width="1.2" opacity="0.6"/>
      <text x="216" y="14" fill="#dc2626" font-size="9" font-weight="700" font-family="sans-serif">Statistical Deviation</text>
    </svg>
  </div>
</div>
<div>
  <div class="tech-pill">
    <div class="tech-pill-dot"></div>
    <div>
      <div style="font-size: 0.82rem; font-weight: 700; color: #0f172a;">100,000 Historical Observations</div>
      <div style="font-size: 0.74rem; color: #64748b;">UCI household power consumption telemetry loaded and preprocessed.</div>
    </div>
  </div>
  <div class="tech-pill">
    <div class="tech-pill-dot"></div>
    <div>
      <div style="font-size: 0.82rem; font-weight: 700; color: #0f172a;">Unsupervised Isolation Forest</div>
      <div style="font-size: 0.74rem; color: #64748b;">100 trees calibrated with 5.0% statistical contamination threshold.</div>
    </div>
  </div>
</div>
</div>
""",
            unsafe_allow_html=True
        )

    with login_col:
        # Right Panel: Single Cohesive Authentication Card
        with st.form("login_form", clear_on_submit=False):
            st.markdown(
                """
<div style="margin-bottom: 1.25rem;">
  <span style="font-size: 0.74rem; font-weight: 700; color: #059669; text-transform: uppercase; letter-spacing: 0.07em;">Console Access</span>
  <h2 style="font-size: 1.55rem !important; font-weight: 800; color: #0f172a; margin-top: 0.2rem !important; margin-bottom: 0.25rem !important;">
    Operator Sign In
  </h2>
  <p style="font-size: 0.86rem; color: #64748b; margin-bottom: 0;">
    Enter your assigned credentials to access telemetry analysis and anomaly detection.
  </p>
</div>
""",
                unsafe_allow_html=True
            )

            username_input = st.text_input(
                "Username or Operator ID",
                placeholder="Enter operator username",
                help="Enter your assigned operator username."
            )

            show_pwd = st.checkbox("Show password", value=False)
            password_input = st.text_input(
                "Password",
                type="default" if show_pwd else "password",
                placeholder="Enter password",
                help="Database-authenticated operator password."
            )

            st.markdown("<div style='height: 8px;'></div>", unsafe_allow_html=True)
            submitted = st.form_submit_button("Sign In to Console →", width="stretch")

            if submitted:
                cleaned_user = username_input.strip()
                raw_pass = password_input

                if not cleaned_user or not raw_pass:
                    st.error("Please provide both username and password.")
                else:
                    # Database-backed secure authentication (PBKDF2-HMAC-SHA256)
                    user_record = db.verify_user(cleaned_user, raw_pass)

                    if user_record:
                        st.session_state.authenticated = True
                        st.session_state.username = user_record["username"]
                        st.session_state.user_role = user_record.get("role", "Energy Analyst")
                        st.session_state.user_id = user_record.get("id")
                        st.session_state.login_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                        st.session_state.nav_selection = "Overview"
                        st.session_state.sidebar_nav_radio = "Overview"
                        st.rerun()
                    else:
                        st.error("Invalid credentials. Please verify your operator ID and password.")

            # Cohesive security badge directly inside authentication card
            st.markdown(
                """
<div style="background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; padding: 0.65rem 0.85rem; margin-top: 1.15rem;">
  <div style="font-size: 0.74rem; font-weight: 700; color: #0f172a; margin-bottom: 0.15rem;">
    🔒 Encrypted Authentication
  </div>
  <div style="font-size: 0.72rem; color: #64748b; line-height: 1.4;">
    Session authenticated via PBKDF2-HMAC-SHA256 password hashing and role-based access control.
  </div>
</div>
""",
                unsafe_allow_html=True
            )


# ------------------------------------------------------------------------------
# 5. View Component: Navigation Sidebar (SaaS Styled)
# ------------------------------------------------------------------------------

def render_sidebar():
    """Renders the refined SaaS sidebar with operator identity and active page indicators."""
    with st.sidebar:
        # Brand identity
        st.markdown(
            """
<div style="padding: 0.2rem 0 0.85rem 0; border-bottom: 1px solid #e2e8f0; margin-bottom: 0.95rem;">
  <div style="display: flex; align-items: center; gap: 10px;">
    <div style="background: linear-gradient(135deg, #059669, #0d9488); width: 34px; height: 34px; border-radius: 8px; display: flex; align-items: center; justify-content: center; color: white; font-weight: 800; font-size: 1.15rem; box-shadow: 0 2px 6px rgba(5, 150, 105, 0.25);">⚡</div>
    <div>
      <div style="font-weight: 800; font-size: 1.12rem; color: #0f172a; letter-spacing: -0.025em; line-height: 1.1;">SmartEnergy</div>
      <div style="font-size: 0.68rem; color: #059669; font-weight: 700; text-transform: uppercase; letter-spacing: 0.07em;">Anomaly Detection</div>
    </div>
  </div>
</div>
""",
            unsafe_allow_html=True
        )

        # Logged-in Operator Micro-Card
        curr_user = st.session_state.get("username", "Operator")
        first_letter = html.escape(curr_user[0].upper()) if curr_user else "O"
        curr_role = st.session_state.get("user_role", "Energy Analyst")
        safe_user = html.escape(str(curr_user))
        safe_role = html.escape(str(curr_role))

        st.markdown(
            f"""
<div style="background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 10px; padding: 0.65rem 0.8rem; margin-bottom: 1.15rem;">
  <div style="display: flex; align-items: center; gap: 9px;">
    <div style="width: 30px; height: 30px; border-radius: 50%; background: #ecfdf5; color: #059669; display: flex; align-items: center; justify-content: center; font-weight: 800; font-size: 0.82rem; border: 1px solid #a7f3d0;">
      {first_letter}
    </div>
    <div style="overflow: hidden; flex-grow: 1;">
      <div style="font-size: 0.84rem; font-weight: 700; color: #0f172a; white-space: nowrap; text-overflow: ellipsis; overflow: hidden;">{safe_user}</div>
      <div style="font-size: 0.68rem; color: #059669; font-weight: 600; display: flex; align-items: center; gap: 4px;">
        <span style="display: inline-block; width: 6px; height: 6px; border-radius: 50%; background: #10b981;"></span>
        {safe_role}
      </div>
    </div>
  </div>
</div>
""",
            unsafe_allow_html=True
        )

        # Main Navigation Menu
        st.markdown("<div style='font-size: 0.68rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.08em; color: #94a3b8; margin-bottom: 0.4rem;'>Console Navigation</div>", unsafe_allow_html=True)

        nav_options = [
            "Overview",
            "Check Consumption",
            "Analytics",
            "Anomaly Monitoring",
            "ML Model",
            "Profile"
        ]

        if "nav_selection" not in st.session_state or not st.session_state.nav_selection:
            st.session_state.nav_selection = nav_options[0]

        # Match canonical option
        canonical = None
        for opt in nav_options:
            if st.session_state.nav_selection == opt or opt in st.session_state.nav_selection or st.session_state.nav_selection in opt:
                canonical = opt
                break
        if not canonical:
            canonical = nav_options[0]
        st.session_state.nav_selection = canonical

        if st.session_state.get("sidebar_nav_radio") != st.session_state.nav_selection:
            st.session_state.sidebar_nav_radio = st.session_state.nav_selection

        def _on_nav_change():
            st.session_state.nav_selection = st.session_state.sidebar_nav_radio

        current_idx = nav_options.index(st.session_state.nav_selection)

        selected_page = st.radio(
            "Navigation Menu",
            options=nav_options,
            index=current_idx,
            key="sidebar_nav_radio",
            on_change=_on_nav_change,
            label_visibility="collapsed"
        )

        if selected_page and selected_page != st.session_state.nav_selection:
            st.session_state.nav_selection = selected_page
            st.rerun()

        st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)

        # Logout Action Button (Sidebar Logout)
        if st.button("🚪 Sign Out", width="stretch", key="sidebar_sign_out_btn", help="End active operator session and return to sign in"):
            db.log_activity("LOGOUT", username=st.session_state.get("username"), user_id=st.session_state.get("user_id"), details="Operator signed out via sidebar")
            st.session_state.authenticated = False
            st.session_state.username = ""
            st.session_state.user_role = "Energy Analyst"
            st.session_state.user_id = None
            st.session_state.login_time = None
            st.session_state.nav_selection = "Overview"
            if "sidebar_nav_radio" in st.session_state:
                del st.session_state["sidebar_nav_radio"]
            if "admin_history_view_scope" in st.session_state:
                del st.session_state["admin_history_view_scope"]
            st.rerun()

        # Engine Telemetry Strip
        st.markdown(
            """
<div style="margin-top: 1.5rem; padding: 0.75rem 0.85rem; background: #f0fdf4; border-radius: 10px; font-size: 0.73rem; color: #475569; border: 1px solid #d1fae5;">
  <div style="font-weight: 700; color: #065f46; margin-bottom: 0.3rem; display: flex; justify-content: space-between;">
    <span>ML ENGINE</span>
    <span style="color: #059669; font-weight: 700;">● Active</span>
  </div>
  <div>• Model: <strong>Isolation Forest</strong></div>
  <div>• Estimators: <strong>100 Trees</strong></div>
  <div>• Contamination: <strong>5.0%</strong></div>
  <div>• Features: <strong>6 Engineered</strong></div>
</div>
""",
            unsafe_allow_html=True
        )


# ------------------------------------------------------------------------------
# 6. Page View: Dashboard (Asymmetric Command Center)
# ------------------------------------------------------------------------------

def render_dashboard(data, model):
    """
    Renders an asymmetric command center overview with dynamic telemetry summary band,
    68/32 split main stage (time-series trend on left, intelligence feed on right),
    and 3-column diagnostic panels below.
    """
    st.markdown(
        """
<div class="page-header">
  <div class="page-header-content">
    <div class="brand-badge">⚡ Operational Telemetry</div>
    <h1 class="page-header-title">SmartEnergy Overview Dashboard</h1>
    <p class="page-header-subtitle">
      Historical electricity consumption telemetry, unsupervised machine learning anomaly detection, and data-driven load diagnostics.
    </p>
  </div>
  <div class="header-status-pill">
    <span class="status-dot-active"></span>
    Telemetry Loaded • ML Active
  </div>
</div>
""",
        unsafe_allow_html=True
    )

    if data is None:
        st.error("Historical dataset could not be loaded. Please ensure `data/household_power_consumption.txt` exists.")
        return

    # Cached KPI and Chart Aggregations (strictly computed from real dataset)
    agg = get_overview_aggregates()
    total_readings = agg["total_readings"]
    average_power = agg["average_power"]
    maximum_power = agg["maximum_power"]
    potential_anomalies = agg["potential_anomalies"]
    anomaly_percentage = agg["anomaly_percentage"]
    std_power = agg["std_power"]
    median_power = agg["median_power"]
    hourly_df = agg["hourly_df"]
    top_anomalies = agg["top_anomalies"]
    hourly_avg = agg["hourly_avg"]
    hourly_anom = agg["hourly_anom"]
    status_df = agg["status_df"]
    weekday_mean = agg["weekday_mean"]
    weekend_mean = agg["weekend_mean"]

    # Unified Executive Telemetry Summary Band
    st.markdown(
        f"""
<div class="summary-band">
  <div class="summary-item">
    <div class="summary-label">Total Observations</div>
    <div class="summary-value">{total_readings:,}</div>
    <div class="summary-caption">Historical smart meter readings</div>
  </div>
  <div class="summary-item">
    <div class="summary-label">Average Active Load</div>
    <div class="summary-value">{average_power:.2f} <span class="summary-unit">kW</span></div>
    <div class="summary-caption">Mean baseline power demand</div>
  </div>
  <div class="summary-item">
    <div class="summary-label">Peak Recorded Surge</div>
    <div class="summary-value">{maximum_power:.2f} <span class="summary-unit">kW</span></div>
    <div class="summary-caption">Maximum historical load spike</div>
  </div>
  <div class="summary-item">
    <div class="summary-label">Identified Anomalies</div>
    <div class="summary-value" style="color: #dc2626;">{potential_anomalies:,}</div>
    <div class="summary-caption">{anomaly_percentage:.1f}% calibrated outlier rate</div>
  </div>
</div>
""",
        unsafe_allow_html=True
    )

    # Main Stage Asymmetric Command Center Layout (68% Main Trend / 32% Intelligence Rail)
    main_col, rail_col = st.columns([2.1, 1], gap="medium")

    with main_col:
        with st.container(border=True):
            st.markdown("### 📈 Historical Consumption Profile & Anomaly Flags")

            trend_base = alt.Chart(hourly_df).encode(
                x=alt.X(
                    "DateTime:T",
                    title="Observation Timestamp",
                    axis=alt.Axis(
                        format="%b %d, %H:%M",
                        labelColor="#64748b",
                        titleColor="#334155",
                        gridColor="#f1f5f9"
                    )
                )
            )

            # Emerald/Teal gradient load curve
            trend_area = trend_base.mark_area(
                color=alt.Gradient(
                    gradient="linear",
                    stops=[
                        alt.GradientStop(color="rgba(13, 148, 136, 0.24)", offset=0),
                        alt.GradientStop(color="rgba(13, 148, 136, 0.02)", offset=1)
                    ],
                    x1=1, x2=1, y1=1, y2=0
                )
            ).encode(
                y=alt.Y("Active_Power:Q", title="Active Power (kW)")
            )

            trend_line = trend_base.mark_line(color="#0d9488", strokeWidth=1.8).encode(
                y=alt.Y(
                    "Active_Power:Q",
                    title="Active Power (kW)",
                    axis=alt.Axis(labelColor="#64748b", titleColor="#334155", gridColor="#e2e8f0")
                )
            )

            # Red markers for detected anomaly windows
            anomaly_points_df = hourly_df[hourly_df["Anomaly_Count"] > 0]
            anom_points = alt.Chart(anomaly_points_df).mark_circle(
                size=40,
                color="#ef4444",
                stroke="#b91c1c",
                strokeWidth=1.2,
                opacity=0.9
            ).encode(
                x="DateTime:T",
                y="Active_Power:Q",
                tooltip=[
                    alt.Tooltip("DateTime:T", title="Timestamp", format="%Y-%m-%d %H:%M"),
                    alt.Tooltip("Active_Power:Q", title="Mean Power (kW)", format=".2f"),
                    alt.Tooltip("Status:N", title="Classification"),
                    alt.Tooltip("Anomaly_Count:Q", title="Anomalies Flagged", format=","),
                    alt.Tooltip("Min_Score:Q", title="Lowest Decision Score", format=".4f")
                ]
            )

            # Tooltip guide
            normal_hover = trend_base.mark_line(opacity=0).encode(
                y="Active_Power:Q",
                tooltip=[
                    alt.Tooltip("DateTime:T", title="Timestamp", format="%Y-%m-%d %H:%M"),
                    alt.Tooltip("Active_Power:Q", title="Active Power (kW)", format=".2f"),
                    alt.Tooltip("Status:N", title="Classification"),
                    alt.Tooltip("Min_Score:Q", title="Decision Score", format=".4f")
                ]
            )

            composite_trend = (trend_area + trend_line + normal_hover + anom_points).properties(height=310).interactive()
            st.altair_chart(configure_animated_chart(composite_trend), width="stretch")
            st.caption("🔴 Red markers represent hourly intervals containing detected statistical anomalies. Hover to inspect values.")

    with rail_col:
        with st.container(border=True):
            st.markdown("### 🚨 Top Outlier Events")

            # Top 5 most unusual observations (precomputed via nsmallest)
            for _, row in top_anomalies.iterrows():
                date_str = str(row["Date"])
                time_str = str(row["Time"])
                power_val = float(row["Global_active_power"])
                score_val = float(row["Anomaly_Score"])
                st.markdown(
                    f"""
<div class="highlight-row">
  <div>
    <div class="highlight-time">{date_str} {time_str}</div>
    <div style="font-size: 0.7rem; color: #64748b;">Hour {int(row['Hour']):02d}:00</div>
  </div>
  <div style="text-align: right;">
    <div class="highlight-power">{power_val:.2f} kW</div>
    <div class="highlight-score">{score_val:.4f}</div>
  </div>
</div>
""",
                    unsafe_allow_html=True
                )

            # Baseline Stability Metrics
            st.markdown(
                f"""
<div style="margin-top: 0.85rem; padding-top: 0.75rem; border-top: 1px solid #f1f5f9;">
  <div style="font-size: 0.72rem; font-weight: 700; color: #64748b; text-transform: uppercase; margin-bottom: 0.35rem;">Load Stability Index</div>
  <div style="display: flex; justify-content: space-between; font-size: 0.82rem; margin-bottom: 0.2rem;">
    <span style="color: #64748b;">Standard Deviation:</span>
    <span style="font-weight: 700; color: #0f172a;">{std_power:.2f} kW</span>
  </div>
  <div style="display: flex; justify-content: space-between; font-size: 0.82rem;">
    <span style="color: #64748b;">Median Active Load:</span>
    <span style="font-weight: 700; color: #0f172a;">{median_power:.2f} kW</span>
  </div>
</div>
""",
                unsafe_allow_html=True
            )

    st.markdown("<div style='height: 4px;'></div>", unsafe_allow_html=True)

    # Bottom Diagnostic Section (3 Columns)
    diag1, diag2, diag3 = st.columns(3)

    with diag1:
        with st.container(border=True):
            st.markdown("### 🕐 Diurnal Hourly Profile")

            avg_chart = alt.Chart(hourly_avg).mark_bar(
                cornerRadiusTopLeft=4,
                cornerRadiusTopRight=4,
                color="#0d9488"
            ).encode(
                x=alt.X("Hour:O", title="Hour of Day", axis=alt.Axis(labelAngle=0, labelColor="#64748b", titleColor="#334155")),
                y=alt.Y("Average_Power:Q", title="Mean Active Power (kW)", axis=alt.Axis(labelColor="#64748b", titleColor="#334155", gridColor="#e2e8f0")),
                tooltip=[
                    alt.Tooltip("Hour:O", title="Hour of Day"),
                    alt.Tooltip("Average_Power:Q", title="Mean Power (kW)", format=".3f")
                ]
            ).properties(height=230)

            st.altair_chart(configure_animated_chart(avg_chart), width="stretch")

    with diag2:
        with st.container(border=True):
            st.markdown("### ⚠️ Anomalies by Hour")

            anom_chart = alt.Chart(hourly_anom).mark_bar(
                cornerRadiusTopLeft=4,
                cornerRadiusTopRight=4
            ).encode(
                x=alt.X("Hour:O", title="Hour of Day", axis=alt.Axis(labelAngle=0, labelColor="#64748b", titleColor="#334155")),
                y=alt.Y("Count:Q", title="Flagged Anomalies", axis=alt.Axis(labelColor="#64748b", titleColor="#334155", gridColor="#e2e8f0")),
                color=alt.Color(
                    "Count:Q",
                    scale=alt.Scale(range=["#f59e0b", "#dc2626"]),
                    legend=None
                ),
                tooltip=[
                    alt.Tooltip("Hour:O", title="Hour of Day"),
                    alt.Tooltip("Count:Q", title="Anomalies Flagged", format=",")
                ]
            ).properties(height=230)

            st.altair_chart(configure_animated_chart(anom_chart), width="stretch")

    with diag3:
        with st.container(border=True):
            st.markdown("### 📊 Baseline vs Outlier Ratio")

            dist_chart = alt.Chart(status_df).mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5).encode(
                x=alt.X("Status:N", title="Classification", axis=alt.Axis(labelAngle=0, labelColor="#64748b", titleColor="#334155")),
                y=alt.Y("Count:Q", title="Readings", axis=alt.Axis(labelColor="#64748b", titleColor="#334155", gridColor="#e2e8f0")),
                color=alt.Color(
                    "Status:N",
                    scale=alt.Scale(
                        domain=["Normal", "Potential Anomaly"],
                        range=["#10b981", "#ef4444"]
                    ),
                    legend=None
                ),
                tooltip=[
                    alt.Tooltip("Status:N", title="Classification"),
                    alt.Tooltip("Count:Q", title="Readings", format=","),
                    alt.Tooltip("Percentage:Q", title="Proportion (%)", format=".2f")
                ]
            ).properties(height=230)

            st.altair_chart(configure_animated_chart(dist_chart), width="stretch")

    # Data-Driven Insights (derived from cached hourly_avg)
    peak_row = hourly_avg.loc[hourly_avg["Average_Power"].idxmax()]
    trough_row = hourly_avg.loc[hourly_avg["Average_Power"].idxmin()]
    peak_hour = int(peak_row["Hour"])
    peak_hour_power = float(peak_row["Average_Power"])
    trough_hour = int(trough_row["Hour"])
    trough_hour_power = float(trough_row["Average_Power"])

    with st.container(border=True):
        st.markdown("### 💡 Automated Data-Driven Operational Insights")
        st.markdown(
            f"""
<div style="display: grid; grid-template-columns: repeat(3, 1fr); gap: 1.25rem; font-size: 0.84rem; color: #334155; margin-bottom: 0.5rem;">
  <div>
    <strong>Diurnal Peak Window:</strong> Highest average power occurs at <strong>{peak_hour:02d}:00</strong> ({peak_hour_power:.2f} kW), which is {(peak_hour_power / average_power):.1f}x the baseline mean.
  </div>
  <div>
    <strong>Diurnal Off-Peak Window:</strong> Lowest demand is observed at <strong>{trough_hour:02d}:00</strong> ({trough_hour_power:.2f} kW) during overnight hours.
  </div>
  <div>
    <strong>Day Variance:</strong> Weekend mean load ({weekend_mean:.2f} kW) deviates by {abs(weekend_mean - weekday_mean):.2f} kW relative to weekday baseline ({weekday_mean:.2f} kW).
  </div>
</div>
<div class="notice-box">
  <strong>Domain Notice:</strong> Detected anomalies represent statistical deviations relative to learned baseline electrical profiles. An anomaly flag is an analytical indicator and does not by itself prove equipment failure or energy theft.
</div>
""",
            unsafe_allow_html=True
        )


# ------------------------------------------------------------------------------
# 7. View Component: Check Consumption (Inference Studio)
# ------------------------------------------------------------------------------

def render_check_consumption(model):
    """
    Renders an interactive Inference Studio with quick scenario presets,
    grouped input parameters, real-time prediction verdicts, decision score gauges,
    and persistent SQLite check history with role-based restrictions.
    """
    st.markdown(
        """
<div class="page-header">
  <div class="page-header-content">
    <div class="brand-badge">🔍 Model Inference Studio</div>
    <h1 class="page-header-title">Check Electricity Consumption</h1>
    <p class="page-header-subtitle">
      Evaluate historical consumption profiles or simulated load vectors against the trained Isolation Forest model to verify classification and decision path length.
    </p>
  </div>
  <div class="header-status-pill">
    <span class="status-dot-active"></span>
    Inference Engine Ready • 6 Features
  </div>
</div>
""",
        unsafe_allow_html=True
    )

    if model is None:
        st.error("Isolation Forest model is not available. Please ensure `model/isolation_forest_model.pkl` exists.")
        return

    # Two-Column Studio Workspace: Left (Inputs & Presets) / Right (Verdict & Analysis)
    input_col, result_col = st.columns([1.1, 1], gap="large")

    with input_col:
        with st.container(border=True):
            st.markdown("### ⚡ Quick Scenario Presets")

            p_col1, p_col2, p_col3 = st.columns(3)
            with p_col1:
                if st.button("📋 Standard Daytime", width="stretch", help="Load standard daytime reading (1.6 kW, 2 PM, weekday)"):
                    st.session_state.sample_power = 1.6
                    st.session_state.sample_hour = 14
                    st.session_state.sample_day = 15
                    st.session_state.sample_month = 6
                    st.session_state.sample_day_of_week = 2
                    st.session_state.sample_weekend = 0
                    st.session_state.last_preset_used = "Standard Daytime"
                    st.rerun()

            with p_col2:
                if st.button("📋 Typical Evening", width="stretch", help="Load typical evening peak reading (3.6 kW, 5 PM, weekend)"):
                    st.session_state.sample_power = 3.6
                    st.session_state.sample_hour = 17
                    st.session_state.sample_day = 16
                    st.session_state.sample_month = 12
                    st.session_state.sample_day_of_week = 5
                    st.session_state.sample_weekend = 1
                    st.session_state.last_preset_used = "Typical Evening Peak"
                    st.rerun()

            with p_col3:
                if st.button("📋 Nocturnal Spike", width="stretch", help="Load extreme midnight surge (8.5 kW, 3 AM, weekday)"):
                    st.session_state.sample_power = 8.5
                    st.session_state.sample_hour = 3
                    st.session_state.sample_day = 23
                    st.session_state.sample_month = 12
                    st.session_state.sample_day_of_week = 1
                    st.session_state.sample_weekend = 0
                    st.session_state.last_preset_used = "Extreme Nocturnal Spike"
                    st.rerun()

            st.markdown("<div style='height: 8px;'></div>", unsafe_allow_html=True)
            st.markdown("### 🎛️ Input Feature Parameters")

            # Six exact features in structured pairs
            inp1, inp2 = st.columns(2)
            with inp1:
                power = st.number_input(
                    "Global Active Power (kW)",
                    min_value=0.0,
                    max_value=25.0,
                    value=float(st.session_state.sample_power),
                    step=0.1,
                    help="Active household power consumption in kilowatts."
                )
                hour = st.number_input(
                    "Hour of Day (0–23)",
                    min_value=0,
                    max_value=23,
                    value=int(st.session_state.sample_hour),
                    step=1,
                    help="Hour in 24-hour format."
                )
                day = st.number_input(
                    "Day of Month (1–31)",
                    min_value=1,
                    max_value=31,
                    value=int(st.session_state.sample_day),
                    step=1,
                    help="Calendar day of the month."
                )

            with inp2:
                month = st.number_input(
                    "Month (1–12)",
                    min_value=1,
                    max_value=12,
                    value=int(st.session_state.sample_month),
                    step=1,
                    help="Calendar month (1: Jan to 12: Dec)."
                )
                day_of_week = st.number_input(
                    "Day of Week (0=Mon, 6=Sun)",
                    min_value=0,
                    max_value=6,
                    value=int(st.session_state.sample_day_of_week),
                    step=1,
                    help="0: Monday through 6: Sunday."
                )
                weekend = st.selectbox(
                    "Weekend Indicator",
                    options=[0, 1],
                    index=int(st.session_state.sample_weekend),
                    format_func=lambda x: "Yes - Weekend (1)" if x == 1 else "No - Weekday (0)",
                    help="Indicator for weekend (Saturday/Sunday)."
                )

            st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)
            analyze_btn = st.button("🔎 Check Consumption Profile", type="primary", width="stretch")

    with result_col:
        with st.container(border=True):
            st.markdown("### 📊 Model Prediction & Verdict")

            try:
                infer_res = pred_engine.predict_single_v1(
                    model=model,
                    global_active_power=power,
                    hour=hour,
                    day=day,
                    month=month,
                    day_of_week=day_of_week,
                    weekend=weekend,
                    hourly_baseline=None,
                )
            except ValueError as val_err:
                st.error(f"Invalid input parameters: {val_err}")
                return

            input_data = infer_res["input_df"]
            pred = infer_res["prediction"]
            score = infer_res["decision_score"]
            status_label = infer_res["status"]
            safe_explanation = html.escape(infer_res["explanation"])

            # Save check strictly upon manual button click
            if analyze_btn:
                preset_name = st.session_state.get("last_preset_used")
                curr_username = st.session_state.get("username", "Operator")
                curr_user_id = st.session_state.get("user_id")

                if curr_user_id is None and curr_username:
                    user_info = db.get_user_by_username(curr_username)
                    if user_info:
                        curr_user_id = user_info["id"]
                        st.session_state.user_id = curr_user_id

                db.save_consumption_check(
                    username=curr_username,
                    user_id=curr_user_id,
                    global_active_power=float(power),
                    hour=int(hour),
                    day=int(day),
                    month=int(month),
                    day_of_week=int(day_of_week),
                    weekend=int(weekend),
                    prediction=int(pred),
                    anomaly_score=float(score),
                    status=status_label,
                    preset_name=preset_name
                )
                st.session_state.last_preset_used = None
                st.session_state.has_run_inference = True

            if analyze_btn or "has_run_inference" in st.session_state:
                if pred == -1:
                    st.markdown(
                        f"""
<div class="result-card-anomaly">
  <span class="status-badge-anomaly">⚠️ POTENTIAL ANOMALY DETECTED</span>
  <div style="font-size: 1.15rem; font-weight: 800; color: #dc2626; margin-bottom: 0.35rem;">
    Unusual Consumption Pattern
  </div>
  <p style="margin: 0; color: #475569; font-size: 0.86rem; line-height: 1.5;">
    {safe_explanation}
  </p>
  <div style="background: #ffffff; border: 1px solid #fecaca; border-radius: 8px; padding: 0.75rem 0.95rem; margin-top: 0.85rem; display: flex; justify-content: space-between; align-items: center;">
    <div>
      <div style="font-size: 0.7rem; font-weight: 700; color: #991b1b; text-transform: uppercase;">Anomaly Decision Score</div>
      <div style="font-size: 1.35rem; font-weight: 800; color: #dc2626; font-family: 'JetBrains Mono', monospace;">{score:.6f}</div>
    </div>
    <div style="text-align: right; font-size: 0.72rem; color: #dc2626; font-weight: 600;">
      Negative Score (&lt; 0)<br>Short Average Path Length
    </div>
  </div>
</div>
""",
                        unsafe_allow_html=True
                    )
                else:
                    st.markdown(
                        f"""
<div class="result-card-normal">
  <span class="status-badge-normal">✅ NORMAL CONSUMPTION</span>
  <div style="font-size: 1.15rem; font-weight: 800; color: #16a34a; margin-bottom: 0.35rem;">
    Expected Consumption Profile
  </div>
  <p style="margin: 0; color: #475569; font-size: 0.86rem; line-height: 1.5;">
    {safe_explanation}
  </p>
  <div style="background: #ffffff; border: 1px solid #bbf7d0; border-radius: 8px; padding: 0.75rem 0.95rem; margin-top: 0.85rem; display: flex; justify-content: space-between; align-items: center;">
    <div>
      <div style="font-size: 0.7rem; font-weight: 700; color: #166534; text-transform: uppercase;">Anomaly Decision Score</div>
      <div style="font-size: 1.35rem; font-weight: 800; color: #16a34a; font-family: 'JetBrains Mono', monospace;">{score:.6f}</div>
    </div>
    <div style="text-align: right; font-size: 0.72rem; color: #16a34a; font-weight: 600;">
      Positive Score (&ge; 0)<br>Long Average Path Length
    </div>
  </div>
</div>
""",
                        unsafe_allow_html=True
                    )
            else:
                st.markdown(
                    """
<div style="text-align: center; padding: 2.2rem 1rem; color: #64748b;">
  <div style="font-size: 2rem; margin-bottom: 0.4rem;">⚡</div>
  <div style="font-weight: 700; font-size: 0.95rem; color: #0f172a; margin-bottom: 0.2rem;">Ready for Inference Evaluation</div>
  <p style="font-size: 0.82rem; color: #64748b; max-width: 300px; margin: 0 auto;">
    Click <strong>"Check Consumption Profile"</strong> or select a quick preset on the left to evaluate model prediction.
  </p>
</div>
""",
                    unsafe_allow_html=True
                )

            st.caption("Submitted 6-Parameter Model Vector:")
            st.dataframe(input_data, width="stretch", hide_index=True)

    # Persistent SQLite History Log for Manual Inferences
    with st.container(border=True):
        st.markdown("### 🕒 Persistent Consumption Check History")

        curr_username = st.session_state.get("username", "")
        curr_user_id = st.session_state.get("user_id")
        is_admin = db.is_admin_user(curr_username) if curr_username else False

        if is_admin:
            admin_scope = st.radio(
                "History Scope (Administrator Access):",
                options=["My Checks Only", "All Operators (System-Wide)"],
                index=0,
                horizontal=True,
                key="admin_history_view_scope",
                help="Administrators can view personal checks or audit all operators."
            )
            if admin_scope == "All Operators (System-Wide)":
                history_df = db.get_consumption_history(limit=25)
                scope_desc = "Viewing system-wide checks across all operators (Audit Mode)."
            else:
                history_df = db.get_consumption_history(limit=25, username=curr_username, user_id=curr_user_id)
                scope_desc = f"Viewing personal checks for administrator: <b>{html.escape(str(curr_username))}</b>."
        else:
            history_df = db.get_consumption_history(limit=25, username=curr_username, user_id=curr_user_id)
            scope_desc = f"Viewing personal checks for operator: <b>{html.escape(str(curr_username))}</b>."

        st.markdown(f"<div style='font-size: 0.78rem; color: #64748b; margin-bottom: 0.5rem;'>{scope_desc}</div>", unsafe_allow_html=True)

        if not history_df.empty:
            st.dataframe(history_df, width="stretch", hide_index=True)
            hist_csv_bytes = prepare_history_csv_export(history_df)
            st.download_button(
                label="📥 Export Check History to CSV",
                data=hist_csv_bytes,
                file_name=f"smartenergy_check_history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv",
                key="export_history_csv_btn",
                help="Download visible consumption check history as CSV.",
            )
            st.caption("Persistent records stored in SQLite (`smartenergy.db`). Preserved across application restarts.")
        else:
            st.info("No consumption checks recorded yet for this view. Click 'Check Consumption Profile' above to run and save an inference.")


# ------------------------------------------------------------------------------
# 8. View Component: Analytics (Historical Intelligence Workspace)
# ------------------------------------------------------------------------------

def render_analytics(data):
    """
    Renders historical electricity consumption analytics with interactive
    filter controls, dynamic resampled time-series charts, and diurnal comparisons.
    """
    st.markdown(
        """
<div class="page-header">
  <div class="page-header-content">
    <div class="brand-badge">📈 Historical Intelligence</div>
    <h1 class="page-header-title">Electricity Consumption Analytics</h1>
    <p class="page-header-subtitle">
      Exploratory data analysis across historical household electricity observations, diurnal profiles, and statistical distributions.
    </p>
  </div>
  <div class="header-status-pill">
    <span class="status-dot-active"></span>
    100,000 Observations Analyzed
  </div>
</div>
""",
        unsafe_allow_html=True
    )

    if data is None:
        st.error("Historical dataset is currently unavailable.")
        return

    # Section 1: Interactive Exploration Controls
    with st.container(border=True):
        st.markdown("### 🎛️ Historical Telemetry Filter Controls")

        ctrl1, ctrl2, ctrl3 = st.columns(3)
        with ctrl1:
            time_range = st.selectbox(
                "Time Range Filter",
                options=["All Observations (100k)", "First 30 Days", "First 7 Days", "First 24 Hours"],
                index=0
            )
        with ctrl2:
            metric_choice = st.selectbox(
                "Telemetry Metric",
                options=["Global Active Power (kW)", "Anomaly Decision Score"],
                index=0
            )
        with ctrl3:
            view_agg = st.selectbox(
                "Aggregation View",
                options=["Hourly Average (Resampled)", "30-Minute Sampling"],
                index=0
            )

        # Apply filtering
        min_date = data["DateTime"].min()
        if time_range == "First 24 Hours":
            filtered_data = data[data["DateTime"] <= min_date + pd.Timedelta(days=1)]
        elif time_range == "First 7 Days":
            filtered_data = data[data["DateTime"] <= min_date + pd.Timedelta(days=7)]
        elif time_range == "First 30 Days":
            filtered_data = data[data["DateTime"] <= min_date + pd.Timedelta(days=30)]
        else:
            filtered_data = data

        freq_str = "1h" if "Hourly" in view_agg else "30min"
        target_metric_col = "Global_active_power" if metric_choice == "Global Active Power (kW)" else "Anomaly_Score"

        resampled_ts = (
            filtered_data.set_index("DateTime")[target_metric_col]
            .resample(freq_str)
            .mean()
            .dropna()
            .reset_index()
        )
        resampled_ts.columns = ["DateTime", "Value"]

        trend_color = "#0d9488" if target_metric_col == "Global_active_power" else "#059669"
        trend_title = "Active Power (kW)" if target_metric_col == "Global_active_power" else "Decision Score"

        an_base = alt.Chart(resampled_ts).encode(
            x=alt.X(
                "DateTime:T",
                title="Timestamp",
                axis=alt.Axis(format="%b %d, %H:%M", labelColor="#64748b", titleColor="#334155", gridColor="#f1f5f9")
            ),
            y=alt.Y(
                "Value:Q",
                title=trend_title,
                axis=alt.Axis(labelColor="#64748b", titleColor="#334155", gridColor="#e2e8f0")
            )
        )

        an_area = an_base.mark_area(
            color=alt.Gradient(
                gradient="linear",
                stops=[
                    alt.GradientStop(color="rgba(13, 148, 136, 0.22)" if target_metric_col == "Global_active_power" else "rgba(5, 150, 105, 0.22)", offset=0),
                    alt.GradientStop(color="rgba(13, 148, 136, 0.01)" if target_metric_col == "Global_active_power" else "rgba(5, 150, 105, 0.01)", offset=1)
                ],
                x1=1, x2=1, y1=1, y2=0
            )
        )
        an_line = an_base.mark_line(color=trend_color, strokeWidth=1.8)

        chart_dyn = (an_area + an_line).encode(
            tooltip=[
                alt.Tooltip("DateTime:T", title="Timestamp", format="%Y-%m-%d %H:%M"),
                alt.Tooltip("Value:Q", title=trend_title, format=".3f")
            ]
        ).properties(height=290).interactive()

        st.altair_chart(configure_animated_chart(chart_dyn), width="stretch")

        # Dynamic metrics summarizing the filtered slice
        dyn_col1, dyn_col2, dyn_col3, dyn_col4 = st.columns(4)
        with dyn_col1:
            st.metric("Filtered Observations", f"{len(filtered_data):,}")
        with dyn_col2:
            st.metric("Slice Mean Value", f"{filtered_data[target_metric_col].mean():.3f}")
        with dyn_col3:
            st.metric("Slice Maximum Value", f"{filtered_data[target_metric_col].max():.3f}")
        with dyn_col4:
            st.metric("Anomalies in Slice", f"{(filtered_data['Prediction'] == -1).sum():,}")

    # Section 2: Diurnal & Weekly Cycle Analysis
    hourly_avg, dow_avg, dow_names = get_analytics_diurnal_stats()
    col1, col2 = st.columns(2)

    with col1:
        with st.container(border=True):
            st.markdown("### 🕐 Diurnal Hourly Profile (0–23h)")

            avg_hour_chart = alt.Chart(hourly_avg).mark_bar(
                cornerRadiusTopLeft=4,
                cornerRadiusTopRight=4,
                color="#0d9488"
            ).encode(
                x=alt.X("Hour:O", title="Hour of Day (0–23)", axis=alt.Axis(labelAngle=0, labelColor="#64748b", titleColor="#334155")),
                y=alt.Y("Average_Power:Q", title="Mean Active Power (kW)", axis=alt.Axis(labelColor="#64748b", titleColor="#334155", gridColor="#e2e8f0")),
                tooltip=[
                    alt.Tooltip("Hour:O", title="Hour of Day"),
                    alt.Tooltip("Average_Power:Q", title="Mean Power (kW)", format=".3f")
                ]
            ).properties(height=250)

            st.altair_chart(configure_animated_chart(avg_hour_chart), width="stretch")

    with col2:
        with st.container(border=True):
            st.markdown("### 📅 Day of Week Load Distribution")

            dow_chart = alt.Chart(dow_avg).mark_bar(
                cornerRadiusTopLeft=4,
                cornerRadiusTopRight=4
            ).encode(
                x=alt.X("Day_Name:N", title="Day of Week", sort=dow_names, axis=alt.Axis(labelAngle=0, labelColor="#64748b", titleColor="#334155")),
                y=alt.Y("Global_active_power:Q", title="Mean Power (kW)", axis=alt.Axis(labelColor="#64748b", titleColor="#334155", gridColor="#e2e8f0")),
                color=alt.Color(
                    "Is_Weekend:N",
                    scale=alt.Scale(domain=["Weekday", "Weekend"], range=["#0d9488", "#10b981"]),
                    legend=alt.Legend(title="Day Type", orient="top-right")
                ),
                tooltip=[
                    alt.Tooltip("Day_Name:N", title="Day"),
                    alt.Tooltip("Global_active_power:Q", title="Mean Power (kW)", format=".3f"),
                    alt.Tooltip("Is_Weekend:N", title="Category")
                ]
            ).properties(height=250)

            st.altair_chart(configure_animated_chart(dow_chart), width="stretch")


# ------------------------------------------------------------------------------
# 9. View Component: Anomaly Monitoring (Surveillance Console)
# ------------------------------------------------------------------------------

def render_anomaly_monitoring(data):
    """
    Renders the dedicated surveillance and inspection interface for detected anomalies.
    Implements mathematically defensible severity categorization based on actual
    decision score distribution quartiles, interactive filters, and CSV export.
    """
    st.markdown(
        """
<div class="page-header">
  <div class="page-header-content">
    <div class="brand-badge">🚨 Operational Surveillance</div>
    <h1 class="page-header-title">Anomaly Surveillance Console</h1>
    <p class="page-header-subtitle">
      Inspect, filter, and audit electricity consumption observations flagged as statistical outliers by the Isolation Forest engine.
    </p>
  </div>
  <div class="header-status-pill" style="background: #fef2f2; border-color: #fecaca; color: #991b1b;">
    <span style="display: inline-block; width: 7px; height: 7px; border-radius: 50%; background: #ef4444;"></span>
    Surveillance Active
  </div>
</div>
""",
        unsafe_allow_html=True
    )

    if data is None:
        st.error("Historical dataset is currently unavailable.")
        return

    v2_model_exists = os.path.exists(MODEL_V2_PATH)
    engine_options = ["Version 1: 6-Feature Isolation Forest (Baseline)"]
    if v2_model_exists:
        engine_options.append("Version 2: 15-Feature Time-Series Isolation Forest (60-Obs Context)")

    selected_engine = st.radio(
        "Historical Monitoring Model:",
        options=engine_options,
        index=0,
        horizontal=True,
        key="monitoring_model_version",
        help="Switch between Version 1 point-in-time anomalies and Version 2 causal time-series anomalies (lazily computed; requires 60 prior observations).",
    )
    use_v2 = selected_engine.startswith("Version 2") and v2_model_exists

    if use_v2:
        with st.spinner("Computing Version 2 causal time-series features and anomaly scores..."):
            v2_data = load_v2_historical_dataset()
        scored_slice = v2_data[v2_data["V2_Available"] == True]
        anomalies_df = scored_slice[scored_slice["V2_Prediction"] == -1].copy()
        anomalies_df["Active_Score"] = anomalies_df["V2_Anomaly_Score"]
        anomalies_df["Active_Status"] = anomalies_df["V2_Status"]
        rate_caption = f"{(len(anomalies_df) / len(scored_slice) * 100):.2f}% V2 flagged ({len(scored_slice):,} post-warmup obs)"
    else:
        anomalies_df = data[data["Prediction"] == -1].copy()
        anomalies_df["Active_Score"] = anomalies_df["Anomaly_Score"]
        anomalies_df["Active_Status"] = anomalies_df["Status"]
        rate_caption = "5.00% statistical contamination"

    total_anomalies = len(anomalies_df)
    min_score = float(anomalies_df["Active_Score"].min()) if total_anomalies else 0.0
    max_anomaly_power = float(anomalies_df["Global_active_power"].max()) if total_anomalies else 0.0
    avg_anomaly_power = float(anomalies_df["Global_active_power"].mean()) if total_anomalies else 0.0

    # Defensible severity categories based on empirical score quartiles
    # Lower score = shorter average path length = higher deviation
    if total_anomalies:
        q25_score = float(anomalies_df["Active_Score"].quantile(0.25))
        q50_score = float(anomalies_df["Active_Score"].quantile(0.50))
        anomalies_df["Severity_Tier"] = np.select(
            [anomalies_df["Active_Score"] <= q25_score, anomalies_df["Active_Score"] <= q50_score],
            ["High Deviation (Tier 1)", "Moderate Deviation (Tier 2)"],
            default="Marginal Deviation (Tier 3)",
        )
    else:
        anomalies_df["Severity_Tier"] = pd.Series(dtype=str)

    # Surveillance Summary Band
    st.markdown(
        f"""
<div class="summary-band">
  <div class="summary-item">
    <div class="summary-label">Potential Anomalies</div>
    <div class="summary-value" style="color: #dc2626;">{total_anomalies:,}</div>
    <div class="summary-caption">{html.escape(rate_caption)}</div>
  </div>
  <div class="summary-item">
    <div class="summary-label">Most Unusual Score</div>
    <div class="summary-value" style="font-family: 'JetBrains Mono', monospace;">{min_score:.4f}</div>
    <div class="summary-caption">Shortest average path length</div>
  </div>
  <div class="summary-item">
    <div class="summary-label">Peak Anomaly Load</div>
    <div class="summary-value">{max_anomaly_power:.2f} <span class="summary-unit">kW</span></div>
    <div class="summary-caption">Maximum power in outlier group</div>
  </div>
  <div class="summary-item">
    <div class="summary-label">Avg Anomaly Load</div>
    <div class="summary-value">{avg_anomaly_power:.2f} <span class="summary-unit">kW</span></div>
    <div class="summary-caption">Mean load across flagged records</div>
  </div>
</div>
""",
        unsafe_allow_html=True
    )

    # Filter & Surveillance Controls in clean container
    with st.container(border=True):
        st.markdown("### 🔍 Filter & Surveillance Controls")

        f_col1, f_col2, f_col3, f_col4 = st.columns(4)
        with f_col1:
            hour_range = st.slider("Hour Filter", 0, 23, (0, 23), help="Filter records by hour of occurrence.")
        with f_col2:
            severity_filter = st.selectbox(
                "Severity Tier Filter",
                options=["All Severity Tiers", "High Deviation (Tier 1)", "Moderate Deviation (Tier 2)", "Marginal Deviation (Tier 3)"],
                index=0
            )
        with f_col3:
            sort_choice = st.selectbox(
                "Sort Order",
                options=["Most Unusual First (Lowest Score)", "Highest Power First", "Most Recent First"],
                index=0
            )
        with f_col4:
            display_limit = st.selectbox(
                "Rows to Display",
                options=[25, 50, 100, 250, 500],
                index=1
            )

        # Apply Filters
        filtered_df = anomalies_df[
            (anomalies_df["Hour"] >= hour_range[0]) &
            (anomalies_df["Hour"] <= hour_range[1])
        ]

        if severity_filter != "All Severity Tiers":
            filtered_df = filtered_df[filtered_df["Severity_Tier"] == severity_filter]

        if sort_choice == "Most Unusual First (Lowest Score)":
            filtered_df = filtered_df.sort_values(by="Active_Score", ascending=True)
        elif sort_choice == "Highest Power First":
            filtered_df = filtered_df.sort_values(by="Global_active_power", ascending=False)
        else:
            filtered_df = filtered_df.sort_values(by="DateTime", ascending=False)

        # Scatter plot for filtered anomalies
        if len(filtered_df) > 0:
            sample_scatter = filtered_df.head(500)
            scatter_chart = alt.Chart(sample_scatter).mark_circle(size=35, opacity=0.75).encode(
                x=alt.X("Global_active_power:Q", title="Active Power (kW)", axis=alt.Axis(labelColor="#64748b", titleColor="#334155")),
                y=alt.Y("Active_Score:Q", title="Anomaly Decision Score", axis=alt.Axis(labelColor="#64748b", titleColor="#334155", gridColor="#e2e8f0")),
                color=alt.Color(
                    "Severity_Tier:N",
                    scale=alt.Scale(
                        domain=["High Deviation (Tier 1)", "Moderate Deviation (Tier 2)", "Marginal Deviation (Tier 3)"],
                        range=["#dc2626", "#f59e0b", "#64748b"]
                    ),
                    legend=alt.Legend(title="Severity Tier", orient="top-right")
                ),
                tooltip=[
                    alt.Tooltip("DateTime:T", title="Timestamp", format="%Y-%m-%d %H:%M"),
                    alt.Tooltip("Global_active_power:Q", title="Power (kW)", format=".2f"),
                    alt.Tooltip("Hour:O", title="Hour"),
                    alt.Tooltip("Active_Score:Q", title="Decision Score", format=".5f"),
                    alt.Tooltip("Severity_Tier:N", title="Severity")
                ]
            ).properties(height=240).interactive()
            st.altair_chart(configure_animated_chart(scatter_chart), width="stretch")

        st.markdown(f"**Displaying {min(len(filtered_df), display_limit):,} of {len(filtered_df):,} matching anomaly observations:**")

        display_columns = [
            "Date",
            "Time",
            "Global_active_power",
            "Hour",
            "Day_of_Week",
            "Weekend",
            "Active_Score",
            "Severity_Tier",
            "Active_Status"
        ]

        table_data = filtered_df[display_columns].head(display_limit).copy()
        table_data.rename(columns={
            "Global_active_power": "Active Power (kW)",
            "Active_Score": "Anomaly_Score",
            "Active_Status": "Status",
        }, inplace=True)
        st.dataframe(table_data, width="stretch", hide_index=True)

        # CSV Export Button
        csv_bytes = prepare_anomaly_csv_export(filtered_df)
        st.download_button(
            label="📥 Export Filtered Anomalies to CSV",
            data=csv_bytes,
            file_name=f"smartenergy_anomalies_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv",
            type="primary",
            disabled=filtered_df.empty,
            help="Download filtered records for offline engineering review."
        )

        st.markdown(
            """
<div class="notice-box">
  <strong>Surveillance Notice:</strong> All listed entries reflect statistical outlier observations identified by the unsupervised Isolation Forest model based on decision function values. Severity tiers are empirically derived from anomaly score quartiles (Tier 1: lowest 25% scores, Tier 2: 25%–50%, Tier 3: upper 50%).
</div>
""",
            unsafe_allow_html=True
        )


# ------------------------------------------------------------------------------
# 10. View Component: ML Model Architecture & Pipeline
# ------------------------------------------------------------------------------

def render_ml_model():
    """
    Renders the technical ML model documentation with visual pipelines,
    hyperparameter specifications, and exact feature dictionary.
    """
    st.markdown(
        """
<div class="page-header">
  <div class="page-header-content">
    <div class="brand-badge">🤖 Machine Learning Architecture</div>
    <h1 class="page-header-title">Isolation Forest Anomaly Detection Engine</h1>
    <p class="page-header-subtitle">
      Technical specification, hyperparameter configuration, feature engineering methodology, and theoretical formulation.
    </p>
  </div>
  <div class="header-status-pill">
    <span class="status-dot-active"></span>
    100 Trees • Unsupervised
  </div>
</div>
""",
        unsafe_allow_html=True
    )

    # Specifications Band
    st.markdown(
        """
<div class="summary-band">
  <div class="summary-item">
    <div class="summary-label">Algorithm</div>
    <div class="summary-value" style="font-size: 1.35rem;">Isolation Forest</div>
    <div class="summary-caption">sklearn.ensemble.IsolationForest</div>
  </div>
  <div class="summary-item">
    <div class="summary-label">Learning Paradigm</div>
    <div class="summary-value" style="font-size: 1.35rem;">Unsupervised</div>
    <div class="summary-caption">Zero ground-truth fault labels required</div>
  </div>
  <div class="summary-item">
    <div class="summary-label">Ensemble Estimators</div>
    <div class="summary-value">100 <span class="summary-unit">Trees</span></div>
    <div class="summary-caption">Random recursive space partitioning</div>
  </div>
  <div class="summary-item">
    <div class="summary-label">Calibrated Contamination</div>
    <div class="summary-value">0.05 <span class="summary-unit">(5.0%)</span></div>
    <div class="summary-caption">Target outlier ratio threshold</div>
  </div>
</div>
""",
        unsafe_allow_html=True
    )

    arch_tab, eval_tab = st.tabs(["⚙️ Architecture & Features", "📊 Model Evaluation & Benchmark"])

    with arch_tab:
        # Pipeline Section in clean container
        with st.container(border=True):
            st.markdown("### ⚙️ End-to-End Processing Pipeline")

            w1, w2, w3, w4, w5 = st.columns(5)
            with w1:
                st.markdown(
                    """
<div class="workflow-card">
  <div class="workflow-num">Stage 1</div>
  <div class="workflow-name">Data Ingestion</div>
  <div class="workflow-text">UCI household electricity observations loaded (99,992 valid rows).</div>
</div>
""",
                    unsafe_allow_html=True
                )
            with w2:
                st.markdown(
                    """
<div class="workflow-card">
  <div class="workflow-num">Stage 2</div>
  <div class="workflow-name">Cleaning</div>
  <div class="workflow-text">Imputation of missing markers, numeric parsing, timestamp synthesis.</div>
</div>
""",
                    unsafe_allow_html=True
                )
            with w3:
                st.markdown(
                    """
<div class="workflow-card">
  <div class="workflow-num">Stage 3</div>
  <div class="workflow-name">Feature Extraction</div>
  <div class="workflow-text">V1 (6 point features) &amp; V2 (15 causal lag/rolling features).</div>
</div>
""",
                    unsafe_allow_html=True
                )
            with w4:
                st.markdown(
                    """
<div class="workflow-card">
  <div class="workflow-num">Stage 4</div>
  <div class="workflow-name">Isolation Trees</div>
  <div class="workflow-text">Recursive subspace cuts partitioning normal vs outlier clusters.</div>
</div>
""",
                    unsafe_allow_html=True
                )
            with w5:
                st.markdown(
                    """
<div class="workflow-card">
  <div class="workflow-num">Stage 5</div>
  <div class="workflow-name">Scoring &amp; Decision</div>
  <div class="workflow-text">Path length evaluation; thresholding at zero boundary for anomaly flag.</div>
</div>
""",
                    unsafe_allow_html=True
                )

        # Feature Dictionary in clean container
        with st.container(border=True):
            st.markdown("### 📋 Version 1: 6-Feature Vector Dictionary (Manual Inference)")

            feat_data = [
                {"Feature": "Global_active_power", "Type": "Float (kW)", "Range": "0.0 – 9.41", "Description": "Total active electricity power consumption."},
                {"Feature": "Hour", "Type": "Integer (24h)", "Range": "0 – 23", "Description": "Hour of day; captures diurnal load patterns."},
                {"Feature": "Day", "Type": "Integer", "Range": "1 – 31", "Description": "Calendar day of month; captures monthly billing cycles."},
                {"Feature": "Month", "Type": "Integer", "Range": "1 – 12", "Description": "Calendar month; captures seasonal weather variations."},
                {"Feature": "Day_of_Week", "Type": "Integer", "Range": "0 – 6", "Description": "0=Monday to 6=Sunday; captures weekday vs weekend shift."},
                {"Feature": "Weekend", "Type": "Binary", "Range": "0 or 1", "Description": "Binary indicator for non-working weekend days."}
            ]
            st.dataframe(pd.DataFrame(feat_data), width="stretch", hide_index=True)

            st.markdown("### 🕒 Version 2: 15-Feature Causal Time-Series Schema (Historical Monitoring)")
            v2_feat_rows = [
                {"Feature": col, "Category": "Lag / Rolling / Baseline" if ("Lag" in col or "Rolling" in col or "Diff" in col or "Deviation" in col) else "Temporal / Power"}
                for col in prep.FEATURE_COLUMNS_V2
            ]
            st.dataframe(pd.DataFrame(v2_feat_rows), width="stretch", hide_index=True)

    with eval_tab:
        eval_report = load_evaluation_report()
        if not eval_report:
            st.info("No evaluation report found yet. Run `python train_model.py --train-evaluate` to generate `model/evaluation_report.json`.")
            return

        st.markdown(
            """
<div class="notice-box" style="margin-top: 0; margin-bottom: 1rem; border-left-color: #f59e0b; background: #fffbeb;">
  <strong>Synthetic Benchmark Methodology Disclaimer:</strong> Because the UCI Household Electric Power Consumption dataset does <em>not</em> contain verified real-world fault labels, conventional real-world accuracy cannot be established. Metrics below reflect evaluation on a <strong>separate synthetic anomaly-injection benchmark</strong> over the untouched chronological test slice, where unlabeled baseline outliers can also trigger alerts.
</div>
""",
            unsafe_allow_html=True,
        )

        splits = eval_report.get("chronological_splits", {})
        test_bench = eval_report.get("synthetic_benchmark", {}).get("test_summary", {})
        sel_v2 = eval_report.get("selected_v2_model", {})
        sel_test = sel_v2.get("test_default", {})

        with st.container(border=True):
            st.markdown("### 📐 Chronological Evaluation Dataset & Selected V2 Model")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Train Split (Clean)", f"{splits.get('train_v2_rows', 0):,}")
            m2.metric("Validation Split", f"{splits.get('val_eval_rows', 0):,}")
            m3.metric("Test Split (Untouched)", f"{splits.get('test_eval_rows', 0):,}")
            m4.metric(
                "Injected Test Anomalies",
                f"{test_bench.get('injected_anomalies', 0):,} ({test_bench.get('injected_rate_pct', 0):.2f}%)",
            )
            st.caption(
                f"Selected V2 Model: **{html.escape(str(sel_v2.get('model_name', 'N/A')))}** | "
                f"Config: `{sel_v2.get('config', {})}` | "
                f"Test ROC-AUC (Synthetic): **{sel_test.get('roc_auc', 0):.4f}** | "
                f"Test Recall (Synthetic): **{sel_test.get('recall', 0):.4f}**"
            )

        with st.container(border=True):
            st.markdown("### 🏆 Synthetic Benchmark Model Comparison (Untouched Test Split)")
            threshold_mode = st.radio(
                "Evaluation Threshold View:",
                options=["Default Decision Boundary (0.0)", "Validation-Tuned Threshold"],
                horizontal=True,
                key="eval_threshold_view",
            )
            metric_key = "test_tuned" if "Tuned" in threshold_mode else "test_default"

            comp_rows = []
            for entry in eval_report.get("model_comparison", []):
                tm = entry.get(metric_key, {})
                cm = tm.get("confusion_matrix", {})
                comp_rows.append({
                    "Model": entry["model_name"],
                    "Precision": tm.get("precision"),
                    "Recall": tm.get("recall"),
                    "F1-Score": tm.get("f1_score"),
                    "ROC-AUC": tm.get("roc_auc"),
                    "PR-AUC": tm.get("pr_auc"),
                    "FPR": tm.get("fpr"),
                    "FNR": tm.get("fnr"),
                    "Train (s)": float(entry["train_time_sec"]) if entry.get("train_time_sec") is not None else np.nan,
                    "Infer (s)": tm.get("inference_time_sec"),
                    "TP / FP / FN / TN": f"{cm.get('tp', 0)} / {cm.get('fp', 0)} / {cm.get('fn', 0)} / {cm.get('tn', 0)}",
                })
            comp_df = pd.DataFrame(comp_rows)
            st.dataframe(comp_df, width="stretch", hide_index=True)

            # Bar chart comparing F1-Score and ROC-AUC across models
            chart_long = comp_df.melt(
                id_vars=["Model"],
                value_vars=["Precision", "Recall", "F1-Score", "ROC-AUC"],
                var_name="Metric",
                value_name="Score",
            )
            eval_chart = (
                alt.Chart(chart_long)
                .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
                .encode(
                    x=alt.X("Metric:N", title="Synthetic Benchmark Metric", axis=alt.Axis(labelAngle=0)),
                    y=alt.Y("Score:Q", scale=alt.Scale(domain=[0, 1]), title="Score"),
                    xOffset="Model:N",
                    color=alt.Color("Model:N", legend=alt.Legend(orient="bottom", columns=2)),
                    tooltip=["Model:N", "Metric:N", alt.Tooltip("Score:Q", format=".4f")],
                )
                .properties(height=280)
            )
            st.altair_chart(configure_animated_chart(eval_chart), width="stretch")

        c_left, c_right = st.columns(2)
        with c_left:
            with st.container(border=True):
                st.markdown("### 🎛️ Contamination Sensitivity (V2 Isolation Forest)")
                sweep_df = pd.DataFrame(eval_report.get("contamination_sweep_v2_if", []))
                if not sweep_df.empty:
                    sweep_long = sweep_df.melt(
                        id_vars=["contamination"],
                        value_vars=["test_precision", "test_recall", "test_f1"],
                        var_name="Metric",
                        value_name="Value",
                    )
                    sweep_chart = (
                        alt.Chart(sweep_long)
                        .mark_line(point=True, strokeWidth=2)
                        .encode(
                            x=alt.X("contamination:Q", title="Contamination Rate"),
                            y=alt.Y("Value:Q", scale=alt.Scale(domain=[0, 1]), title="Test Score (Synthetic)"),
                            color=alt.Color("Metric:N", legend=alt.Legend(orient="top")),
                            tooltip=["contamination:Q", "Metric:N", alt.Tooltip("Value:Q", format=".4f")],
                        )
                        .properties(height=240)
                    )
                    st.altair_chart(configure_animated_chart(sweep_chart), width="stretch")

        with c_right:
            with st.container(border=True):
                st.markdown("### 🧩 Selected V2 Confusion Matrix (Test Synthetic)")
                cm_data = sel_v2.get(metric_key, {}).get("confusion_matrix", {})
                cm_df = pd.DataFrame([
                    {"Actual \\ Predicted": "Baseline (0)", "Predicted Normal": cm_data.get("tn", 0), "Predicted Anomaly": cm_data.get("fp", 0)},
                    {"Actual \\ Predicted": "Injected Anomaly (1)", "Predicted Normal": cm_data.get("fn", 0), "Predicted Anomaly": cm_data.get("tp", 0)},
                ])
                st.dataframe(cm_df, width="stretch", hide_index=True)

                st.markdown("**Synthetic Injection Rules & Limitations:**")
                for rule_name, rule_desc in eval_report.get("synthetic_benchmark", {}).get("injection_rules", {}).items():
                    st.caption(f"• **{rule_name}**: {rule_desc}")
                for lim in eval_report.get("limitations", []):
                    st.caption(f"⚠️ {lim}")


# ------------------------------------------------------------------------------
# 11. View Component: Profile (Operator Console & Diagnostics)
# ------------------------------------------------------------------------------

def render_profile(data, model):
    """
    Renders operator identity, database health, machine learning engine parameters,
    and runtime environment specifications. Preserves secondary logout button.
    """
    st.markdown(
        """
<div class="page-header">
  <div class="page-header-content">
    <div class="brand-badge">👤 Session & Telemetry</div>
    <h1 class="page-header-title">Operator Profile & System Information</h1>
    <p class="page-header-subtitle">
      Active operator session metadata, database health, machine learning engine parameters, and runtime environment specifications.
    </p>
  </div>
  <div class="header-status-pill">
    <span class="status-dot-active"></span>
    Session Active • Authenticated
  </div>
</div>
""",
        unsafe_allow_html=True
    )

    curr_user = html.escape(str(st.session_state.get("username", "Operator")))
    user_db_info = db.get_user_by_username(st.session_state.get("username", "Operator"))
    assigned_role = html.escape(str(user_db_info["role"] if user_db_info else st.session_state.get("user_role", "Energy Analyst")))
    login_time = html.escape(str(st.session_state.get("login_time", "Session Active")))

    col1, col2 = st.columns(2, gap="large")

    with col1:
        # Operator Identity Card
        st.markdown(
            f"""
<div class="profile-card">
  <div class="profile-card-title">👤 Active Operator Session</div>
  <div class="profile-info-row">
    <span class="profile-info-label">Logged-in Operator:</span>
    <span class="profile-info-val">{curr_user}</span>
  </div>
  <div class="profile-info-row">
    <span class="profile-info-label">Assigned Role:</span>
    <span class="profile-info-val">{assigned_role}</span>
  </div>
  <div class="profile-info-row">
    <span class="profile-info-label">Session Status:</span>
    <span class="profile-info-val" style="color: #10b981;">● Authenticated (Online)</span>
  </div>
  <div class="profile-info-row">
    <span class="profile-info-label">Login Timestamp:</span>
    <span class="profile-info-val">{login_time}</span>
  </div>
  <div class="profile-info-row">
    <span class="profile-info-label">Password Hashing:</span>
    <span class="profile-info-val">PBKDF2-HMAC-SHA256</span>
  </div>
</div>
""",
            unsafe_allow_html=True
        )

        # Secondary Sign Out Button
        if st.button("🚪 Sign Out of Console", width="stretch", key="profile_sign_out_btn"):
            db.log_activity("LOGOUT", username=st.session_state.get("username"), user_id=st.session_state.get("user_id"), details="Operator signed out via profile page")
            st.session_state.authenticated = False
            st.session_state.username = ""
            st.session_state.user_role = "Energy Analyst"
            st.session_state.user_id = None
            st.session_state.login_time = None
            st.session_state.nav_selection = "Overview"
            if "sidebar_nav_radio" in st.session_state:
                del st.session_state["sidebar_nav_radio"]
            if "admin_history_view_scope" in st.session_state:
                del st.session_state["admin_history_view_scope"]
            st.rerun()

        st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)

        # Application Specs
        st.markdown(
            """
<div class="profile-card">
  <div class="profile-card-title">⚡ Application Metadata</div>
  <div class="profile-info-row">
    <span class="profile-info-label">Application:</span>
    <span class="profile-info-val">SmartEnergy Telemetry & Anomaly Detector</span>
  </div>
  <div class="profile-info-row">
    <span class="profile-info-label">Architecture:</span>
    <span class="profile-info-val">Multi-Page Streamlit Enterprise SaaS Console</span>
  </div>
  <div class="profile-info-row">
    <span class="profile-info-label">Theme Mode:</span>
    <span class="profile-info-val">Emerald & Mint Light Theme</span>
  </div>
  <div class="profile-info-row">
    <span class="profile-info-label">Release Version:</span>
    <span class="profile-info-val">v2.1 Professional Edition</span>
  </div>
</div>
""",
            unsafe_allow_html=True
        )

    with col2:
        # Machine Learning Engine Diagnostics
        model_size = os.path.getsize(MODEL_PATH) / 1024 if os.path.exists(MODEL_PATH) else 0
        st.markdown(
            f"""
<div class="profile-card">
  <div class="profile-card-title">🤖 Machine Learning Diagnostics</div>
  <div class="profile-info-row">
    <span class="profile-info-label">Model Architecture:</span>
    <span class="profile-info-val">Isolation Forest (100 Trees)</span>
  </div>
  <div class="profile-info-row">
    <span class="profile-info-label">Model Artifact:</span>
    <span class="profile-info-val">{MODEL_PATH}</span>
  </div>
  <div class="profile-info-row">
    <span class="profile-info-label">Artifact File Size:</span>
    <span class="profile-info-val">{model_size:.1f} KB</span>
  </div>
  <div class="profile-info-row">
    <span class="profile-info-label">Contamination Parameter:</span>
    <span class="profile-info-val">0.05 (5.00%)</span>
  </div>
  <div class="profile-info-row">
    <span class="profile-info-label">Engine Status:</span>
    <span class="profile-info-val" style="color: #10b981;">● Calibrated & Operational</span>
  </div>
</div>
""",
            unsafe_allow_html=True
        )

        # Database & Dataset Diagnostics
        dataset_size = os.path.getsize(DATASET_PATH) / (1024 * 1024) if os.path.exists(DATASET_PATH) else 0
        db_size = os.path.getsize(db.DB_PATH) / 1024 if os.path.exists(db.DB_PATH) else 0

        st.markdown(
            f"""
<div class="profile-card">
  <div class="profile-card-title">💾 Database & Dataset Diagnostics</div>
  <div class="profile-info-row">
    <span class="profile-info-label">Database Engine:</span>
    <span class="profile-info-val">SQLite 3</span>
  </div>
  <div class="profile-info-row">
    <span class="profile-info-label">Database Path:</span>
    <span class="profile-info-val">{db.DB_PATH}</span>
  </div>
  <div class="profile-info-row">
    <span class="profile-info-label">Database Size:</span>
    <span class="profile-info-val">{db_size:.1f} KB</span>
  </div>
  <div class="profile-info-row">
    <span class="profile-info-label">Source Dataset File:</span>
    <span class="profile-info-val">{DATASET_PATH}</span>
  </div>
  <div class="profile-info-row">
    <span class="profile-info-label">Dataset File Size:</span>
    <span class="profile-info-val">{dataset_size:.1f} MB</span>
  </div>
  <div class="profile-info-row">
    <span class="profile-info-label">Monitored Observations:</span>
    <span class="profile-info-val">{len(data) if data is not None else 0:,} Rows</span>
  </div>
</div>
""",
            unsafe_allow_html=True
        )


# ------------------------------------------------------------------------------
# 12. Main Controller & Application Entry Point
# ------------------------------------------------------------------------------

def main():
    """Main routing and execution lifecycle."""
    # Enforce Login Gatekeeper
    if not st.session_state.authenticated:
        render_login_page()
        return

    # Render Persistent Navigation Sidebar
    render_sidebar()

    # Safely load cached model and dataset resources with graceful loading feedback
    try:
        model = load_trained_model()
    except Exception as e:
        model = None
        st.error(f"Error loading machine learning model: {e}")

    # Dispatch to Active Page (load 100k historical dataset only on pages that need it)
    active_page = st.session_state.nav_selection
    needs_dataset = any(p in active_page for p in ("Overview", "Dashboard", "Analytics", "Anomaly Monitoring", "Profile"))

    dashboard_data = None
    if needs_dataset:
        try:
            with st.spinner("Loading historical energy telemetry..."):
                dashboard_data = load_and_preprocess_dataset()
        except Exception as e:
            dashboard_data = None
            st.error(f"Error loading and preprocessing electricity dataset: {e}")

    if "Overview" in active_page or "Dashboard" in active_page:
        render_dashboard(dashboard_data, model)
    elif "Check Consumption" in active_page:
        render_check_consumption(model)
    elif "Analytics" in active_page:
        render_analytics(dashboard_data)
    elif "Anomaly Monitoring" in active_page:
        render_anomaly_monitoring(dashboard_data)
    elif "ML Model" in active_page:
        render_ml_model()
    elif "Profile" in active_page:
        render_profile(dashboard_data, model)
    else:
        render_dashboard(dashboard_data, model)

    # Enterprise Footer
    st.markdown(
        """
<div class="custom-footer">
  <strong>SmartEnergy</strong> • Smart Electricity Consumption Anomaly Detection System<br>
  Enterprise Telemetry Console • Unsupervised Isolation Forest Engine • Preserved Historical Observations & Model
</div>
""",
        unsafe_allow_html=True
    )


if __name__ == "__main__":
    main()