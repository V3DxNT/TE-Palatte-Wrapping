"""TE Connectivity × NMIT — AI-Driven Pallet Wrapping Station Dashboard (Layer 6).

Run with:
  streamlit run app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import altair as alt
import cv2
import numpy as np
import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import load_programs, load_settings, resolve_path
from src.pipeline import PalletWrappingPipeline
from src.plc_interface import plc_payload_to_json
from src.preprocessor import decode_image_bytes

# ---------------------------------------------------------------------------
# Page Setup & High-Contrast TE Connectivity Light Theme CSS
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="AI-Driven Pallet Wrapping Station | TE Connectivity × NMIT",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
  :root {
    --te-orange: #E98300;
    --te-orange-dark: #C2410C;
    --te-orange-soft: #FFF7ED;
    --te-navy: #0F1E33;
    --te-navy-mid: #1E3A5F;
    --te-slate: #334155;
    --te-muted: #64748B;
    --te-bg: #F4F6FA;
    --te-card: #FFFFFF;
    --te-border: #DCE3EC;
    --te-green: #059669;
    --te-red: #DC2626;
  }

  /* ---- Global high-contrast light canvas (overrides browser dark mode) ---- */
  html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
    background-color: var(--te-bg) !important;
    color: var(--te-navy) !important;
    font-family: "Inter", "Segoe UI", system-ui, -apple-system, sans-serif;
  }
  [data-testid="stHeader"] {
    background-color: rgba(244, 246, 250, 0.92) !important;
    backdrop-filter: blur(8px);
    border-bottom: 1px solid var(--te-border);
  }
  [data-testid="stHeader"] * {
    color: var(--te-navy) !important;
  }
  [data-testid="stMainBlockContainer"], .block-container {
    padding-top: 1.25rem !important;
    padding-bottom: 2.5rem !important;
    max-width: 1420px;
  }

  /* ---- Ensure ALL main canvas text is crisp dark navy ---- */
  [data-testid="stMain"] h1,
  [data-testid="stMain"] h2,
  [data-testid="stMain"] h3,
  [data-testid="stMain"] h4,
  [data-testid="stMain"] h5,
  [data-testid="stMain"] h6,
  [data-testid="stMain"] p,
  [data-testid="stMain"] li,
  [data-testid="stMain"] label,
  [data-testid="stMain"] span,
  [data-testid="stMain"] [data-testid="stMarkdownContainer"] {
    color: var(--te-navy);
  }
  [data-testid="stMain"] [data-testid="stCaptionContainer"],
  [data-testid="stMain"] [data-testid="stCaptionContainer"] * {
    color: var(--te-slate) !important;
    font-size: 0.83rem !important;
  }

  /* ---- Sidebar polished light industrial look ---- */
  [data-testid="stSidebar"] {
    background: #FFFFFF !important;
    border-right: 1px solid var(--te-border) !important;
  }
  [data-testid="stSidebar"] h1,
  [data-testid="stSidebar"] h2,
  [data-testid="stSidebar"] h3,
  [data-testid="stSidebar"] h4,
  [data-testid="stSidebar"] p,
  [data-testid="stSidebar"] label,
  [data-testid="stSidebar"] span,
  [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {
    color: var(--te-navy) !important;
  }
  [data-testid="stSidebar"] [data-testid="stCaptionContainer"],
  [data-testid="stSidebar"] [data-testid="stCaptionContainer"] * {
    color: var(--te-slate) !important;
  }
  [data-testid="stSidebar"] [data-baseweb="select"] > div,
  [data-testid="stSidebar"] input {
    background-color: #F8FAFC !important;
    color: var(--te-navy) !important;
    border: 1px solid #CBD5E1 !important;
    border-radius: 8px !important;
  }
  [data-testid="stSidebar"] [data-baseweb="select"] * {
    color: var(--te-navy) !important;
  }
  [data-testid="stSidebar"] hr {
    border-color: var(--te-border) !important;
    margin: 0.9rem 0 !important;
  }

  /* ---- Light inline code chips (fixes black code pills!) ---- */
  [data-testid="stMain"] code:not(pre code),
  [data-testid="stSidebar"] code:not(pre code) {
    background-color: #EEF2F7 !important;
    color: #0F1E33 !important;
    border: 1px solid #CBD5E1 !important;
    border-radius: 5px !important;
    padding: 0.10rem 0.40rem !important;
    font-size: 0.82rem !important;
    font-weight: 600 !important;
  }

  /* ---- Dark code blocks with crisp light syntax text ---- */
  [data-testid="stMain"] pre,
  [data-testid="stMain"] [data-testid="stCode"] pre {
    background-color: #0F1E33 !important;
    color: #F1F5F9 !important;
    border: 1px solid #1E3A5F !important;
    border-radius: 10px !important;
  }
  [data-testid="stMain"] pre code,
  [data-testid="stMain"] [data-testid="stCode"] code {
    background: transparent !important;
    color: #F1F5F9 !important;
    border: none !important;
    padding: 0 !important;
  }

  /* ---- Hero banner (keeps white text ONLY inside dark hero) ---- */
  .hero-banner {
    background: linear-gradient(125deg, #0F1E33 0%, #163052 68%, #224168 100%);
    border-left: 7px solid #E98300;
    border-radius: 14px;
    padding: 1.35rem 1.7rem;
    margin-bottom: 1.05rem;
    box-shadow: 0 8px 24px rgba(15, 30, 51, 0.14);
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 1.2rem;
    flex-wrap: wrap;
  }
  .hero-banner, .hero-banner * {
    color: #FFFFFF !important;
  }
  .hero-kicker {
    color: #FDBA74 !important;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.11em;
    text-transform: uppercase;
    margin-bottom: 0.3rem;
  }
  .hero-title {
    font-size: 1.85rem;
    font-weight: 800;
    margin: 0;
    line-height: 1.15;
    letter-spacing: -0.015em;
  }
  .hero-sub {
    color: #DBEAFE !important;
    font-size: 0.90rem;
    margin-top: 0.35rem;
    line-height: 1.4;
  }
  .hero-badges {
    display: flex;
    flex-direction: column;
    align-items: flex-end;
    gap: 0.45rem;
  }
  .status-badge {
    background: rgba(16, 185, 129, 0.18);
    border: 1px solid rgba(52, 211, 153, 0.55);
    color: #A7F3D0 !important;
    padding: 0.28rem 0.75rem;
    border-radius: 999px;
    font-size: 0.74rem;
    font-weight: 700;
    letter-spacing: 0.04em;
    white-space: nowrap;
  }
  .meta-badge {
    background: rgba(255, 255, 255, 0.10);
    border: 1px solid rgba(255, 255, 255, 0.22);
    color: #F8FAFC !important;
    padding: 0.22rem 0.7rem;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 600;
    white-space: nowrap;
  }

  /* ---- Polished pill navigation tabs (100% readable!) ---- */
  [data-testid="stMain"] [data-baseweb="tab-list"] {
    background: #FFFFFF !important;
    padding: 0.38rem !important;
    border-radius: 12px !important;
    border: 1px solid var(--te-border) !important;
    box-shadow: 0 2px 8px rgba(15, 30, 51, 0.04);
    gap: 0.28rem !important;
    margin-bottom: 1.0rem !important;
    flex-wrap: wrap;
  }
  [data-testid="stMain"] [data-baseweb="tab"] {
    background: transparent !important;
    color: #334155 !important;
    border-radius: 8px !important;
    padding: 0.48rem 0.95rem !important;
    font-weight: 600 !important;
    font-size: 0.88rem !important;
    border: 1px solid transparent !important;
    transition: all 0.15s ease;
  }
  [data-testid="stMain"] [data-baseweb="tab"] * {
    color: #334155 !important;
  }
  [data-testid="stMain"] [data-baseweb="tab"]:hover {
    background: #F1F5F9 !important;
    color: #0F1E33 !important;
  }
  [data-testid="stMain"] [data-baseweb="tab"]:hover * {
    color: #0F1E33 !important;
  }
  [data-testid="stMain"] [data-baseweb="tab"][aria-selected="true"] {
    background: #FFF7ED !important;
    border: 1px solid #FDBA74 !important;
    color: #9A3412 !important;
    font-weight: 700 !important;
  }
  [data-testid="stMain"] [data-baseweb="tab"][aria-selected="true"] * {
    color: #9A3412 !important;
  }
  [data-testid="stMain"] [data-baseweb="tab-highlight"] {
    background-color: #E98300 !important;
    height: 3px !important;
    border-radius: 3px !important;
  }
  [data-testid="stMain"] [data-baseweb="tab-border"] {
    display: none !important;
  }

  /* ---- 5-Stage Pipeline Progress Strip ---- */
  .stage-strip {
    display: grid;
    grid-template-columns: repeat(5, minmax(0, 1fr));
    gap: 0.6rem;
    margin-bottom: 0.9rem;
  }
  @media (max-width: 900px) {
    .stage-strip { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  }
  .stage-node {
    background: #FFFFFF;
    border: 1px solid var(--te-border);
    border-top: 3px solid #94A3B8;
    border-radius: 10px;
    padding: 0.55rem 0.75rem;
    box-shadow: 0 1px 4px rgba(15, 30, 51, 0.04);
  }
  .stage-node.done { border-top-color: #10B981; background: #F0FDF4; border-color: #BBF7D0; }
  .stage-node.fail { border-top-color: #DC2626; background: #FEF2F2; border-color: #FECACA; }
  .stage-node.active { border-top-color: #E98300; background: #FFF7ED; border-color: #FED7AA; }
  .stage-num { font-size: 0.66rem; font-weight: 800; color: #64748B !important; letter-spacing: 0.07em; text-transform: uppercase; }
  .stage-name { font-size: 0.84rem; font-weight: 700; color: #0F1E33 !important; margin-top: 0.1rem; }
  .stage-state { font-size: 0.72rem; font-weight: 600; color: #334155 !important; margin-top: 0.08rem; }

  /* ---- Executive KPI Cards ---- */
  .te-card, .te-card-navy, .te-card-green {
    background: #FFFFFF;
    border: 1px solid var(--te-border);
    border-top: 4px solid #E98300;
    border-radius: 12px;
    padding: 0.95rem 1.1rem;
    box-shadow: 0 2px 10px rgba(15, 30, 51, 0.05);
    margin-bottom: 0.7rem;
    transition: transform 0.15s ease, box-shadow 0.15s ease;
  }
  .te-card:hover, .te-card-navy:hover, .te-card-green:hover {
    transform: translateY(-2px);
    box-shadow: 0 6px 18px rgba(15, 30, 51, 0.09);
  }
  .te-card-navy { border-top-color: #0F1E33; }
  .te-card-green { border-top-color: #10B981; }
  .kpi-label {
    font-size: 0.70rem;
    font-weight: 700;
    color: #475569 !important;
    text-transform: uppercase;
    letter-spacing: 0.06em;
  }
  .kpi-value {
    font-size: 1.48rem;
    font-weight: 800;
    color: #0F1E33 !important;
    margin-top: 0.18rem;
    line-height: 1.2;
  }
  .kpi-sub {
    font-size: 0.76rem;
    color: #475569 !important;
    margin-top: 0.18rem;
  }

  /* ---- Gate Status Banners ---- */
  .gate-pass {
    background: #ECFDF5;
    border: 1px solid #6EE7B7;
    border-left: 6px solid #059669;
    color: #064E3B !important;
    border-radius: 10px;
    padding: 0.78rem 1.05rem;
    font-weight: 600;
    font-size: 0.90rem;
    margin-bottom: 0.85rem;
  }
  .gate-pass * { color: #064E3B !important; }
  .gate-pass code { background: #D1FAE5 !important; border-color: #6EE7B7 !important; color: #064E3B !important; }
  .gate-fail {
    background: #FEF2F2;
    border: 1px solid #FCA5A5;
    border-left: 6px solid #DC2626;
    color: #7F1D1D !important;
    border-radius: 10px;
    padding: 0.78rem 1.05rem;
    font-weight: 600;
    font-size: 0.90rem;
    margin-bottom: 0.85rem;
  }
  .gate-fail * { color: #7F1D1D !important; }

  /* ---- Selected Recipe Hero Card ---- */
  .recipe-header {
    background: linear-gradient(120deg, #0F1E33 0%, #1C3558 100%);
    border-radius: 12px;
    padding: 1.05rem 1.25rem;
    border-left: 6px solid #E98300;
    margin: 0.65rem 0 0.85rem 0;
    box-shadow: 0 6px 18px rgba(15, 30, 51, 0.12);
  }
  .recipe-header, .recipe-header * { color: #FFFFFF !important; }
  .recipe-sub { color: #DBEAFE !important; font-size: 0.86rem; margin-top: 0.3rem; }
  .recipe-savings { color: #34D399 !important; font-size: 1.95rem; font-weight: 800; line-height: 1.1; }
  .pill {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 700;
    background: #E98300 !important;
    color: #FFFFFF !important;
    margin-right: 6px;
  }
  .pill-navy {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 700;
    background: rgba(255, 255, 255, 0.16) !important;
    color: #F8FAFC !important;
    border: 1px solid rgba(255, 255, 255, 0.32);
  }

  /* ---- Program Profile Cards (Slide 3 style) ---- */
  .prog-card {
    background: #FFFFFF;
    border: 1px solid var(--te-border);
    border-radius: 12px;
    overflow: hidden;
    box-shadow: 0 3px 12px rgba(15, 30, 51, 0.06);
    margin-bottom: 0.8rem;
  }
  .prog-card-top {
    padding: 0.75rem 1.0rem;
    display: flex;
    justify-content: space-between;
    align-items: center;
  }
  .prog-card-top * { color: #FFFFFF !important; }
  .prog-card-body { padding: 0.85rem 1.0rem; }
  .prog-row {
    display: flex;
    justify-content: space-between;
    border-bottom: 1px solid #F1F5F9;
    padding: 0.38rem 0;
    font-size: 0.84rem;
  }
  .prog-row:last-child { border-bottom: none; }
  .prog-k { color: #64748B !important; font-weight: 600; }
  .prog-v { color: #0F1E33 !important; font-weight: 700; }

  /* ---- Styled HTML Tables (Architecture tab, razor sharp!) ---- */
  .arch-table {
    width: 100%;
    border-collapse: separate;
    border-spacing: 0;
    background: #FFFFFF;
    border: 1px solid var(--te-border);
    border-radius: 12px;
    overflow: hidden;
    box-shadow: 0 2px 10px rgba(15, 30, 51, 0.05);
    margin-bottom: 1rem;
  }
  .arch-table thead th {
    background: #0F1E33;
    color: #FFFFFF !important;
    font-size: 0.78rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    padding: 0.78rem 0.95rem;
    text-align: left;
  }
  .arch-table tbody td {
    padding: 0.72rem 0.95rem;
    border-bottom: 1px solid #E2E8F0;
    color: #1E293B !important;
    font-size: 0.87rem;
    vertical-align: middle;
  }
  .arch-table tbody tr:nth-child(even) td { background: #F8FAFC; }
  .arch-table tbody tr:last-child td { border-bottom: none; }
  .layer-tag {
    display: inline-block;
    background: #FFF7ED;
    color: #C2410C !important;
    border: 1px solid #FDBA74;
    border-radius: 6px;
    padding: 2px 8px;
    font-size: 0.74rem;
    font-weight: 800;
    white-space: nowrap;
  }
  .file-chip {
    display: inline-block;
    background: #EEF2F7;
    color: #0F1E33 !important;
    border: 1px solid #CBD5E1;
    border-radius: 5px;
    padding: 2px 7px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 0.77rem;
    font-weight: 600;
    margin: 1px 2px;
  }

  /* ---- Markdown tables, Expanders, Inputs, Buttons, Metrics ---- */
  [data-testid="stMain"] table {
    background: #FFFFFF !important;
    color: #0F1E33 !important;
    border-radius: 8px;
    overflow: hidden;
  }
  [data-testid="stMain"] table th {
    background: #0F1E33 !important;
    color: #FFFFFF !important;
    font-weight: 700 !important;
  }
  [data-testid="stMain"] table td {
    color: #1E293B !important;
    border-color: #E2E8F0 !important;
  }
  [data-testid="stExpander"] {
    background: #FFFFFF !important;
    border: 1px solid var(--te-border) !important;
    border-radius: 10px !important;
  }
  [data-testid="stExpander"] summary,
  [data-testid="stExpander"] summary * {
    color: #0F1E33 !important;
    font-weight: 700 !important;
  }
  [data-testid="stMetric"] {
    background: #FFFFFF !important;
    border: 1px solid var(--te-border) !important;
    border-top: 3px solid #E98300 !important;
    border-radius: 10px !important;
    padding: 0.7rem 0.9rem !important;
  }
  [data-testid="stMetricLabel"], [data-testid="stMetricLabel"] * {
    color: #475569 !important;
    font-weight: 700 !important;
  }
  [data-testid="stMetricValue"], [data-testid="stMetricValue"] * {
    color: #0F1E33 !important;
    font-weight: 800 !important;
  }
  [data-testid="stMain"] [data-baseweb="select"] > div,
  [data-testid="stMain"] [data-testid="stFileUploader"] section {
    background: #FFFFFF !important;
    border: 1px solid #CBD5E1 !important;
    border-radius: 8px !important;
    color: #0F1E33 !important;
  }
  [data-testid="stMain"] [data-baseweb="select"] *,
  [data-testid="stMain"] [data-testid="stFileUploader"] * {
    color: #0F1E33 !important;
  }
  [data-testid="stMain"] [data-baseweb="radio"] label {
    background: #FFFFFF;
    border: 1px solid var(--te-border);
    padding: 0.32rem 0.72rem;
    border-radius: 8px;
    margin-right: 0.35rem;
  }
  [data-testid="stDownloadButton"] button,
  [data-testid="stButton"] button {
    border-radius: 8px !important;
    font-weight: 700 !important;
    border: 1px solid #CBD5E1 !important;
    background: #FFFFFF !important;
    color: #0F1E33 !important;
  }
  [data-testid="stButton"] button[kind="primary"] {
    background: #E98300 !important;
    border-color: #C26D00 !important;
    color: #FFFFFF !important;
  }
  [data-testid="stButton"] button[kind="primary"] * {
    color: #FFFFFF !important;
  }
  [data-testid="stDownloadButton"] button:hover,
  [data-testid="stButton"] button:hover {
    border-color: #E98300 !important;
    color: #9A3412 !important;
  }
  [data-testid="stAlert"] {
    border-radius: 10px !important;
  }
  [data-testid="stAlert"] p,
  [data-testid="stAlert"] span,
  [data-testid="stAlert"] div {
    color: #0F1E33 !important;
  }
  /* Crisp image captions */
  [data-testid="stImageCaption"] {
    color: #334155 !important;
    font-weight: 600 !important;
    font-size: 0.80rem !important;
  }
  /* Section card container */
  .section-box {
    background: #FFFFFF;
    border: 1px solid var(--te-border);
    border-radius: 12px;
    padding: 1.05rem 1.25rem;
    margin-bottom: 0.9rem;
    box-shadow: 0 2px 8px rgba(15, 30, 51, 0.04);
  }
  .section-title {
    font-size: 1.08rem;
    font-weight: 800;
    color: #0F1E33 !important;
    margin: 0 0 0.25rem 0;
  }
  .section-desc {
    font-size: 0.85rem;
    color: #475569 !important;
    margin: 0;
  }
  .sidebar-brand {
    background: linear-gradient(135deg, #0F1E33 0%, #1C3558 100%);
    padding: 0.95rem 1.05rem;
    border-radius: 11px;
    border-left: 5px solid #E98300;
    margin-bottom: 0.9rem;
    box-shadow: 0 4px 12px rgba(15, 30, 51, 0.12);
  }
  .sidebar-brand * { color: #FFFFFF !important; }
  .credits-banner {
    background: linear-gradient(125deg, #0F1E33 0%, #1B3456 100%);
    border-left: 6px solid #E98300;
    border-radius: 12px;
    padding: 1.05rem 1.3rem;
    margin-top: 0.7rem;
  }
  .credits-banner, .credits-banner * { color: #FFFFFF !important; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Altair Light Theme Styling Helper
# ---------------------------------------------------------------------------
def style_chart(chart: alt.Chart) -> alt.Chart:
    return (
        chart.configure_view(strokeWidth=0, fill="#FFFFFF")
        .configure(background="#FFFFFF")
        .configure_axis(
            labelColor="#334155",
            titleColor="#0F1E33",
            gridColor="#E2E8F0",
            domainColor="#CBD5E1",
            labelFontSize=12,
            titleFontSize=12,
            titleFontWeight="bold",
        )
        .configure_legend(
            labelColor="#1E293B",
            titleColor="#0F1E33",
            orient="top",
        )
    )


# ---------------------------------------------------------------------------
# Cached Pipeline & Metadata Loaders
# ---------------------------------------------------------------------------
@st.cache_resource
def get_pipeline(backend_choice: str) -> PalletWrappingPipeline:
    settings = load_settings()
    programs = load_programs()
    return PalletWrappingPipeline(
        settings=settings, programs_cfg=programs, detector_backend=backend_choice
    )


def load_json_if_exists(path_str: str) -> dict | None:
    p = resolve_path(path_str)
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return None
    return None


def bgr_to_rgb(img_bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


def kpi_card(label: str, value: str, sub: str = "", variant: str = "orange") -> None:
    cls = {
        "orange": "te-card",
        "navy": "te-card-navy",
        "green": "te-card-green",
    }.get(variant, "te-card")
    st.markdown(
        f"""
        <div class="{cls}">
          <div class="kpi-label">{label}</div>
          <div class="kpi-value">{value}</div>
          <div class="kpi-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_pipeline_strip(status: str | None) -> None:
    if status == "PASSED":
        states = [("done", "Captured"), ("done", "Quality OK"), ("done", "Pallet Found"), ("done", "Classified"), ("done", "PLC Ready")]
    elif status == "REJECTED_QUALITY":
        states = [("done", "Captured"), ("fail", "Blocked"), ("", "Skipped"), ("", "Skipped"), ("", "Halted")]
    elif status == "REJECTED_NO_PALLET":
        states = [("done", "Captured"), ("done", "Quality OK"), ("fail", "No Pallet"), ("", "Skipped"), ("", "Halted")]
    else:
        states = [("active", "Ready"), ("", "Pending"), ("", "Pending"), ("", "Pending"), ("", "Pending")]

    labels = [
        ("Stage 1", "Image Capture"),
        ("Stage 2", "OpenCV Pre-Process"),
        ("Stage 3", "YOLO Gate"),
        ("Stage 4", "ML Classify"),
        ("Stage 5", "Decision & PLC"),
    ]
    cards = []
    for (num, name), (cls, state) in zip(labels, states):
        icon = {"done": "✓ ", "fail": "✕ ", "active": "● "}.get(cls, "○ ")
        cards.append(
            f'<div class="stage-node {cls}">'
            f'<div class="stage-num">{num}</div>'
            f'<div class="stage-name">{name}</div>'
            f'<div class="stage-state">{icon}{state}</div>'
            f'</div>'
        )
    st.markdown(f'<div class="stage-strip">{"".join(cards)}</div>', unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------
settings = load_settings()
programs_cfg = load_programs()
iso_map = settings.get("iso_footprints", {})

with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-brand">
          <div style="font-size:0.70rem;color:#FDBA74 !important;font-weight:800;letter-spacing:0.10em;">TE CONNECTIVITY × NMIT</div>
          <div style="font-size:1.10rem;font-weight:800;margin-top:3px;">Station Control Panel</div>
          <div style="font-size:0.75rem;color:#DBEAFE !important;margin-top:2px;">Station ID: TE-PALLET-WRAP-01</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    backend_choice = st.selectbox(
        "Detection Engine Backend",
        options=["auto", "custom_onnx", "custom_torch", "hybrid"],
        index=0,
        help="Auto selects Ultralytics YOLO if models/yolo_pallet_best.pt is installed, else ONNX/PyTorch PalletGridYOLO.",
    )
    iso_key = st.selectbox(
        "ISO 6780 Pallet Footprint",
        options=list(iso_map.keys()),
        format_func=lambda k: iso_map[k]["label"],
    )
    conf_thr = st.slider(
        "Detection Confidence Gate",
        min_value=0.20,
        max_value=0.90,
        value=float(settings["detection"]["confidence_threshold"]),
        step=0.02,
    )
    allow_fallback = st.checkbox(
        "Hybrid OpenCV Assist (real photos)",
        value=True,
        help="If neural YOLO misses on an unseen real photograph, run structural contour fallback (clearly labeled).",
    )
    use_manual_ppm = st.checkbox("Override Camera Scale (px/m)", value=False)
    override_ppm = None
    if use_manual_ppm:
        override_ppm = st.number_input("Scale (pixels / meter)", min_value=50.0, max_value=800.0, value=195.0, step=5.0)

    st.divider()
    st.markdown("**Operator Load Modifiers**")
    manual_cls = st.selectbox("Manual Class Override", options=["None (AI Auto)", "SMALL", "MEDIUM", "LARGE"])
    manual_override_val = None if manual_cls.startswith("None") else manual_cls
    heavy_ovr = st.checkbox("Heavy Load Boost (+tension, +1 B-wrap)")
    fragile_ovr = st.checkbox("Fragile Mode (-tension, +1 T-wrap)")

    st.divider()
    show_preproc = st.checkbox("Show OpenCV Pre-Processing Layers", value=True)
    log_runs = st.checkbox("Log Inspections to SQLite Audit DB", value=True)

pipeline = get_pipeline(backend_choice)

with st.sidebar:
    st.divider()
    st.markdown(
        f"""
        <div style="background:#F8FAFC;border:1px solid #DCE3EC;border-radius:9px;padding:0.7rem 0.85rem;font-size:0.78rem;color:#334155;">
          <div style="font-weight:800;color:#0F1E33;margin-bottom:4px;">ACTIVE RUNTIME</div>
          <div><b>Detector:</b> {pipeline.detector.active_backend}</div>
          <div style="margin-top:3px;"><b>Classifier:</b> {pipeline.classifier.model_name}</div>
          <div style="margin-top:3px;"><b>PLC:</b> <code>{settings['plc']['host']}:{settings['plc']['port']}</code></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# Hero Banner
# ---------------------------------------------------------------------------
st.markdown(
    f"""
    <div class="hero-banner">
      <div>
        <div class="hero-kicker">Computer Vision &amp; Industrial Automation · Proposal Implementation v1.0</div>
        <div class="hero-title">AI-Driven Pallet Wrapping Station</div>
        <div class="hero-sub">
          Automated 5-Stage Pipeline: Capture → OpenCV Pre-Process → YOLO Detection Gate → S/M/L ML Classification → PLC-Ready Wrapping Program
        </div>
      </div>
      <div class="hero-badges">
        <div class="status-badge">● STATION ONLINE · READY</div>
        <div class="meta-badge">Model: {pipeline.classifier.model_name} · TE-PALLET-WRAP-01</div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Navigation Tabs
# ---------------------------------------------------------------------------
tab_live, tab_batch, tab_analytics, tab_models, tab_programs, tab_arch = st.tabs(
    [
        "🎯 Live Station",
        "📂 Batch Inspector",
        "📊 Analytics & Audit Log",
        "🧠 Models & Benchmarks",
        "⚙️ Programs & Calibration",
        "🏗️ Architecture & Docs",
    ]
)

# ===========================================================================
# TAB 1: LIVE STATION
# ===========================================================================
with tab_live:
    src_col, info_col = st.columns([1.25, 1.75])
    input_image_bgr: np.ndarray | None = None
    source_name = "upload"

    with src_col:
        mode = st.radio(
            "Stage 1 · Image Acquisition Source",
            options=["Sample Gallery", "Upload Image", "Live Webcam"],
            horizontal=True,
        )
        if mode == "Sample Gallery":
            gallery_dir = resolve_path("data/sample_gallery")
            files = sorted(gallery_dir.glob("*.jpg")) if gallery_dir.exists() else []
            if files:
                chosen = st.selectbox(
                    "Select Showcase Pallet",
                    options=files,
                    format_func=lambda p: p.stem.replace("_", " ").title(),
                )
                input_image_bgr = cv2.imread(str(chosen))
                source_name = chosen.name
            else:
                st.warning("Sample gallery empty. Run `python scripts/generate_dataset.py`.")
        elif mode == "Upload Image":
            up = st.file_uploader("Upload Pallet Frame (JPG / PNG / BMP)", type=["jpg", "jpeg", "png", "bmp"])
            if up is not None:
                input_image_bgr = decode_image_bytes(up.getvalue())
                source_name = up.name
        else:
            cam = st.camera_input("Capture from Overhead / Station USB Webcam")
            if cam is not None:
                input_image_bgr = decode_image_bytes(cam.getvalue())
                source_name = "webcam_capture.jpg"

    with info_col:
        st.markdown(
            """
            <div class="te-card-navy" style="margin-top:0.2rem;">
              <div class="kpi-label">Closed-Loop Safety Gate (Proposal Slide 6)</div>
              <div style="font-size:0.88rem;color:#1E293B;margin-top:5px;line-height:1.48;">
                Every incoming frame must clear two automated checks before a wrapping recipe is dispatched:
                <b>(1) Frame Quality Gate</b> (brightness, contrast, motion blur) and
                <b>(2) YOLO Detection Gate</b> (<code>PALLET DETECTED?</code>).
                Invalid frames trigger an immediate <b>Retry Prompt</b> so the wrapper never executes a wrong program.
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if input_image_bgr is not None:
        out = pipeline.run(
            input_image_bgr,
            source_name=source_name,
            iso_footprint_key=iso_key,
            conf_threshold=conf_thr,
            override_ppm=override_ppm,
            allow_opencv_fallback=allow_fallback,
            manual_class_override=manual_override_val,
            heavy_override=heavy_ovr,
            fragile_override=fragile_ovr,
            log_to_db=log_runs,
        )

        render_pipeline_strip(out.status)

        if out.status == "PASSED":
            st.markdown(
                f'<div class="gate-pass">✅ GATE PASSED · Inspection <code>{out.inspection_id}</code> · '
                f'Pallet Detected (<b>{out.detection.primary.confidence:.1%}</b>) · Backend: {out.detection.backend_name} · '
                f'Total Latency: <b>{out.total_latency_ms:.1f} ms</b></div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div class="gate-fail">⛔ {out.status} · {out.error_stage} — '
                f'{out.error_message} Reposition the pallet or check lighting and retry capture.</div>',
                unsafe_allow_html=True,
            )

        if show_preproc:
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                st.image(bgr_to_rgb(out.preprocessed.original_bgr), caption="1. Raw Input (640×480)", width="stretch")
            with c2:
                st.image(bgr_to_rgb(out.preprocessed.processed_bgr), caption="2. Denoised + CLAHE", width="stretch")
            with c3:
                st.image(out.preprocessed.edges, caption="3. OpenCV Canny Edges", width="stretch")
            with c4:
                st.image(bgr_to_rgb(out.annotated_bgr), caption="4. Detection & HUD Output", width="stretch")
        else:
            c1, c2 = st.columns(2)
            with c1:
                st.image(bgr_to_rgb(out.preprocessed.original_bgr), caption="Original Captured Frame", width="stretch")
            with c2:
                st.image(bgr_to_rgb(out.annotated_bgr), caption="AI Detection & Calibrated Dimensions", width="stretch")

        if out.status == "PASSED" and out.program and out.features and out.classification and out.plc_payload:
            prog = out.program
            feat = out.features
            clf = out.classification

            for warn in prog.warnings:
                st.warning(f"⚠️ {warn}")

            st.markdown(
                f"""
                <div class="recipe-header">
                  <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:1rem;">
                    <div style="max-width:74%;">
                      <span class="pill">PROGRAM {prog.program_id} · {prog.code}</span>
                      <span class="pill-navy">{prog.duty_tier.upper()}</span>
                      <div style="font-size:1.45rem;font-weight:800;margin-top:8px;">
                        {prog.pallet_class} PALLET — {prog.name}
                      </div>
                      <div class="recipe-sub">{prog.decision_rationale}</div>
                    </div>
                    <div style="text-align:right;min-width:170px;">
                      <div style="font-size:0.70rem;color:#FDBA74 !important;font-weight:700;letter-spacing:0.07em;">EST. FILM SAVED VS MANUAL</div>
                      <div class="recipe-savings">{prog.film_saved_pct:.1f}%</div>
                      <div style="font-size:0.80rem;color:#DBEAFE !important;">{prog.film_saved_grams:.0f} g · ${prog.cost_saved_usd:.3f} / pallet</div>
                    </div>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            m1, m2, m3, m4, m5, m6 = st.columns(6)
            with m1:
                kpi_card("Est. Height", f"{feat.est_height_m:.2f} m", f"~{feat.est_layers} carton layers")
            with m2:
                kpi_card("Est. Footprint", f"{feat.est_width_m:.2f}×{feat.est_depth_m:.2f} m", f"Volume: {feat.est_volume_m3:.2f} m³")
            with m3:
                kpi_card("Film Gauge", prog.film_gauge_ga, f"{prog.film_thickness_um} μm LLDPE", variant="navy")
            with m4:
                kpi_card("Tension / Force", f"{prog.tension_pct}% ({prog.tension_level})", f"Containment: ~{prog.est_containment_kgf:.1f} kgf", variant="navy")
            with m5:
                kpi_card("Wraps (B / M / T)", f"{prog.bottom_wraps} / {prog.middle_wraps} / {prog.top_wraps}", f"Total: {prog.total_wraps} · Pre-stretch {prog.pre_stretch_pct}%", variant="green")
            with m6:
                kpi_card("Film Consumption", f"{prog.est_film_grams:.0f} g", f"{prog.est_film_length_m:.1f} m · ${prog.est_film_cost_usd:.3f}", variant="green")

            detail_l, detail_r = st.columns([1.15, 1.0])
            with detail_l:
                st.markdown('<div class="section-box"><div class="section-title">Classification Confidence</div><div class="section-desc">Calibrated probability distribution across Small, Medium, and Large classes.</div></div>', unsafe_allow_html=True)
                prob_df = pd.DataFrame(
                    [{"Class": k, "Probability": v * 100.0} for k, v in clf.probabilities.items()]
                )
                prob_chart = style_chart(
                    alt.Chart(prob_df)
                    .mark_bar(cornerRadiusEnd=6, size=42)
                    .encode(
                        x=alt.X("Class:N", sort=["SMALL", "MEDIUM", "LARGE"], title=None),
                        y=alt.Y("Probability:Q", scale=alt.Scale(domain=[0, 100]), title="Confidence (%)"),
                        color=alt.condition(
                            alt.datum.Class == clf.predicted_class,
                            alt.value("#E98300"),
                            alt.value("#CBD5E1"),
                        ),
                        tooltip=["Class", alt.Tooltip("Probability:Q", format=".1f")],
                    )
                    .properties(height=225)
                )
                st.altair_chart(prob_chart, width="stretch")
                st.caption(f"Classifier: **{clf.model_name}** · Calibration: **{feat.calibration_source}** · Scale: `{feat.pixels_per_meter:.1f} px/m`")

                with st.expander("View All 15 Extracted Geometric & Load Features"):
                    feat_items = [
                        {"Feature": k, "Value": f"{v:.4f}" if isinstance(v, float) else str(v)}
                        for k, v in feat.to_dict().items()
                        if k != "bbox_xyxy"
                    ]
                    st.dataframe(pd.DataFrame(feat_items), hide_index=True, width="stretch", height=260)

            with detail_r:
                st.markdown('<div class="section-box"><div class="section-title">Stage-by-Stage Latency</div><div class="section-desc">Real-time CPU execution time breakdown per pipeline layer.</div></div>', unsafe_allow_html=True)
                t_df = pd.DataFrame(
                    [{"Stage": k.replace("_ms", "").title(), "Latency (ms)": v} for k, v in out.stage_timings_ms.items()]
                )
                t_chart = style_chart(
                    alt.Chart(t_df)
                    .mark_bar(cornerRadiusEnd=6, color="#0F1E33")
                    .encode(
                        x=alt.X("Latency (ms):Q"),
                        y=alt.Y("Stage:N", sort="-x", title=None),
                        tooltip=["Stage", "Latency (ms)"],
                    )
                    .properties(height=225)
                )
                st.altair_chart(t_chart, width="stretch")

                if prog.modifiers_applied:
                    st.info("**Active Safety / Operator Rules:** " + " • ".join(prog.modifiers_applied))

                with st.expander("Operator Verification & Continuous Learning Feedback"):
                    fb_col1, fb_col2 = st.columns([2, 1])
                    with fb_col1:
                        fb_cls = st.selectbox(
                            "Confirm or Correct True Pallet Class",
                            options=["SMALL", "MEDIUM", "LARGE"],
                            index=["SMALL", "MEDIUM", "LARGE"].index(prog.pallet_class),
                            key=f"fb_sel_{out.inspection_id}",
                        )
                    with fb_col2:
                        st.write("")
                        if st.button("Save Feedback", key=f"fb_btn_{out.inspection_id}", type="primary"):
                            pipeline.db.update_feedback(out.inspection_id, fb_cls)
                            st.success(f"Logged `{fb_cls}` for `{out.inspection_id}`.")

            with st.expander("🔌 PLC / Modbus TCP Holding Register Payload (Stage 2 Machine Handoff)", expanded=False):
                reg_col, json_col = st.columns([1.25, 1.0])
                with reg_col:
                    reg_df = pd.DataFrame(out.plc_payload["modbus_holding_registers"])
                    st.dataframe(reg_df, hide_index=True, width="stretch", height=320)
                with json_col:
                    json_str = plc_payload_to_json(out.plc_payload)
                    st.code(json_str, language="json")
                    st.download_button(
                        "⬇️ Download PLC Recipe JSON",
                        data=json_str,
                        file_name=f"{out.inspection_id}_{prog.code}.json",
                        mime="application/json",
                    )

        else:
            q = out.preprocessed.quality
            q1, q2, q3 = st.columns(3)
            with q1:
                kpi_card("Mean Brightness", f"{q.brightness:.1f}", f"Valid: {settings['preprocessing']['min_brightness']:.0f}–{settings['preprocessing']['max_brightness']:.0f}")
            with q2:
                kpi_card("Sharpness (Laplacian)", f"{q.blur_variance:.1f}", f"Min required: {settings['preprocessing']['min_blur_variance']:.0f}", variant="navy")
            with q3:
                kpi_card("Contrast Std Dev", f"{q.contrast_std:.1f}", "Min required: 8.0", variant="green")
            st.info("🔁 **Closed-Loop Retry Action:** Adjust camera position, lighting, or pallet placement and submit a new frame.")
    else:
        render_pipeline_strip(None)
        st.info("Select a showcase pallet from the **Sample Gallery**, upload an image, or capture via webcam to run the full pipeline.")

# ===========================================================================
# TAB 2: BATCH INSPECTOR
# ===========================================================================
with tab_batch:
    st.markdown(
        '<div class="section-box"><div class="section-title">Batch Quality Gate &amp; Multi-Pallet Throughput</div>'
        '<div class="section-desc">Evaluate all 8 showcase frames or upload multiple pallet images to audit detection gates, class assignments, and film savings in one pass.</div></div>',
        unsafe_allow_html=True,
    )
    b_col1, b_col2 = st.columns([1, 2])
    with b_col1:
        run_gallery = st.button("▶ Run Entire Demo Gallery (8 Images)", type="primary")
    with b_col2:
        multi_uploads = st.file_uploader(
            "Or Upload Multiple Pallet Images",
            type=["jpg", "jpeg", "png", "bmp"],
            accept_multiple_files=True,
        )

    batch_images: list[tuple[str, np.ndarray]] = []
    if run_gallery:
        g_dir = resolve_path("data/sample_gallery")
        for p in sorted(g_dir.glob("*.jpg")):
            img = cv2.imread(str(p))
            if img is not None:
                batch_images.append((p.name, img))
    elif multi_uploads:
        for f in multi_uploads:
            batch_images.append((f.name, decode_image_bytes(f.getvalue())))

    if batch_images:
        rows = []
        thumbs = []
        for fname, img in batch_images:
            res = pipeline.run(
                img,
                source_name=fname,
                iso_footprint_key=iso_key,
                conf_threshold=conf_thr,
                allow_opencv_fallback=allow_fallback,
                log_to_db=False,
            )
            thumbs.append((fname, res))
            rows.append({
                "Image": fname,
                "Status": res.status,
                "Class": res.program.pallet_class if res.program else "—",
                "Program": res.program.code if res.program else "BLOCKED",
                "Det Conf": f"{res.detection.primary.confidence:.0%}" if res.detection and res.detection.primary else "—",
                "Height (m)": f"{res.features.est_height_m:.2f}" if res.features else "—",
                "Film (g)": res.program.est_film_grams if res.program else 0.0,
                "Saved (%)": res.program.film_saved_pct if res.program else 0.0,
                "Latency (ms)": res.total_latency_ms,
                "Backend": res.detection.backend_name if res.detection else "Quality Gate",
            })
        b_df = pd.DataFrame(rows)
        st.dataframe(b_df, hide_index=True, width="stretch")
        st.download_button(
            "⬇️ Export Batch Results CSV",
            data=b_df.to_csv(index=False).encode("utf-8"),
            file_name="pallet_batch_results.csv",
            mime="text/csv",
        )
        grid_cols = st.columns(4)
        for idx, (fname, res) in enumerate(thumbs):
            with grid_cols[idx % 4]:
                st.image(
                    bgr_to_rgb(res.annotated_bgr),
                    caption=f"{fname} → {res.program.pallet_class if res.program else res.status}",
                    width="stretch",
                )

# ===========================================================================
# TAB 3: ANALYTICS & AUDIT LOG
# ===========================================================================
with tab_analytics:
    st.markdown(
        '<div class="section-box"><div class="section-title">Live Operational Telemetry &amp; Audit Trail</div>'
        '<div class="section-desc">Real-time KPIs aggregated directly from SQLite (<code>data/station_logs.db</code>), separated from published external industry benchmarks.</div></div>',
        unsafe_allow_html=True,
    )
    kpis = pipeline.db.summary_kpis()
    ak1, ak2, ak3, ak4, ak5 = st.columns(5)
    with ak1:
        kpi_card("Total Inspections", str(kpis["total_events"]), f"{kpis['passed_count']} passed · {kpis['rejected_count']} blocked")
    with ak2:
        kpi_card("Cumulative Film Saved", f"{kpis['total_film_saved_g']:.0f} g", f"Avg {kpis['avg_film_saved_pct']:.1f}% vs manual LARGE", variant="green")
    with ak3:
        kpi_card("Est. Cost Savings", f"${kpis['total_cost_saved_usd']:.3f}", "Measured session total", variant="navy")
    with ak4:
        kpi_card("Est. Cycle Time Saved", f"{kpis['total_time_saved_sec']:.0f} s", "~20 s/pallet ref (Rehrig VOR)", variant="navy")
    with ak5:
        kpi_card("Avg Pipeline Latency", f"{kpis['avg_latency_ms']:.1f} ms", "CPU real-time inference")

    hist_df = pipeline.db.fetch_recent(limit=200)
    if not hist_df.empty:
        passed_df = hist_df[hist_df["status"] == "PASSED"].copy()
        if not passed_df.empty:
            ch1, ch2 = st.columns(2)
            with ch1:
                st.markdown("##### Pallet Class Distribution (Session)")
                cls_counts = passed_df["pallet_class"].value_counts().reset_index()
                cls_counts.columns = ["Class", "Count"]
                c_chart = style_chart(
                    alt.Chart(cls_counts)
                    .mark_bar(cornerRadiusEnd=6, size=48)
                    .encode(
                        x=alt.X("Class:N", sort=["SMALL", "MEDIUM", "LARGE"], title=None),
                        y=alt.Y("Count:Q"),
                        color=alt.Color("Class:N", scale=alt.Scale(domain=["SMALL", "MEDIUM", "LARGE"], range=["#10B981", "#E98300", "#0F1E33"])),
                    )
                    .properties(height=250)
                )
                st.altair_chart(c_chart, width="stretch")
            with ch2:
                st.markdown("##### Film Usage vs. Manual Baseline (g / pallet)")
                melt_src = passed_df[["inspection_id", "film_grams", "baseline_film_grams"]].head(15)
                melt_df = melt_src.melt("inspection_id", var_name="Mode", value_name="Grams")
                melt_df["Mode"] = melt_df["Mode"].map({"film_grams": "AI Optimized", "baseline_film_grams": "Manual (LARGE Baseline)"})
                f_chart = style_chart(
                    alt.Chart(melt_df)
                    .mark_bar(cornerRadiusEnd=4)
                    .encode(
                        x=alt.X("inspection_id:N", title="Inspection ID"),
                        y=alt.Y("Grams:Q", title="Film (grams)"),
                        color=alt.Color("Mode:N", scale=alt.Scale(domain=["AI Optimized", "Manual (LARGE Baseline)"], range=["#E98300", "#0F1E33"])),
                        xOffset="Mode:N",
                    )
                    .properties(height=250)
                )
                st.altair_chart(f_chart, width="stretch")

        st.markdown("##### Audit Log (SQLite: `data/station_logs.db`)")
        disp_cols = [
            "inspection_id", "timestamp_utc", "source_name", "status", "pallet_class",
            "program_code", "est_height_m", "tension_pct", "film_grams", "film_saved_pct",
            "latency_ms", "operator_feedback",
        ]
        st.dataframe(hist_df[[c for c in disp_cols if c in hist_df.columns]], hide_index=True, width="stretch", height=280)
        b1, b2 = st.columns([1, 4])
        with b1:
            st.download_button(
                "⬇️ Export Audit CSV",
                data=hist_df.drop(columns=["plc_json"], errors="ignore").to_csv(index=False).encode("utf-8"),
                file_name="station_audit_log.csv",
                mime="text/csv",
            )
        with b2:
            if st.button("🗑️ Clear Audit Log"):
                pipeline.db.clear_logs()
                st.rerun()
    else:
        st.info("No inspections logged yet. Run a pallet in the **Live Station** tab to populate telemetry.")

    st.divider()
    st.markdown("##### Published Industry Reference Benchmarks (Proposal Slides 8–9)")
    st.caption("Figures below are external published case-study benchmarks cited in the TE Connectivity proposal PDF — distinct from live measured session metrics above.")
    ib1, ib2, ib3 = st.columns(3)
    with ib1:
        kpi_card("Film Waste Reduction", "30–55%", "Robopac Cube Technology benchmark")
    with ib2:
        kpi_card("Transit Damage Reduction", "Up to 40%", "Robopac variable containment benchmark", variant="navy")
    with ib3:
        kpi_card("Manual Audit Time Cut", ">90%", "Rehrig Pacific VOR (~20 s/pallet saved)", variant="green")

# ===========================================================================
# TAB 4: MODELS & BENCHMARKS
# ===========================================================================
with tab_models:
    st.markdown(
        '<div class="section-box"><div class="section-title">Transparent Model Training, Evaluation &amp; Cross-Validation</div>'
        '<div class="section-desc">Metrics loaded live from saved JSON artifacts produced by <code>scripts/train_detector.py</code>, <code>scripts/train_classifier.py</code>, and <code>scripts/evaluate_pipeline.py</code>.</div></div>',
        unsafe_allow_html=True,
    )
    det_metrics = load_json_if_exists("models/detector_metrics.json")
    clf_metrics = load_json_if_exists("models/classifier_metrics.json")
    e2e_metrics = load_json_if_exists("models/e2e_benchmark.json")

    if e2e_metrics:
        st.markdown("##### End-to-End Held-Out Test Benchmark (165 Unseen Images)")
        e1, e2, e3, e4, e5 = st.columns(5)
        with e1:
            kpi_card("Detection Recall", f"{e2e_metrics['detection_recall']*100:.1f}%", f"{e2e_metrics['test_positive_count']} positive frames", variant="green")
        with e2:
            kpi_card("E2E Class Accuracy", f"{e2e_metrics['end_to_end_class_accuracy']*100:.1f}%", f"Cond: {e2e_metrics['conditional_class_accuracy']*100:.1f}%")
        with e3:
            kpi_card("Neg Gate Rejection", f"{e2e_metrics['negative_gate_rejection_rate']*100:.1f}%", f"{e2e_metrics['test_negative_count']} negative frames", variant="navy")
        with e4:
            kpi_card("Mean E2E Latency", f"{e2e_metrics['mean_e2e_latency_ms']:.1f} ms", f"P95: {e2e_metrics['p95_e2e_latency_ms']:.1f} ms", variant="navy")
        with e5:
            kpi_card("Avg Film Saved", f"{e2e_metrics['avg_film_saved_pct_vs_large_baseline']:.1f}%", "vs LARGE manual default", variant="green")

    col_d, col_c = st.columns(2)
    with col_d:
        st.markdown("##### Stage 3 · PalletGridYOLO Object Detector")
        if det_metrics:
            tm = det_metrics["test_metrics"]
            st.caption(
                f"**Architecture:** {det_metrics['architecture']} · **Params:** `{det_metrics['param_count']:,}` · "
                f"**Epochs:** `{det_metrics['epochs']}` · **Train Time:** `{det_metrics['train_seconds']}s`"
            )
            dm1, dm2, dm3, dm4 = st.columns(4)
            dm1.metric("mAP@0.5", f"{tm['map50']:.3f}")
            dm2.metric("Precision", f"{tm['precision']:.3f}")
            dm3.metric("Recall", f"{tm['recall']:.3f}")
            dm4.metric("Mean IoU", f"{tm['mean_iou']:.3f}")

            hist = pd.DataFrame([
                {
                    "Epoch": h["epoch"],
                    "Total Loss": h["loss"]["total"],
                    "Val mAP@0.5": h["val"]["map50"],
                    "Val F1": h["val"]["f1"],
                }
                for h in det_metrics.get("history", [])
            ])
            if not hist.empty:
                m_chart = style_chart(
                    alt.Chart(hist.melt("Epoch", var_name="Metric", value_name="Value"))
                    .mark_line(point=True, strokeWidth=2.5)
                    .encode(
                        x="Epoch:Q",
                        y="Value:Q",
                        color=alt.Color("Metric:N", scale=alt.Scale(range=["#0F1E33", "#E98300", "#10B981"])),
                    )
                    .properties(height=270)
                )
                st.altair_chart(m_chart, width="stretch")
            st.info(det_metrics["data_source_note"])
        else:
            st.warning("Run `python scripts/train_detector.py` to generate detector metrics.")

    with col_c:
        st.markdown("##### Stage 4 · ML Pallet Classifier Benchmark")
        if clf_metrics:
            st.caption(
                f"**Selected Winner (5-Fold CV):** `{clf_metrics['selected_model']}` · "
                f"**Test Acc:** `{clf_metrics['test_accuracy']*100:.2f}%` · **Macro F1:** `{clf_metrics['test_f1_macro']:.4f}`"
            )
            comp_df = pd.DataFrame(clf_metrics["comparison"])
            cv_chart = style_chart(
                alt.Chart(comp_df)
                .mark_bar(cornerRadiusEnd=6, size=38)
                .encode(
                    x=alt.X("model_name:N", title="Model"),
                    y=alt.Y("cv_f1_mean:Q", scale=alt.Scale(domain=[0.90, 1.0]), title="5-Fold CV Macro F1"),
                    color=alt.condition(
                        alt.datum.model_name == clf_metrics["selected_model"],
                        alt.value("#E98300"),
                        alt.value("#94A3B8"),
                    ),
                    tooltip=["model_name", "cv_f1_mean", "cv_f1_std", "test_accuracy", "test_f1_macro"],
                )
                .properties(height=220)
            )
            st.altair_chart(cv_chart, width="stretch")

            classes = clf_metrics["classes"]
            cm_rows = []
            for r_i, actual in enumerate(classes):
                for c_i, pred in enumerate(classes):
                    cm_rows.append({"Actual": actual, "Predicted": pred, "Count": clf_metrics["confusion_matrix"][r_i][c_i]})
            cm_df = pd.DataFrame(cm_rows)
            hm = (
                alt.Chart(cm_df)
                .mark_rect()
                .encode(
                    x=alt.X("Predicted:N", sort=classes),
                    y=alt.Y("Actual:N", sort=classes),
                    color=alt.Color("Count:Q", scale=alt.Scale(scheme="oranges"), legend=None),
                    tooltip=["Actual", "Predicted", "Count"],
                )
                .properties(height=185)
            )
            txt = hm.mark_text(fontWeight="bold", fontSize=14).encode(
                text="Count:Q",
                color=alt.condition(alt.datum.Count > 15, alt.value("white"), alt.value("#0F1E33")),
            )
            st.altair_chart(style_chart(hm + txt), width="stretch")

            fi_df = pd.DataFrame(clf_metrics.get("feature_importances", [])).head(10)
            if not fi_df.empty:
                st.markdown("###### Top 10 Feature Importances")
                fi_chart = style_chart(
                    alt.Chart(fi_df)
                    .mark_bar(cornerRadiusEnd=5, color="#0F1E33")
                    .encode(x="importance:Q", y=alt.Y("feature:N", sort="-x", title=None))
                    .properties(height=220)
                )
                st.altair_chart(fi_chart, width="stretch")
        else:
            st.warning("Run `python scripts/train_classifier.py` to generate classifier metrics.")

# ===========================================================================
# TAB 5: PROGRAMS & CALIBRATION
# ===========================================================================
with tab_programs:
    st.markdown(
        '<div class="section-box"><div class="section-title">Primary Pallet Wrapping Profiles (Proposal Slide 3)</div>'
        '<div class="section-desc">Standardized machine parameters aligned to ISO/GMA guidelines and 150–300% pre-stretch elongation physics.</div></div>',
        unsafe_allow_html=True,
    )

    p_cols = st.columns(3)
    headers = {
        "SMALL": ("#059669", "LIGHT-DUTY"),
        "MEDIUM": ("#E98300", "STANDARD-DUTY"),
        "LARGE": ("#0F1E33", "HEAVY-DUTY"),
    }
    for col, key in zip(p_cols, ("SMALL", "MEDIUM", "LARGE")):
        p = programs_cfg["programs"][key]
        hdr_bg, tier = headers[key]
        with col:
            st.markdown(
                f"""
                <div class="prog-card">
                  <div class="prog-card-top" style="background:{hdr_bg};">
                    <div>
                      <div style="font-size:0.70rem;font-weight:700;opacity:0.9;letter-spacing:0.08em;">PROGRAM {p['program_id']} · {p['code']}</div>
                      <div style="font-size:1.25rem;font-weight:800;margin-top:2px;">{key} Pallet</div>
                    </div>
                    <span class="pill-navy">{tier}</span>
                  </div>
                  <div class="prog-card-body">
                    <div class="prog-row"><span class="prog-k">Est. Height</span><span class="prog-v">{p['height_band_m'][0]:.2f}–{p['height_band_m'][1]:.2f} m</span></div>
                    <div class="prog-row"><span class="prog-k">Typical Load</span><span class="prog-v">{p['load_band_label']}</span></div>
                    <div class="prog-row"><span class="prog-k">Film Gauge</span><span class="prog-v">{p['film_gauge_ga']} ({p['film_thickness_um']} μm)</span></div>
                    <div class="prog-row"><span class="prog-k">Tension Level</span><span class="prog-v">{p['tension_level']} ({p['tension_pct']}%)</span></div>
                    <div class="prog-row"><span class="prog-k">Pre-Stretch</span><span class="prog-v">{p['pre_stretch_pct']}%</span></div>
                    <div class="prog-row"><span class="prog-k">Wraps (B / M / T)</span><span class="prog-v">{p['bottom_wraps']} / {p['middle_wraps']} / {p['top_wraps']}</span></div>
                    <div class="prog-row"><span class="prog-k">Turntable Speed</span><span class="prog-v">{p['turntable_rpm']} RPM</span></div>
                    <div class="prog-row"><span class="prog-k">Deck-Lock Roping</span><span class="prog-v">{'Enabled' if p['roping_enabled'] else 'Off'}</span></div>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    cal_l, cal_r = st.columns(2)
    with cal_l:
        st.markdown("##### ISO 6780 Global Pallet Footprints (Slide 2)")
        iso_rows = [{"Code": k, "Standard": v["label"], "Width (mm)": v["width_mm"], "Depth (mm)": v["depth_mm"], "Max Load (kg)": v["max_dynamic_load_kg"]} for k, v in iso_map.items()]
        st.dataframe(pd.DataFrame(iso_rows), hide_index=True, width="stretch")

        st.markdown("##### Pixel-to-Meter Calibration Helper")
        c_iso = st.selectbox("Reference Deck", list(iso_map.keys()), format_func=lambda k: iso_map[k]["label"], key="cal_iso")
        deck_px = st.number_input("Measured Deck Width in Image (px)", min_value=50, max_value=1920, value=234)
        cal_ppm = deck_px / (iso_map[c_iso]["width_mm"] / 1000.0)
        st.success(f"Computed Scale Factor: **{cal_ppm:.2f} px/m** (use in Sidebar override or `config/settings.yaml`)")

    with cal_r:
        st.markdown("##### Interactive Containment Physics Calculator")
        st.caption("Core physics: `Containment Force = Wrap Force × Film Layers` (Proposal Slide 2)")
        wrap_f = st.slider("Wrap Force (N)", 20, 140, 68)
        layers = st.slider("Effective Film Layers", 1, 8, 3)
        pre_s = st.slider("Machine Pre-Stretch (%)", 150, 300, 225, step=5)
        cont_kgf = (wrap_f * layers) / 9.80665 * 0.55
        yield_mult = 1.0 + pre_s / 100.0
        kpi_card("Estimated Containment Force", f"{cont_kgf:.2f} kgf", f"Film Elongation Yield: {yield_mult:.2f}× length per roll")
        kpi_card(
            "Recommended Program Band",
            "Light (SMALL)" if cont_kgf < 8 else ("Standard (MEDIUM)" if cont_kgf < 14 else "Heavy (LARGE)"),
            "Aligned with Lantech / Signode containment engineering",
            variant="navy",
        )

# ===========================================================================
# TAB 6: ARCHITECTURE & DOCS
# ===========================================================================
with tab_arch:
    st.markdown(
        '<div class="section-box"><div class="section-title">System Architecture, Roadmap &amp; Production Deployment Guide</div>'
        '<div class="section-desc">End-to-end mapping from the TE Connectivity × NMIT proposal PDF to implemented production modules.</div></div>',
        unsafe_allow_html=True,
    )

    arch_html = """
    <table class="arch-table">
      <thead>
        <tr>
          <th style="width:12%;">Layer</th>
          <th style="width:26%;">Proposal Module</th>
          <th style="width:28%;">Implemented File(s)</th>
          <th style="width:34%;">Technology Stack</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td><span class="layer-tag">Layer 1</span></td>
          <td><b>Acquisition</b><br><span style="color:#475569;font-size:0.80rem;">Webcam / Upload / RTSP</span></td>
          <td><span class="file-chip">app.py</span> <span class="file-chip">api/main.py</span></td>
          <td>Streamlit Camera Input, File Upload, FastAPI Multipart</td>
        </tr>
        <tr>
          <td><span class="layer-tag">Layer 2</span></td>
          <td><b>Pre-Processing &amp; Quality Gate</b><br><span style="color:#475569;font-size:0.80rem;">Lighting, blur &amp; noise guard</span></td>
          <td><span class="file-chip">src/preprocessor.py</span></td>
          <td>OpenCV Bilateral Denoise, LAB/CLAHE, Canny Edges, Laplacian Blur Gate</td>
        </tr>
        <tr>
          <td><span class="layer-tag">Layer 3</span></td>
          <td><b>YOLO Detection &amp; Validation Gate</b><br><span style="color:#475569;font-size:0.80rem;">Closed-loop PALLET DETECTED?</span></td>
          <td><span class="file-chip">src/yolo_model.py</span> <span class="file-chip">src/detector.py</span></td>
          <td><code>PalletGridYOLO</code> (PyTorch / ONNX) + Ultralytics YOLOv8/v11 Adapter</td>
        </tr>
        <tr>
          <td><span class="layer-tag">Layer 4</span></td>
          <td><b>Dimension Est. &amp; ML Classifier</b><br><span style="color:#475569;font-size:0.80rem;">ISO calibration + S/M/L model</span></td>
          <td><span class="file-chip">src/features.py</span> <span class="file-chip">src/classifier.py</span></td>
          <td>15 OpenCV/ISO Features + 5-Fold CV Best <code>scikit-learn</code> Pipeline</td>
        </tr>
        <tr>
          <td><span class="layer-tag">Layer 5</span></td>
          <td><b>Rule &amp; Physics Decision Engine</b><br><span style="color:#475569;font-size:0.80rem;">Overhang &amp; stability rules</span></td>
          <td><span class="file-chip">src/decision_engine.py</span></td>
          <td>Containment Force Physics, Safety Modifiers, Film Mass/Cost Estimation</td>
        </tr>
        <tr>
          <td><span class="layer-tag">Layer 6</span></td>
          <td><b>UI, PLC Export &amp; Audit Store</b><br><span style="color:#475569;font-size:0.80rem;">Modbus TCP + telemetry</span></td>
          <td><span class="file-chip">app.py</span> <span class="file-chip">src/plc_interface.py</span> <span class="file-chip">src/database.py</span></td>
          <td>Streamlit (TE Theme), Modbus Holding Registers, JSON Export, SQLite</td>
        </tr>
      </tbody>
    </table>
    """
    st.markdown(arch_html, unsafe_allow_html=True)

    st.markdown("##### Upgrading from Prototype to Physical TE Connectivity Floor")
    st.code(
        """# 1. Install optional Ultralytics YOLO package
pip install -r requirements-yolo.txt

# 2. Annotate real TE Connectivity overhead/station camera photos in YOLO format
#    Place in data/yolo_dataset/images/{train,val,test} & labels/{train,val,test}

# 3. Fine-tune YOLOv8n / YOLO11n on your real pallet images
python scripts/train_yolo_ultralytics.py --model yolov8n.pt --epochs 60 --imgsz 640

# 4. Restart the dashboard — models/yolo_pallet_best.pt is auto-selected!
streamlit run app.py

# 5. Start the IIoT REST API for PLC / SCADA / MES integration:
uvicorn api.main:app --host 0.0.0.0 --port 8000""",
        language="bash",
    )

    st.markdown(
        """
        <div class="credits-banner">
          <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:1rem;">
            <div>
              <div style="font-size:0.72rem;color:#FDBA74 !important;font-weight:800;letter-spacing:0.10em;">PRESENTED TO TE CONNECTIVITY</div>
              <div style="font-size:1.2rem;font-weight:800;margin-top:3px;">AI-Driven Pallet Wrapping Station · NMIT × TE Connectivity</div>
              <div style="font-size:0.85rem;color:#DBEAFE !important;margin-top:3px;">
                Team: Vedant · Akash · Akshita Sanvi · Sumit Sharma · Vivek Kashyap
              </div>
            </div>
            <div style="text-align:right;font-size:0.82rem;color:#DBEAFE !important;">
              <div><b>Dept. of Computer Science &amp; Engineering</b></div>
              <div>Nitte Meenakshi Institute of Technology</div>
              <div style="color:#FDBA74 !important;font-weight:700;margin-top:2px;">9 Phases · 22 Dec 2026 – 10 May 2027 (140 Days)</div>
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
