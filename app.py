"""
RailForecast v4 — Rainbow Line Dispatch Console (ToQger Light Edition)
----------------------------------------------------------------------
Streamlit dashboard untuk prediksi & evaluasi kepadatan penumpang kereta api
level rute (interval 6 jam) dengan tema terang/putih bersih + aksen Ressha Sentai ToQger.

Kompatibel dengan artefak hasil `train.py` di folder:
- models/  (*.pkl, *.joblib, *.keras, *.h5, meta.json, evaluation*.csv/json)
- data/    (*.csv agregasi & EDA, termasuk agg_demand.csv)
- assets/  (*.png grafik evaluasi)

Fitur adaptif:
- Auto-discovery seluruh model (RF, HGB, FNN, FNN-TL × skenario augmentasi)
- Toleran terhadap variasi nama file & kunci meta.json antar versi train.py
- Tidak pernah crash jika TensorFlow belum terinstal atau file opsional belum ada
- Tombol "Muat Ulang Artefak" di sidebar setelah re-training
"""

from __future__ import annotations

import html
import json
import math
import pickle
import re
from datetime import date, datetime, time as dt_time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

try:
    import tensorflow as tf
    HAS_TF = True
except Exception:
    tf = None
    HAS_TF = False


# ==============================================================================
# 1. TOQGER / RAINBOW LINE DESIGN SYSTEM (LIGHT / WHITE EDITION)
# ==============================================================================

TOQ = {
    "red": "#E60012",     # ToQ 1gou
    "blue": "#0068B7",    # ToQ 2gou
    "yellow": "#F5C518",  # ToQ 3gou
    "green": "#009E49",   # ToQ 4gou
    "pink": "#E84D9A",    # ToQ 5gou
    "orange": "#F37021",  # ToQ 6gou
    "violet": "#7B2CBF",  # ToQ 7gou
}

RAINBOW_SEQ = [
    TOQ["red"],
    TOQ["blue"],
    TOQ["yellow"],
    TOQ["green"],
    TOQ["pink"],
    TOQ["orange"],
    TOQ["violet"],
]

CLASS_COLOR_MAP = {
    "Low": TOQ["green"],
    "Medium": TOQ["yellow"],
    "High": TOQ["red"],
    "Rendah": TOQ["green"],
    "Sedang": TOQ["yellow"],
    "Tinggi": TOQ["red"],
}

CLASS_TEXT_COLOR = {
    "Low": "#FFFFFF",
    "Medium": "#111827",
    "High": "#FFFFFF",
    "Rendah": "#FFFFFF",
    "Sedang": "#111827",
    "Tinggi": "#FFFFFF",
}

RESSHA_LINES = [
    ("01", "RED", TOQ["red"], "Input & Features"),
    ("02", "BLU", TOQ["blue"], "Data Pipeline"),
    ("03", "YLW", TOQ["yellow"], "Class Thresholds"),
    ("04", "GRN", TOQ["green"], "Tree Models"),
    ("05", "PNK", TOQ["pink"], "Deep Learning"),
    ("06", "ORG", TOQ["orange"], "Augmentation"),
    ("07", "VLT", TOQ["violet"], "F1 Calibration"),
]

RAW_COLUMNS = [
    "Booking_ID",
    "Date",
    "Month",
    "Week",
    "Time",
    "Ticket_Type",
    "Booking_Mode",
    "From_Station",
    "To_Station",
    "Passengers",
    "Total_Fare",
    "Payment_Type",
    "Railway_Line",
    "City",
]

DEFAULT_CLASS_NAMES = ["Low", "Medium", "High"]

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"
ASSETS_DIR = BASE_DIR / "assets"


def inject_css() -> None:
    st.markdown(
        """
        <style>
        :root {
            --bg-app: #F4F6FB;
            --bg-card: #FFFFFF;
            --bg-soft: #F8FAFC;
            --text-main: #15192B;
            --text-muted: #52607A;
            --border-soft: #E2E8F0;
            --border-mid: #CBD5E1;
            --accent-primary: #E60012;

            --toq-red: #E60012;
            --toq-blue: #0068B7;
            --toq-yellow: #F5C518;
            --toq-green: #009E49;
            --toq-pink: #E84D9A;
            --toq-orange: #F37021;
            --toq-violet: #7B2CBF;
        }

        /* Latar utama & header */
        .stApp {
            background-color: var(--bg-app);
            color: var(--text-main);
        }
        [data-testid="stHeader"] {
            background-color: rgba(244, 246, 251, 0.92);
            backdrop-filter: blur(8px);
        }
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
        }

        /* Sidebar putih bersih */
        [data-testid="stSidebar"] {
            background-color: var(--bg-card);
            border-right: 1px solid var(--border-soft);
        }
        [data-testid="stSidebar"] > div:first-child {
            background-color: var(--bg-card);
        }
        [data-testid="stSidebar"] p,
        [data-testid="stSidebar"] li,
        [data-testid="stSidebar"] label,
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {
            color: var(--text-main);
        }

        /* Strip pelangi ToQger */
        .rainbow-bar {
            width: 100%;
            height: 5px;
            border-radius: 999px;
            margin-bottom: 0.9rem;
            background: linear-gradient(
                90deg,
                #E60012 0%,
                #E60012 14.28%,
                #0068B7 14.28%,
                #0068B7 28.56%,
                #F5C518 28.56%,
                #F5C518 42.84%,
                #009E49 42.84%,
                #009E49 57.12%,
                #E84D9A 57.12%,
                #E84D9A 71.40%,
                #F37021 71.40%,
                #F37021 85.68%,
                #7B2CBF 85.68%,
                #7B2CBF 100%
            );
        }

        /* Sidebar Ressha Line rows */
        .ressha-row {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.5rem;
            padding: 0.42rem 0.65rem;
            margin-bottom: 0.32rem;
            background: var(--bg-soft);
            border: 1px solid var(--border-soft);
            border-radius: 10px;
            font-size: 0.82rem;
        }
        .ressha-pill {
            display: inline-block;
            min-width: 26px;
            text-align: center;
            padding: 0.1rem 0.38rem;
            margin-right: 0.45rem;
            border-radius: 6px;
            font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
            font-size: 0.72rem;
            font-weight: 800;
            letter-spacing: 0.04em;
        }

        /* Hero Board (Versi Putih Bersih) */
        .hero-board {
            background: var(--bg-card);
            border: 1px solid var(--border-soft);
            border-radius: 18px;
            padding: 1.25rem 1.45rem 1.35rem 1.45rem;
            margin-bottom: 1.25rem;
            box-shadow: 0 6px 20px rgba(21, 25, 43, 0.05);
        }
        .hero-top {
            display: flex;
            align-items: flex-start;
            justify-content: space-between;
            gap: 1rem;
            flex-wrap: wrap;
        }
        .hero-kicker {
            font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.14em;
            color: var(--toq-blue);
            margin-bottom: 0.25rem;
        }
        .hero-title {
            font-size: 1.55rem !important;
            font-weight: 800 !important;
            color: var(--text-main) !important;
            margin: 0 !important;
            padding: 0 !important;
            line-height: 1.2 !important;
            letter-spacing: -0.01em;
        }
        .hero-sub {
            color: var(--text-muted);
            font-size: 0.9rem;
            margin: 0.4rem 0 0 0;
            max-width: 780px;
            line-height: 1.5;
        }

        /* Badge status online/warning */
        .status-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            padding: 0.36rem 0.85rem;
            border-radius: 999px;
            background: #ECFDF5;
            border: 1px solid #A7F3D0;
            color: #047857;
            font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
            font-size: 0.74rem;
            font-weight: 800;
            letter-spacing: 0.06em;
            white-space: nowrap;
        }
        .status-pill.warn {
            background: #FFFBEB;
            border-color: #FDE68A;
            color: #B45309;
        }
        .status-dot {
            width: 8px;
            height: 8px;
            border-radius: 50%;
            background: #009E49;
            display: inline-block;
        }
        .status-dot.warn {
            background: #D97706;
        }

        /* Grid ringkasan departure board */
        .dep-grid {
            display: grid;
            grid-template-columns: repeat(6, minmax(0, 1fr));
            gap: 0.75rem;
            margin-top: 1.15rem;
        }
        @media (max-width: 1180px) {
            .dep-grid {
                grid-template-columns: repeat(3, minmax(0, 1fr));
            }
        }
        @media (max-width: 640px) {
            .dep-grid {
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }
        }
        .dep-cell {
            background: var(--bg-soft);
            border: 1px solid var(--border-soft);
            border-top: 3px solid var(--accent, var(--toq-red));
            border-radius: 12px;
            padding: 0.7rem 0.85rem;
        }
        .dep-label {
            font-size: 0.72rem;
            font-weight: 600;
            color: var(--text-muted);
            text-transform: uppercase;
            letter-spacing: 0.04em;
            margin-bottom: 0.22rem;
        }
        .dep-val {
            font-size: 1.08rem;
            font-weight: 800;
            color: var(--text-main);
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }
        .dep-val.compact {
            font-size: 0.88rem;
            line-height: 1.25;
            white-space: normal;
            overflow: visible;
            text-overflow: unset;
            word-break: break-word;
        }

        /* Kartu KPI (Batch & Analytics) */
        .kpi-card {
            background: var(--bg-card);
            border: 1px solid var(--border-soft);
            border-left: 4px solid var(--accent, var(--toq-blue));
            border-radius: 12px;
            padding: 0.9rem 1rem;
            margin-bottom: 0.85rem;
            box-shadow: 0 2px 10px rgba(21, 25, 43, 0.04);
        }
        .kpi-lbl {
            font-size: 0.76rem;
            font-weight: 700;
            color: var(--text-muted);
            text-transform: uppercase;
            letter-spacing: 0.04em;
        }
        .kpi-num {
            font-size: 1.55rem;
            font-weight: 800;
            color: var(--text-main);
            line-height: 1.25;
            margin: 0.18rem 0;
        }
        .kpi-note {
            font-size: 0.76rem;
            color: #64748B;
        }

        /* Kartu tiket Rainbow Pass (Putih Bersih) */
        .ticket-wrap {
            background: var(--bg-card);
            border: 1px solid var(--border-soft);
            border-radius: 16px;
            overflow: hidden;
            margin-bottom: 0.75rem;
            box-shadow: 0 4px 16px rgba(21, 25, 43, 0.05);
        }
        .ticket-head {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.75rem;
            flex-wrap: wrap;
            padding: 0.7rem 1.1rem;
            background: var(--bg-soft);
            border-bottom: 1px dashed var(--border-mid);
        }
        .ticket-brand {
            font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
            font-size: 0.8rem;
            font-weight: 800;
            letter-spacing: 0.08em;
            color: var(--text-main);
        }
        .demand-badge {
            padding: 0.25rem 0.75rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 800;
            letter-spacing: 0.04em;
        }
        .ticket-body {
            padding: 1rem 1.15rem 1.1rem 1.15rem;
        }
        .ticket-route {
            display: flex;
            align-items: center;
            gap: 0.7rem;
            flex-wrap: wrap;
            font-size: 1.28rem;
            font-weight: 800;
            color: var(--text-main);
            margin-bottom: 0.9rem;
        }
        .ticket-meta {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 0.75rem 1rem;
            font-size: 0.78rem;
            color: var(--text-muted);
        }
        @media (max-width: 760px) {
            .ticket-meta {
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }
        }
        .ticket-meta strong {
            display: block;
            font-size: 0.88rem;
            font-weight: 700;
            color: var(--text-main);
            margin-top: 0.12rem;
        }

        /* Metric bawaan Streamlit */
        [data-testid="stMetric"] {
            background-color: var(--bg-card);
            border: 1px solid var(--border-soft);
            border-radius: 12px;
            padding: 16px 18px;
            box-shadow: 0 2px 8px rgba(21, 25, 43, 0.04);
        }
        [data-testid="stMetricLabel"] p {
            color: var(--text-muted) !important;
            font-weight: 600;
        }
        [data-testid="stMetricValue"] {
            color: var(--text-main) !important;
        }

        /* Container form (Prediksi Satuan) */
        [data-testid="stForm"] {
            background-color: var(--bg-card);
            border: 1px solid var(--border-soft);
            border-radius: 14px;
            padding: 1.25rem;
            box-shadow: 0 2px 10px rgba(21, 25, 43, 0.04);
        }

        /* Tabs responsif */
        .stTabs [data-baseweb="tab-list"] {
            gap: 8px;
            background-color: var(--bg-card);
            padding: 6px;
            border-radius: 12px;
            border: 1px solid var(--border-soft);
            box-shadow: 0 2px 8px rgba(21, 25, 43, 0.03);
        }
        .stTabs [data-baseweb="tab"] {
            color: var(--text-muted);
            font-weight: 600;
            border-radius: 8px;
            padding: 8px 16px;
            background-color: transparent;
        }
        .stTabs [aria-selected="true"] {
            background-color: rgba(230, 0, 18, 0.09) !important;
            color: var(--accent-primary) !important;
        }
        .stTabs [data-baseweb="tab-highlight"] {
            background-color: var(--accent-primary) !important;
        }

        /* Tombol sekunder (putih bersih dengan border) */
        .stButton > button,
        [data-testid="stDownloadButton"] > button {
            background-color: var(--bg-card);
            color: var(--text-main);
            border: 1px solid var(--border-mid);
            border-radius: 10px;
            font-weight: 600;
            padding: 0.48rem 1.1rem;
            transition: all 0.15s ease;
        }
        .stButton > button:hover,
        [data-testid="stDownloadButton"] > button:hover {
            background-color: var(--bg-soft);
            border-color: var(--accent-primary);
            color: var(--accent-primary);
        }

        /* Tombol primary (merah ToQ 1 dengan teks putih) */
        .stButton > button[kind="primary"],
        [data-testid="stDownloadButton"] > button[kind="primary"],
        [data-testid="stFormSubmitButton"] > button,
        button[data-testid="baseButton-primary"],
        button[data-testid="stBaseButton-primary"],
        button[data-testid="stBaseButton-primaryFormSubmit"] {
            background-color: var(--accent-primary) !important;
            color: #FFFFFF !important;
            border: 1px solid var(--accent-primary) !important;
            border-radius: 10px;
            font-weight: 700;
        }
        .stButton > button[kind="primary"] *,
        [data-testid="stDownloadButton"] > button[kind="primary"] *,
        [data-testid="stFormSubmitButton"] > button *,
        button[data-testid="baseButton-primary"] *,
        button[data-testid="stBaseButton-primary"] *,
        button[data-testid="stBaseButton-primaryFormSubmit"] * {
            color: #FFFFFF !important;
        }
        .stButton > button[kind="primary"]:hover,
        [data-testid="stDownloadButton"] > button[kind="primary"]:hover,
        [data-testid="stFormSubmitButton"] > button:hover,
        button[data-testid="baseButton-primary"]:hover,
        button[data-testid="stBaseButton-primary"]:hover,
        button[data-testid="stBaseButton-primaryFormSubmit"]:hover {
            background-color: #C80010 !important;
            border-color: #C80010 !important;
            color: #FFFFFF !important;
        }

        /* Expander & file uploader */
        [data-testid="stExpander"] {
            background-color: var(--bg-card);
            border: 1px solid var(--border-soft);
            border-radius: 12px;
        }
        [data-testid="stFileUploaderDropzone"] {
            background-color: var(--bg-card);
            border: 1.5px dashed var(--border-mid);
            border-radius: 12px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_signal_svg(predicted_class: str) -> str:
    """SVG lampu sinyal kereta vertikal 3-lensa (Hijau=Low, Kuning=Medium, Merah=High) dalam kartu putih."""
    norm = str(predicted_class).strip().lower()
    is_high = norm in ("high", "tinggi", "2")
    is_med = norm in ("medium", "sedang", "1")
    is_low = norm in ("low", "rendah", "0")

    r_fill = TOQ["red"] if is_high else "#4A2A30"
    y_fill = TOQ["yellow"] if is_med else "#4B4323"
    g_fill = TOQ["green"] if is_low else "#204032"

    r_glow = 'filter="url(#glowR)"' if is_high else 'opacity="0.55"'
    y_glow = 'filter="url(#glowY)"' if is_med else 'opacity="0.55"'
    g_glow = 'filter="url(#glowG)"' if is_low else 'opacity="0.55"'

    label = "HIGH" if is_high else ("MEDIUM" if is_med else "LOW")
    label_color = TOQ["red"] if is_high else ("#B45309" if is_med else TOQ["green"])
    badge_bg = "#FEF2F2" if is_high else ("#FFFBEB" if is_med else "#ECFDF5")
    badge_border = "#FECACA" if is_high else ("#FDE68A" if is_med else "#A7F3D0")

    return f"""
    <div style="display:flex;flex-direction:column;align-items:center;justify-content:center;
                background:#FFFFFF;border:1px solid #E2E8F0;border-radius:16px;padding:1rem 0.7rem;
                box-shadow:0 4px 16px rgba(21,25,43,0.05);">
      <svg width="86" height="196" viewBox="0 0 86 196" xmlns="http://www.w3.org/2000/svg">
        <defs>
          <filter id="glowR" x="-50%" y="-50%" width="200%" height="200%">
            <feGaussianBlur stdDeviation="4" result="b"/><feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge>
          </filter>
          <filter id="glowY" x="-50%" y="-50%" width="200%" height="200%">
            <feGaussianBlur stdDeviation="4" result="b"/><feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge>
          </filter>
          <filter id="glowG" x="-50%" y="-50%" width="200%" height="200%">
            <feGaussianBlur stdDeviation="4" result="b"/><feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge>
          </filter>
        </defs>
        <rect x="37" y="160" width="12" height="32" rx="3" fill="#94A3B8"/>
        <rect x="13" y="8" width="60" height="156" rx="28" fill="#1E293B" stroke="#CBD5E1" stroke-width="2.5"/>
        <circle cx="43" cy="40" r="18" fill="#0F172A" stroke="#334155" stroke-width="2"/>
        <circle cx="43" cy="86" r="18" fill="#0F172A" stroke="#334155" stroke-width="2"/>
        <circle cx="43" cy="132" r="18" fill="#0F172A" stroke="#334155" stroke-width="2"/>
        <circle cx="43" cy="40" r="14" fill="{r_fill}" {r_glow}/>
        <circle cx="43" cy="86" r="14" fill="{y_fill}" {y_glow}/>
        <circle cx="43" cy="132" r="14" fill="{g_fill}" {g_glow}/>
      </svg>
      <div style="font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:0.75rem;font-weight:800;
                  letter-spacing:0.08em;color:{label_color};background:{badge_bg};border:1px solid {badge_border};
                  padding:0.2rem 0.65rem;border-radius:999px;margin-top:0.3rem;">
        SIGNAL: {label}
      </div>
    </div>
    """


def render_rainbow_pass_html(
    from_station: str,
    to_station: str,
    railway_line: str,
    city: str,
    travel_date: date,
    slot_label: str,
    passengers: int,
    total_fare: float,
    ticket_type: str,
    booking_mode: str,
    payment_type: str,
    pred_class: str,
    confidence: float,
    model_name: str,
    calibrated: bool,
) -> str:
    badge_bg = CLASS_COLOR_MAP.get(pred_class, TOQ["blue"])
    badge_fg = CLASS_TEXT_COLOR.get(pred_class, "#FFFFFF")
    pass_code = f"RBL-{travel_date.strftime('%y%m%d')}-{abs(hash((from_station, to_station, slot_label, passengers))) % 9000 + 1000}"
    cal_tag = "CAL-F1" if calibrated else "RAW-PROB"

    return f"""
    <div class="ticket-wrap">
      <div class="rainbow-bar" style="margin:0;border-radius:0;height:6px;"></div>
      <div class="ticket-head">
        <span class="ticket-brand">🎫 RAINBOW PASS • {pass_code}</span>
        <span class="demand-badge" style="background:{badge_bg};color:{badge_fg};">
          {pred_class} • {confidence * 100:.1f}%
        </span>
      </div>
      <div class="ticket-body">
        <div class="ticket-route">
          <span>{from_station}</span>
          <span style="color:{TOQ['red']};font-weight:900;">━━▶</span>
          <span>{to_station}</span>
        </div>
        <div class="ticket-meta">
          <div>Lini / Kota<strong>{railway_line} ({city})</strong></div>
          <div>Jadwal / Slot 6 Jam<strong>{travel_date.strftime('%d %b %Y')} • {slot_label}</strong></div>
          <div>Penumpang / Tarif<strong>{passengers:,} pax • {total_fare:,.0f}</strong></div>
          <div>Tiket / Booking / Bayar<strong>{ticket_type} • {booking_mode} • {payment_type}</strong></div>
          <div>Model Aktif<strong>{model_name}</strong></div>
          <div>Mode Probabilitas<strong>{cal_tag}</strong></div>
        </div>
      </div>
    </div>
    """


def plotly_light_layout(fig: go.Figure, title: str = "", height: int = 360) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        title=dict(text=title, font=dict(size=15, color="#15192B")) if title else None,
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(color="#15192B", size=12),
        height=height,
        margin=dict(l=20, r=20, t=48 if title else 24, b=24),
        xaxis=dict(gridcolor="#E8EDF5", linecolor="#CBD5E1", zerolinecolor="#CBD5E1", tickfont=dict(color="#334155")),
        yaxis=dict(gridcolor="#E8EDF5", linecolor="#CBD5E1", zerolinecolor="#CBD5E1", tickfont=dict(color="#334155")),
        legend=dict(bgcolor="rgba(255,255,255,0.9)", bordercolor="#E2E8F0", borderwidth=0, font=dict(color="#15192B")),
        hoverlabel=dict(bgcolor="#FFFFFF", bordercolor="#CBD5E1", font=dict(color="#15192B")),
    )
    return fig


# ==============================================================================
# 2. ADAPTIVE ARTIFACT DISCOVERY & LOADING
# ==============================================================================

SKIP_PKL_KEYWORDS = (
    "scaler",
    "encoder",
    "preprocessor",
    "imputer",
    "vectorizer",
    "pca",
    "calib",
    "autoencoder",
    "dae_encoder",
    "threshold",
    "meta",
)

SKIP_KERAS_KEYWORDS = (
    "autoencoder",
    "dae_",
    "pretrain",
    "encoder",
)


def humanize_model_name(stem: str) -> str:
    clean = stem.replace("_", " ").replace("-", " ")
    replacements = {
        "rf": "RF",
        "hgb": "HGB",
        "fnn": "FNN",
        "smote": "SMOTE",
        "jitter": "Jitter",
        "base": "Baseline",
        "baseline": "Baseline",
        "orig": "Original",
        "raw": "Original",
        "tl": "TL",
    }
    words = clean.split()
    out = " ".join(replacements.get(w.lower(), w.title()) for w in words)
    out = re.sub(r"\bFNN TL\b", "FNN-TL", out)
    out = re.sub(r"\bFnntl\b", "FNN-TL", out, flags=re.IGNORECASE)
    return out


def infer_family_and_scenario(stem: str) -> Tuple[str, str]:
    s = stem.lower()
    if "fnn_tl" in s or "fnn-tl" in s or "fnntl" in s or "transfer" in s or "tl_" in s or s.endswith("_tl"):
        fam = "FNN-TL"
    elif "fnn" in s or "mlp" in s or "nn" in s:
        fam = "FNN"
    elif "hgb" in s or "hist" in s:
        fam = "HGB"
    elif "rf" in s or "forest" in s:
        fam = "RF"
    else:
        fam = "Other"

    if "smote" in s and "jitter" in s:
        scen = "SMOTE + Jitter"
    elif "jitter" in s:
        scen = "Jitter 2x"
    elif "smote" in s:
        scen = "SMOTE"
    elif "base" in s or "orig" in s or "none" in s or "raw" in s:
        scen = "Baseline"
    else:
        scen = "Default"
    return fam, scen


def safe_load_pickle(path: Path) -> Any:
    try:
        return joblib.load(path)
    except Exception as e_joblib:
        try:
            with open(path, "rb") as f:
                return pickle.load(f)
        except Exception as e_pickle:
            raise RuntimeError(
                f"joblib gagal: {type(e_joblib).__name__}: {e_joblib} "
                f"| pickle gagal: {type(e_pickle).__name__}: {e_pickle}"
            ) from e_joblib


@st.cache_data(show_spinner=False)
def load_meta() -> Dict[str, Any]:
    for p in (MODELS_DIR / "meta.json", BASE_DIR / "meta.json"):
        if p.exists():
            try:
                with open(p, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, dict):
                    return data
            except Exception as e:
                st.warning(f"Gagal membaca `{p.name}`: {e}")
    return {}


@st.cache_data(show_spinner=False)
def load_best_model_info() -> Dict[str, Any]:
    for p in (MODELS_DIR / "best_model_info.json", BASE_DIR / "best_model_info.json"):
        if p.exists():
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
            except Exception as e:
                st.warning(f"Gagal membaca `{p.name}`: {e}")
    return {}


@st.cache_data(show_spinner=False)
def discover_artifacts() -> Dict[str, Any]:
    model_files: List[Dict[str, Any]] = []
    scaler_files: List[Path] = []
    eval_files: List[Path] = []

    if MODELS_DIR.exists():
        for p in sorted(MODELS_DIR.iterdir()):
            if not p.is_file():
                continue
            low = p.name.lower()
            if p.suffix.lower() in (".pkl", ".joblib"):
                if any(k in low for k in ("eval", "metric", "result", "compar")):
                    continue
                if any(k in low for k in SKIP_PKL_KEYWORDS):
                    if "scaler" in low or "preprocessor" in low or "imputer" in low:
                        scaler_files.append(p)
                    continue
                fam, scen = infer_family_and_scenario(p.stem)
                model_files.append({
                    "id": p.name,
                    "label": humanize_model_name(p.stem),
                    "path": str(p),
                    "ext": p.suffix.lower(),
                    "family": fam,
                    "scenario": scen,
                })
            elif p.suffix.lower() in (".keras", ".h5"):
                if any(k in low for k in SKIP_KERAS_KEYWORDS):
                    continue
                fam, scen = infer_family_and_scenario(p.stem)
                model_files.append({
                    "id": p.name,
                    "label": humanize_model_name(p.stem),
                    "path": str(p),
                    "ext": p.suffix.lower(),
                    "family": fam,
                    "scenario": scen,
                })
            elif p.suffix.lower() in (".csv", ".json") and p.name != "meta.json":
                if any(k in low for k in ("eval", "metric", "result", "compar", "leaderboard", "report", "score")):
                    eval_files.append(p)

    data_csvs = sorted(DATA_DIR.glob("*.csv")) if DATA_DIR.exists() else []
    for p in data_csvs:
        if any(k in p.name.lower() for k in ("eval", "metric", "model_compar", "leaderboard")):
            eval_files.append(p)

    asset_pngs = sorted(ASSETS_DIR.glob("*.png")) if ASSETS_DIR.exists() else []
    if not asset_pngs and ASSETS_DIR.exists():
        asset_pngs = sorted(ASSETS_DIR.glob("*.jpg")) + sorted(ASSETS_DIR.glob("*.jpeg"))

    return {
        "models": model_files,
        "scalers": [str(p) for p in scaler_files],
        "eval_files": [str(p) for p in dict.fromkeys(eval_files)],
        "data_csvs": [str(p) for p in data_csvs],
        "assets": [str(p) for p in asset_pngs],
    }


@st.cache_resource(show_spinner=False)
def load_scaler_bundle(scaler_paths: Tuple[str, ...]) -> Optional[Any]:
    ordered = sorted(
        scaler_paths,
        key=lambda x: (0 if "scaler" in Path(x).name.lower() else 1, x),
    )
    for sp in ordered:
        try:
            obj = safe_load_pickle(Path(sp))
            if hasattr(obj, "transform"):
                return obj
        except Exception:
            continue
    return None


@st.cache_resource(show_spinner=False)
def load_single_model(model_path_str: str) -> Tuple[Optional[Any], str]:
    p = Path(model_path_str)
    if p.suffix.lower() in (".keras", ".h5"):
        if not HAS_TF:
            return None, "TensorFlow belum terinstal di environment ini."
        try:
            m = tf.keras.models.load_model(str(p), compile=False)
            return m, ""
        except Exception as e:
            return None, f"Gagal load model Keras `{p.name}`: {e}"
    try:
        m = safe_load_pickle(p)
        return m, ""
    except Exception as e:
        return None, f"Gagal load model `{p.name}`: {e}"


@st.cache_data(show_spinner=False)
def load_csv_cached(path_str: str) -> pd.DataFrame:
    return pd.read_csv(path_str)


@st.cache_data(show_spinner=False)
def load_eval_table(eval_paths: Tuple[str, ...], meta_json: str) -> pd.DataFrame:
    for ep in eval_paths:
        p = Path(ep)
        if p.suffix.lower() == ".csv":
            try:
                df = pd.read_csv(p)
                if len(df) > 0:
                    return df
            except Exception:
                continue
        elif p.suffix.lower() == ".json":
            try:
                raw = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(raw, list) and raw and isinstance(raw[0], dict):
                    return pd.DataFrame(raw)
                if isinstance(raw, dict):
                    rows = []
                    for k, v in raw.items():
                        if isinstance(v, dict):
                            row = {"Model": k}
                            row.update(v)
                            rows.append(row)
                    if rows:
                        return pd.DataFrame(rows)
            except Exception:
                continue

    try:
        meta = json.loads(meta_json)
    except Exception:
        meta = {}
    for key in ("evaluation", "results", "metrics", "models", "leaderboard", "scores"):
        val = meta.get(key)
        if isinstance(val, list) and val and isinstance(val[0], dict):
            return pd.DataFrame(val)
        if isinstance(val, dict):
            rows = []
            for k, v in val.items():
                if isinstance(v, dict):
                    row = {"Model": k}
                    row.update(v)
                    rows.append(row)
            if rows:
                return pd.DataFrame(rows)
    return pd.DataFrame()


# ==============================================================================
# 3. FEATURE ENGINEERING, ROUTE PROFILES & MACRO-F1 CALIBRATION HELPERS
# ==============================================================================

def get_class_names(meta: Dict[str, Any]) -> List[str]:
    names = meta.get("class_names") or meta.get("classes") or DEFAULT_CLASS_NAMES
    if isinstance(names, dict):
        try:
            return [str(names[k]) for k in sorted(names.keys(), key=lambda x: int(x))]
        except Exception:
            return [str(v) for v in names.values()]
    if isinstance(names, list) and names:
        return [str(x) for x in names]
    return DEFAULT_CLASS_NAMES


def get_calibration_vector(meta: Dict[str, Any], model_id: str, n_classes: int) -> Tuple[Optional[np.ndarray], float]:
    temp = 1.0
    stem = Path(model_id).stem if model_id else ""

    for key in ("calibration", "macro_f1_calibration", "calibrators", "model_calibration"):
        obj = meta.get(key)
        if isinstance(obj, dict):
            sub = obj.get(model_id) or obj.get(stem) or obj.get("best") or obj
            if isinstance(sub, dict):
                if "temperature" in sub:
                    try:
                        temp = float(sub["temperature"])
                    except Exception:
                        pass
                for wk in ("multipliers", "class_weights", "weights", "scales", "bias_weights", "coeffs"):
                    w = sub.get(wk)
                    if isinstance(w, list) and len(w) == n_classes:
                        return np.array(w, dtype=float), temp
            elif isinstance(sub, list) and len(sub) == n_classes:
                return np.array(sub, dtype=float), temp

    for wk in ("calibration_multipliers", "class_multipliers", "f1_weights", "calib_weights", "best_multipliers"):
        w = meta.get(wk)
        if isinstance(w, list) and len(w) == n_classes:
            return np.array(w, dtype=float), temp
        if isinstance(w, dict):
            sub = w.get(model_id) or w.get(stem)
            if isinstance(sub, list) and len(sub) == n_classes:
                return np.array(sub, dtype=float), temp

    if "temperature" in meta:
        try:
            temp = float(meta["temperature"])
        except Exception:
            pass
    return None, temp


OHE_PREFIX_MAP = (
    ("From_Station_", "From_Station"),
    ("To_Station_", "To_Station"),
    ("Railway_Line_", "Railway_Line"),
    ("Ticket_Type_", "Ticket_Type"),
    ("Booking_Mode_", "Booking_Mode"),
    ("Payment_Type_", "Payment_Type"),
    ("City_", "City"),
    ("From_", "From_Station"),
    ("To_", "To_Station"),
    ("Line_", "Railway_Line"),
)


def _norm_token(val: Any) -> str:
    return re.sub(r"[\s_\-]+", "_", str(val).strip().lower())


def _split_route_key(raw_key: str) -> Optional[Tuple[Optional[str], str, str]]:
    """Pecah key route_profiles menjadi (railway_line | None, from_station, to_station)."""
    s = str(raw_key).strip()
    # Cek pemisah multi-karakter '||' lebih dulu agar tidak rusak oleh '|'.
    for sep in ("||", "->", "→", "::", "__", " - ", "|"):
        if sep in s:
            parts = [p.strip() for p in s.split(sep)]
            if len(parts) == 3 and all(parts):
                return parts[0], parts[1], parts[2]
            if len(parts) == 2 and all(parts):
                return None, parts[0], parts[1]
    return None


def build_route_lookup(
    meta: Dict[str, Any],
) -> Tuple[Dict[str, Dict[str, float]], Dict[str, Dict[str, float]], Dict[str, float]]:
    """Kembalikan (exact_3part, fallback_2part, global_profile)."""
    raw = meta.get("route_profiles")
    exact_3: Dict[str, Dict[str, float]] = {}
    agg_2: Dict[str, List[Dict[str, float]]] = {}

    if isinstance(raw, list):
        for rec in raw:
            if not isinstance(rec, dict):
                continue
            ln = str(rec.get("Railway_Line") or rec.get("railway_line") or rec.get("line") or "").strip()
            fs = str(rec.get("From_Station") or rec.get("from_station") or rec.get("from") or "").strip()
            ts = str(rec.get("To_Station") or rec.get("to_station") or rec.get("to") or "").strip()
            vals = {k: float(v) for k, v in rec.items() if isinstance(v, (int, float, np.number))}
            if fs and ts and vals:
                if ln:
                    exact_3[f"{ln}||{fs}||{ts}"] = vals
                agg_2.setdefault(f"{fs}||{ts}", []).append(vals)
    elif isinstance(raw, dict):
        for k, v in raw.items():
            if not isinstance(v, dict):
                continue
            parsed = _split_route_key(k)
            if parsed is None:
                continue
            ln, fs, ts = parsed
            vals = {sk: float(sv) for sk, sv in v.items() if isinstance(sv, (int, float, np.number))}
            if not vals:
                continue
            if ln:
                exact_3[f"{ln}||{fs}||{ts}"] = vals
            agg_2.setdefault(f"{fs}||{ts}", []).append(vals)

    fallback_2: Dict[str, Dict[str, float]] = {}
    for k2, rows in agg_2.items():
        all_keys = {rk for r in rows for rk in r.keys()}
        fallback_2[k2] = {
            rk: float(np.mean([r[rk] for r in rows if rk in r and np.isfinite(r[rk])]))
            for rk in all_keys
        }

    # Utamakan global_profile_fallback resmi dari meta.json v4.
    global_prof: Dict[str, float] = {}
    raw_global = meta.get("global_profile_fallback") or meta.get("global_route_profile")
    if isinstance(raw_global, dict):
        global_prof = {
            k: float(v) for k, v in raw_global.items() if isinstance(v, (int, float, np.number))
        }
    if not global_prof:
        source_rows = list(exact_3.values()) or list(fallback_2.values())
        all_keys = {rk for r in source_rows for rk in r.keys()}
        for rk in all_keys:
            vals = [r[rk] for r in source_rows if rk in r and np.isfinite(r[rk])]
            if vals:
                global_prof[rk] = float(np.median(vals))

    return exact_3, fallback_2, global_prof


def parse_route_profiles(meta: Dict[str, Any]) -> Dict[str, Dict[str, float]]:
    """Wrapper kompatibel untuk dict route_profiles yang sudah dinormalisasi."""
    exact_3, fallback_2, _ = build_route_lookup(meta)
    return exact_3 if exact_3 else fallback_2


def extract_known_categories(meta: Dict[str, Any], data_csvs: List[str]) -> Dict[str, List[str]]:
    from_s, to_s, lines, cities = set(), set(), set(), set()
    tickets, modes, payments = set(), set(), set()

    # 1. Baca langsung dari field resmi meta.json v4 bila tersedia
    for mk, bucket in (
        ("cities", cities),
        ("railway_lines", lines),
        ("from_stations", from_s),
        ("to_stations", to_s),
    ):
        vals = meta.get(mk)
        if isinstance(vals, list):
            bucket.update(str(x).strip() for x in vals if str(x).strip())

    # 2. Baca dari station_catalog bila tersedia
    catalog = meta.get("station_catalog")
    if isinstance(catalog, dict):
        for city_name, line_map in catalog.items():
            cities.add(str(city_name).strip())
            if isinstance(line_map, dict):
                for ln, info in line_map.items():
                    lines.add(str(ln).strip())
                    if isinstance(info, dict):
                        for pair in info.get("pairs") or []:
                            if isinstance(pair, (list, tuple)) and len(pair) == 2:
                                from_s.add(str(pair[0]).strip())
                                to_s.add(str(pair[1]).strip())

    # 3. Parse route_profiles dengan pemisah 3-bagian / 2-bagian yang benar
    for rk in parse_route_profiles(meta).keys():
        parsed = _split_route_key(rk)
        if parsed is None:
            continue
        ln, fs, ts = parsed
        if ln:
            lines.add(ln)
        from_s.add(fs)
        to_s.add(ts)

    # 4. Lengkapi dari prefix fitur meta.json (prefix panjang dicek lebih dulu)
    col_to_bucket = {
        "Railway_Line": lines,
        "Ticket_Type": tickets,
        "Booking_Mode": modes,
        "Payment_Type": payments,
        "City": cities,
        "From_Station": from_s,
        "To_Station": to_s,
    }
    for f in meta.get("features") or meta.get("feature_names") or []:
        fs = str(f)
        for prefix, src_col in OHE_PREFIX_MAP:
            if fs.startswith(prefix):
                val = fs[len(prefix):].strip()
                if val:
                    col_to_bucket[src_col].add(val)
                break

    # 5. Lengkapi kategori transaksi (Ticket/Booking/Payment, dsb.) dari CSV di data/
    for cp in data_csvs:
        try:
            df_head = pd.read_csv(cp, nrows=2000)
            for col, bucket in col_to_bucket.items():
                if col in df_head.columns:
                    bucket.update(str(x).strip() for x in df_head[col].dropna().unique()[:200] if str(x).strip())
        except Exception:
            continue

    return {
        "From_Station": sorted(from_s) or ["Central", "North", "South", "East", "West"],
        "To_Station": sorted(to_s) or ["East", "Central", "North", "South", "West"],
        "Railway_Line": sorted(lines) or ["Line A", "Line B", "Line C", "Express"],
        "City": sorted(cities) or ["Mumbai", "Pune"],
        "Ticket_Type": sorted(tickets) or ["Single", "Return", "Monthly"],
        "Booking_Mode": sorted(modes) or ["Paperless", "Counter", "App"],
        "Payment_Type": sorted(payments) or ["UPI", "Cash", "Wallet", "Credit", "Debit"],
    }


DEFAULT_BLOCK_LABELS: Dict[int, str] = {
    0: "00:00 – 05:59 (Dini Hari)",
    1: "06:00 – 11:59 (Pagi)",
    2: "12:00 – 17:59 (Siang–Sore)",
    3: "18:00 – 23:59 (Malam)",
}


def get_block_labels(meta: Optional[Dict[str, Any]] = None) -> Dict[int, str]:
    labels = dict(DEFAULT_BLOCK_LABELS)
    raw = (meta or {}).get("block_labels")
    if isinstance(raw, dict):
        for k, v in raw.items():
            try:
                labels[int(k)] = str(v)
            except Exception:
                continue
    return labels


def time_bucket_6h(hour: int, meta: Optional[Dict[str, Any]] = None) -> Tuple[int, str]:
    block_hours = int((meta or {}).get("block_hours") or 6)
    b = int(hour) // max(1, block_hours)
    labels = get_block_labels(meta)
    return b, labels.get(b, f"Slot {b}")


def _is_scalar_value(v: Any) -> bool:
    return not isinstance(v, (list, dict, tuple, set, np.ndarray))


def _coerce_numeric_series(series: pd.Series) -> pd.Series:
    cleaned = series.map(lambda v: v if _is_scalar_value(v) else np.nan)
    return pd.to_numeric(cleaned, errors="coerce")


def _format_cell_for_display(v: Any) -> Any:
    if isinstance(v, np.ndarray):
        v = v.tolist()
    if isinstance(v, (list, dict, tuple, set)):
        try:
            return json.dumps(list(v) if isinstance(v, set) else v, ensure_ascii=False)
        except Exception:
            return str(v)
    return v


def prepare_eval_display(eval_df: pd.DataFrame) -> pd.DataFrame:
    disp = eval_df.copy()
    for col in disp.columns:
        if disp[col].dtype == object:
            has_nested = disp[col].map(lambda v: isinstance(v, (list, dict, tuple, set, np.ndarray))).any()
            if has_nested:
                disp[col] = disp[col].map(_format_cell_for_display)
    return disp


def _combine_model_aug_label(row: pd.Series, name_col: str, aug_col: Optional[str]) -> str:
    base = str(row.get(name_col, "")).strip()
    if aug_col is None:
        return base or "—"
    aug = str(row.get(aug_col, "")).strip()
    if not aug or aug.lower() in ("nan", "none"):
        return base or "—"
    if aug.lower().replace("_", " ") in base.lower().replace("_", " "):
        return base
    return f"{base} ({aug})" if base else aug


def _infer_family_from_eval_name(name: str) -> str:
    s = str(name).strip().lower()
    if "fnn-tl" in s or "fnn_tl" in s or "fnntl" in s or "transfer" in s or s.endswith("_tl"):
        return "FNN-TL"
    if "fnn" in s or "keras" in s or "mlp" in s:
        return "FNN"
    if "hgb" in s or "hist" in s:
        return "HGB"
    if "rf" in s or "forest" in s:
        return "RF"
    return "Other"


def _infer_scenario_from_eval_aug(aug: str) -> str:
    s = str(aug).strip().lower()
    if "smote" in s and "jitter" in s:
        return "SMOTE + Jitter"
    if "jitter" in s:
        return "Jitter 2x"
    if "smote" in s:
        return "SMOTE"
    if "base" in s or "orig" in s or "raw" in s or "none" in s:
        return "Baseline"
    return "Default"


def pick_eval_f1_col(eval_df: pd.DataFrame, prefer_val: bool = False) -> Optional[str]:
    if eval_df.empty:
        return None
    low_map = {c.lower(): c for c in eval_df.columns}
    ordered_exact = (
        ("val_macro_f1", "test_macro_f1") if prefer_val else ("test_macro_f1", "val_macro_f1")
    )
    for key in ordered_exact:
        if key in low_map and _coerce_numeric_series(eval_df[low_map[key]]).notna().any():
            return low_map[key]

    def _valid_f1_cols(exclude_train_raw: bool) -> List[str]:
        out = []
        for c in eval_df.columns:
            cl = c.lower()
            if "f1" not in cl or "mult" in cl or "per_class" in cl:
                continue
            if exclude_train_raw and (cl.startswith("train") or cl.startswith("raw_")):
                continue
            if _coerce_numeric_series(eval_df[c]).notna().any():
                out.append(c)
        return out

    cands = _valid_f1_cols(exclude_train_raw=True)
    if cands:
        macro_cands = [c for c in cands if "macro" in c.lower()]
        return macro_cands[0] if macro_cands else cands[0]
    fallback = _valid_f1_cols(exclude_train_raw=False)
    return fallback[0] if fallback else None


def pick_paired_acc_col(eval_df: pd.DataFrame, f1_col: Optional[str]) -> Optional[str]:
    if eval_df.empty:
        return None
    low_map = {c.lower(): c for c in eval_df.columns}
    fl = (f1_col or "").lower()
    if fl.startswith("test"):
        if "test_acc" in low_map and _coerce_numeric_series(eval_df[low_map["test_acc"]]).notna().any():
            return low_map["test_acc"]
        for c in eval_df.columns:
            cl = c.lower()
            if "test" in cl and "acc" in cl and not cl.startswith("raw_") and _coerce_numeric_series(eval_df[c]).notna().any():
                return c
    elif fl.startswith("val"):
        if "val_acc" in low_map and _coerce_numeric_series(eval_df[low_map["val_acc"]]).notna().any():
            return low_map["val_acc"]
        for c in eval_df.columns:
            cl = c.lower()
            if "val" in cl and "acc" in cl and not cl.startswith("raw_") and _coerce_numeric_series(eval_df[c]).notna().any():
                return c
    for c in eval_df.columns:
        cl = c.lower()
        if "acc" in cl and not cl.startswith("train") and not cl.startswith("raw_") and _coerce_numeric_series(eval_df[c]).notna().any():
            return c
    for c in eval_df.columns:
        if "acc" in c.lower() and _coerce_numeric_series(eval_df[c]).notna().any():
            return c
    return None


def pick_hero_metrics(
    eval_df: pd.DataFrame,
    meta: Dict[str, Any],
    best_info: Dict[str, Any],
) -> Dict[str, str]:
    best_model_label = "—"
    best_f1_str = "—"
    best_acc_str = "—"
    split_tag = ""
    val_best_note = ""

    if len(eval_df) > 0:
        name_col = next(
            (c for c in eval_df.columns if c.lower() in ("model", "name", "model_name", "label", "id")),
            eval_df.columns[0],
        )
        aug_col = next(
            (c for c in eval_df.columns if c.lower() in ("aug_key", "augmentation", "scenario")),
            None,
        )
        f1_col = pick_eval_f1_col(eval_df, prefer_val=False)
        acc_col = pick_paired_acc_col(eval_df, f1_col)
        if f1_col is not None:
            fl = f1_col.lower()
            if fl.startswith("test"):
                split_tag = "Test"
            elif fl.startswith("val"):
                split_tag = "Val"
            tmp_num = _coerce_numeric_series(eval_df[f1_col])
            if tmp_num.notna().any():
                idx = tmp_num.idxmax()
                best_model_label = _combine_model_aug_label(eval_df.loc[idx], name_col, aug_col)
                best_f1_str = f"{float(tmp_num.loc[idx]):.4f}"
                if acc_col is not None:
                    acc_val = _coerce_numeric_series(eval_df[acc_col]).loc[idx]
                    if pd.notna(acc_val):
                        av = float(acc_val)
                        best_acc_str = f"{av * 100:.2f}%" if av <= 1.0 else f"{av:.2f}%"

        val_f1_col = pick_eval_f1_col(eval_df, prefer_val=True)
        if val_f1_col is not None and val_f1_col != f1_col:
            v_num = _coerce_numeric_series(eval_df[val_f1_col])
            if v_num.notna().any():
                v_idx = v_num.idxmax()
                v_lbl = _combine_model_aug_label(eval_df.loc[v_idx], name_col, aug_col)
                if v_lbl != best_model_label:
                    val_best_note = f"{v_lbl} (Val F1 {float(v_num.loc[v_idx]):.4f})"
    elif best_info:
        b_name = str(best_info.get("best_model") or "").strip()
        b_aug = str(best_info.get("best_aug_key") or best_info.get("best_augmentation") or "").strip()
        if b_name:
            best_model_label = f"{b_name} ({b_aug})" if b_aug and b_aug.lower() not in b_name.lower() else b_name
        if best_info.get("test_macro_f1") is not None:
            split_tag = "Test"
            best_f1_str = f"{float(best_info['test_macro_f1']):.4f}"
            if best_info.get("test_acc") is not None:
                av = float(best_info["test_acc"])
                best_acc_str = f"{av * 100:.2f}%" if av <= 1.0 else f"{av:.2f}%"
        elif best_info.get("val_macro_f1") is not None:
            split_tag = "Val"
            best_f1_str = f"{float(best_info['val_macro_f1']):.4f}"
            if best_info.get("val_acc") is not None:
                av = float(best_info["val_acc"])
                best_acc_str = f"{av * 100:.2f}%" if av <= 1.0 else f"{av:.2f}%"

    raw_sum = meta.get("raw_summary") or {}
    total_rows = (
        meta.get("raw_rows")
        or raw_sum.get("rows")
        or raw_sum.get("n_rows")
        or raw_sum.get("total_rows")
        or "—"
    )
    total_rows_str = f"{int(total_rows):,}" if isinstance(total_rows, (int, float)) else str(total_rows)

    return {
        "best_model_label": best_model_label,
        "best_f1_str": best_f1_str,
        "best_acc_str": best_acc_str,
        "split_tag": split_tag,
        "val_best_note": val_best_note,
        "total_rows_str": total_rows_str,
    }


def resolve_default_model_idx(
    model_catalog: List[Dict[str, Any]],
    best_info: Dict[str, Any],
    eval_df: pd.DataFrame,
    meta: Dict[str, Any],
) -> Tuple[int, str]:
    if not model_catalog:
        return 0, ""

    # 1. Prioritas utama: best_model_file dari best_model_info.json
    best_file = str(best_info.get("best_model_file") or "").strip()
    if best_file:
        bf_low = best_file.lower()
        bf_stem = Path(best_file).stem.lower()
        for i, m in enumerate(model_catalog):
            if m["id"].lower() == bf_low or Path(m["id"]).stem.lower() == bf_stem:
                return i, "best_model_info.json"

    # 2. Prioritas kedua: baris terbaik eval_df berdasarkan val_macro_f1
    if len(eval_df) > 0:
        val_f1_col = pick_eval_f1_col(eval_df, prefer_val=True)
        name_col = next(
            (c for c in eval_df.columns if c.lower() in ("model", "name", "model_name", "label", "id")),
            eval_df.columns[0],
        )
        aug_col = next(
            (c for c in eval_df.columns if c.lower() in ("aug_key", "augmentation", "scenario")),
            None,
        )
        if val_f1_col is not None:
            v_num = _coerce_numeric_series(eval_df[val_f1_col])
            if v_num.notna().any():
                tmp = pd.DataFrame({"score": v_num})
                if "val_logloss" in eval_df.columns:
                    tmp["ll"] = _coerce_numeric_series(eval_df["val_logloss"]).fillna(np.inf)
                    best_idx = tmp.dropna(subset=["score"]).sort_values(["score", "ll"], ascending=[False, True]).index[0]
                else:
                    best_idx = v_num.idxmax()
                row = eval_df.loc[best_idx]
                target_fam = _infer_family_from_eval_name(str(row.get(name_col, "")))
                target_scen = _infer_scenario_from_eval_aug(str(row.get(aug_col, ""))) if aug_col else ""
                for i, m in enumerate(model_catalog):
                    if m["family"] == target_fam and (not target_scen or m["scenario"] == target_scen):
                        return i, f"{val_f1_col} ({float(v_num.loc[best_idx]):.4f})"
                for i, m in enumerate(model_catalog):
                    if m["family"] == target_fam:
                        return i, f"{val_f1_col} ({target_fam})"

    # 3. Prioritas ketiga: kecocokan multipliers meta["calibration"]["best"]
    cal = meta.get("calibration")
    if isinstance(cal, dict) and isinstance(cal.get("best"), dict):
        best_mult = cal["best"].get("multipliers")
        if best_mult is not None:
            matched_ids = [
                k for k, v in cal.items()
                if k != "best" and isinstance(v, dict) and v.get("multipliers") == best_mult
            ]
            for mid in matched_ids:
                mid_low = mid.lower()
                for i, m in enumerate(model_catalog):
                    if m["id"].lower() == mid_low:
                        return i, "meta.calibration.best"

    # 4. Fallback indeks pertama
    return 0, "default katalog"


def build_station_catalog_lookup(
    meta: Dict[str, Any],
    cats: Dict[str, List[str]],
) -> Dict[str, Dict[str, Dict[str, List[str]]]]:
    """Kembalikan struktur bertingkat {city: {railway_line: {from_station: [to_station, ...]}}}."""
    tree: Dict[str, Dict[str, Dict[str, set]]] = {}
    catalog = meta.get("station_catalog")
    if isinstance(catalog, dict):
        for city_name, line_map in catalog.items():
            c_str = str(city_name).strip()
            if not c_str or not isinstance(line_map, dict):
                continue
            for ln_name, info in line_map.items():
                l_str = str(ln_name).strip()
                if not l_str or not isinstance(info, dict):
                    continue
                for pair in info.get("pairs") or []:
                    if isinstance(pair, (list, tuple)) and len(pair) == 2:
                        fs, ts = str(pair[0]).strip(), str(pair[1]).strip()
                        if fs and ts:
                            tree.setdefault(c_str, {}).setdefault(l_str, {}).setdefault(fs, set()).add(ts)

    if not tree:
        fallback_city = cats["City"][0] if cats["City"] else "Mumbai"
        exact_3, _, _ = build_route_lookup(meta)
        for k3 in exact_3.keys():
            parts = k3.split("||")
            if len(parts) == 3:
                ln, fs, ts = parts
                tree.setdefault(fallback_city, {}).setdefault(ln, {}).setdefault(fs, set()).add(ts)

    if not tree:
        for c_str in cats["City"]:
            for l_str in cats["Railway_Line"]:
                for fs in cats["From_Station"]:
                    tos = [t for t in cats["To_Station"] if t != fs] or cats["To_Station"]
                    tree.setdefault(c_str, {}).setdefault(l_str, {}).setdefault(fs, set()).update(tos)

    return {
        c: {
            ln: {fs: sorted(tos) for fs, tos in sorted(from_map.items())}
            for ln, from_map in sorted(line_map.items())
        }
        for c, line_map in sorted(tree.items())
    }


def get_valid_route_samples(
    catalog_lookup: Dict[str, Dict[str, Dict[str, List[str]]]],
    cats: Dict[str, List[str]],
) -> Tuple[Dict[str, str], Dict[str, str]]:
    flat: List[Dict[str, str]] = []
    for city, lines_d in catalog_lookup.items():
        for ln, from_d in lines_d.items():
            for fs, tos in from_d.items():
                for ts in tos:
                    flat.append({
                        "City": city,
                        "Railway_Line": ln,
                        "From_Station": fs,
                        "To_Station": ts,
                    })
    if not flat:
        f_city = cats["City"][0]
        f_line = cats["Railway_Line"][0]
        f_from = cats["From_Station"][0]
        f_to = cats["To_Station"][min(1, len(cats["To_Station"]) - 1)]
        row = {"City": f_city, "Railway_Line": f_line, "From_Station": f_from, "To_Station": f_to}
        return row, dict(row)
    return flat[0], flat[-1]


def _parse_hour(val: Any) -> int:
    if isinstance(val, (int, float, np.number)) and not np.isnan(val):
        return int(val) % 24
    s = str(val).strip()
    m = re.search(r"(\d{1,2})\s*:", s)
    if m:
        return int(m.group(1)) % 24
    try:
        dt = pd.to_datetime(s)
        return int(dt.hour)
    except Exception:
        return 8


def build_feature_dataframe(
    df_input: pd.DataFrame,
    meta: Dict[str, Any],
) -> Tuple[pd.DataFrame, List[str], Dict[str, int]]:
    df = df_input.copy()
    feature_cols = meta.get("features") or meta.get("feature_names") or []
    block_hours = int(meta.get("block_hours") or 6)
    n_blocks = int(meta.get("n_blocks") or max(1, 24 // block_hours))
    peak_hours = set(meta.get("peak_hours") or [7, 8, 9, 10, 17, 18, 19, 20])

    def _block_is_peak(b: int) -> float:
        if block_hours >= 24:
            return 0.0
        hrs = set(range(int(b) * block_hours, (int(b) + 1) * block_hours))
        overlap = len(hrs & peak_hours)
        return float(overlap >= 1 if block_hours == 1 else overlap >= 2)

    exact_3, fallback_2, global_prof = build_route_lookup(meta)
    exact_3_low = {k.lower(): v for k, v in exact_3.items()}
    fallback_2_low = {k.lower(): v for k, v in fallback_2.items()}

    if "Date" in df.columns:
        dt_s = pd.to_datetime(df["Date"], errors="coerce").fillna(pd.Timestamp("2026-01-01"))
    else:
        dt_s = pd.Series([pd.Timestamp("2026-01-01")] * len(df), index=df.index)

    hour_s = df["Time"].apply(_parse_hour) if "Time" in df.columns else pd.Series([8] * len(df), index=df.index)
    block_s = (hour_s // block_hours).astype(int)
    block_start_s = (block_s * block_hours).astype(float)
    month_s = pd.to_numeric(df["Month"], errors="coerce").fillna(dt_s.dt.month) if "Month" in df.columns else dt_s.dt.month
    week_s = pd.to_numeric(df["Week"], errors="coerce").fillna(dt_s.dt.isocalendar().week.astype(int)) if "Week" in df.columns else dt_s.dt.isocalendar().week.astype(int)
    day_s = dt_s.dt.day
    dow_s = dt_s.dt.dayofweek
    doy_s = dt_s.dt.dayofyear
    is_weekend = (dow_s >= 5).astype(float)
    is_peak_block = block_s.apply(_block_is_peak)
    is_rush = hour_s.isin(peak_hours).astype(float)

    pax_s = pd.to_numeric(df.get("Passengers", 1), errors="coerce").fillna(1.0).clip(lower=0.0)
    fare_s = pd.to_numeric(df.get("Total_Fare", 0.0), errors="coerce").fillna(0.0).clip(lower=0.0)
    fare_per_pax = fare_s / pax_s.replace(0, 1.0)

    eng = pd.DataFrame(index=df.index)
    # Kolom kalender & blok waktu (selaras persis dengan train.py & meta.json v4)
    eng["Year"] = dt_s.dt.year.astype(float)
    eng["Month"] = month_s.astype(float)
    eng["MonthNum"] = month_s.astype(float)
    eng["Day"] = day_s.astype(float)
    eng["DayOfMonth"] = day_s.astype(float)
    eng["DayOfWeek"] = dow_s.astype(float)
    eng["Day_of_Week"] = dow_s.astype(float)
    eng["Weekday"] = dow_s.astype(float)
    eng["DayOfYear"] = doy_s.astype(float)
    eng["Week"] = week_s.astype(float)
    eng["WeekOfYear"] = week_s.astype(float)
    eng["Quarter"] = dt_s.dt.quarter.astype(float)
    eng["Hour"] = hour_s.astype(float)
    eng["Time_Block"] = block_s.astype(float)
    eng["Time_Bucket"] = block_s.astype(float)
    eng["Bucket_6h"] = block_s.astype(float)
    eng["Slot_6h"] = block_s.astype(float)
    eng["Block_Start_Hour"] = block_start_s
    eng["Is_Weekend"] = is_weekend
    eng["IsWeekend"] = is_weekend
    eng["Is_Peak_Block"] = is_peak_block
    eng["Is_Rush"] = is_rush
    eng["Is_Peak"] = is_rush

    # Fitur transaksi / agregasi (jika suatu model memakainya)
    eng["Passengers"] = pax_s
    eng["Total_Passengers"] = pax_s
    eng["Total_Fare"] = fare_s
    eng["Fare_Per_Passenger"] = fare_per_pax
    eng["Fare_per_Pax"] = fare_per_pax
    eng["Avg_Fare"] = fare_per_pax
    eng["Log_Fare"] = np.log1p(fare_s)
    eng["Log_Passengers"] = np.log1p(pax_s)
    eng["Tx_Count"] = 1.0

    # Fitur siklis (selaras nama TitleCase & lowercase)
    eng["Block_Sin"] = np.sin(2 * math.pi * block_s / max(1, n_blocks))
    eng["Block_Cos"] = np.cos(2 * math.pi * block_s / max(1, n_blocks))
    eng["Bucket_sin"] = eng["Block_Sin"]
    eng["Bucket_cos"] = eng["Block_Cos"]
    eng["Hour_sin"] = np.sin(2 * math.pi * hour_s / 24.0)
    eng["Hour_cos"] = np.cos(2 * math.pi * hour_s / 24.0)
    eng["Month_Sin"] = np.sin(2 * math.pi * month_s / 12.0)
    eng["Month_Cos"] = np.cos(2 * math.pi * month_s / 12.0)
    eng["Dow_Sin"] = np.sin(2 * math.pi * dow_s / 7.0)
    eng["Dow_Cos"] = np.cos(2 * math.pi * dow_s / 7.0)
    eng["Week_sin"] = np.sin(2 * math.pi * week_s / 52.0)
    eng["Week_cos"] = np.cos(2 * math.pi * week_s / 52.0)
    eng["DayOfYear_sin"] = np.sin(2 * math.pi * doy_s / 365.0)
    eng["DayOfYear_cos"] = np.cos(2 * math.pi * doy_s / 365.0)

    # Lookup route_profiles: prioritas 3-bagian (Line||From||To) -> 2-bagian (From||To) -> global
    route_stats = {"exact_3": 0, "fallback_2": 0, "global": 0}
    prof_cols = sorted(set(meta.get("profile_columns") or []) | set(global_prof.keys()))
    if prof_cols and "From_Station" in df.columns and "To_Station" in df.columns:
        lines_col = df["Railway_Line"].astype(str).str.strip().tolist() if "Railway_Line" in df.columns else [""] * len(df)
        from_col = df["From_Station"].astype(str).str.strip().tolist()
        to_col = df["To_Station"].astype(str).str.strip().tolist()

        matched_rows: List[Dict[str, float]] = []
        for ln, fs, ts in zip(lines_col, from_col, to_col):
            k3 = f"{ln}||{fs}||{ts}"
            k2 = f"{fs}||{ts}"
            if ln and k3 in exact_3:
                matched_rows.append(exact_3[k3])
                route_stats["exact_3"] += 1
            elif ln and k3.lower() in exact_3_low:
                matched_rows.append(exact_3_low[k3.lower()])
                route_stats["exact_3"] += 1
            elif k2 in fallback_2:
                matched_rows.append(fallback_2[k2])
                route_stats["fallback_2"] += 1
            elif k2.lower() in fallback_2_low:
                matched_rows.append(fallback_2_low[k2.lower()])
                route_stats["fallback_2"] += 1
            else:
                matched_rows.append(global_prof)
                route_stats["global"] += 1

        for pkey in prof_cols:
            default_v = global_prof.get(pkey, 0.0)
            eng[pkey] = [r.get(pkey, default_v) for r in matched_rows]

    # Kolom numerik asli lain di CSV input
    for col in df.columns:
        if col not in eng.columns:
            num = pd.to_numeric(df[col], errors="coerce")
            if num.notna().any():
                eng[col] = num.fillna(0.0)

    if not feature_cols:
        return eng.select_dtypes(include=[np.number]).fillna(0.0), [], route_stats

    # Cache normalisasi kolom kategorikal untuk matching One-Hot (Line_*, From_*, To_*, City_*, dll.)
    norm_cat_series: Dict[str, pd.Series] = {}
    for base_col in ("From_Station", "To_Station", "Railway_Line", "City", "Ticket_Type", "Booking_Mode", "Payment_Type"):
        if base_col in df.columns:
            norm_cat_series[base_col] = df[base_col].astype(str).map(_norm_token)

    missing_features: List[str] = []
    aligned: Dict[str, np.ndarray] = {}
    eng_lower = {k.lower(): k for k in eng.columns}

    for fc in feature_cols:
        if fc in eng.columns:
            aligned[fc] = pd.to_numeric(eng[fc], errors="coerce").fillna(0.0).to_numpy(dtype=float)
            continue
        if fc.lower() in eng_lower:
            src = eng_lower[fc.lower()]
            aligned[fc] = pd.to_numeric(eng[src], errors="coerce").fillna(0.0).to_numpy(dtype=float)
            continue

        matched_ohe = False
        for prefix, base_col in OHE_PREFIX_MAP:
            if fc.startswith(prefix) and base_col in norm_cat_series:
                target_tok = _norm_token(fc[len(prefix):])
                aligned[fc] = (norm_cat_series[base_col] == target_tok).astype(float).to_numpy()
                matched_ohe = True
                break
        if matched_ohe:
            continue

        if fc.startswith("route_") and fc[len("route_"):].lower() in eng_lower:
            src = eng_lower[fc[len("route_"):].lower()]
            aligned[fc] = pd.to_numeric(eng[src], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        else:
            aligned[fc] = np.zeros(len(df), dtype=float)
            missing_features.append(fc)

    return pd.DataFrame(aligned, index=df.index), missing_features, route_stats


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits, axis=1, keepdims=True)
    e = np.exp(z)
    return e / np.clip(np.sum(e, axis=1, keepdims=True), 1e-12, None)


def predict_probabilities(
    model: Any,
    model_info: Dict[str, Any],
    X_df: pd.DataFrame,
    scaler: Optional[Any],
    meta: Dict[str, Any],
    apply_calibration: bool = True,
) -> Tuple[np.ndarray, bool, str]:
    X_mat = X_df.to_numpy(dtype=np.float32)
    n_classes = len(get_class_names(meta))
    is_keras = model_info.get("ext") in (".keras", ".h5")
    note = ""

    is_pipeline = hasattr(model, "named_steps")
    X_in = X_mat
    if scaler is not None and not is_pipeline:
        n_exp = getattr(scaler, "n_features_in_", None)
        sc_names = getattr(scaler, "feature_names_in_", None)
        cont_idx = meta.get("continuous_indices") or meta.get("cont_idx")
        cont_cols = (
            meta.get("continuous_cols")
            or meta.get("continuous_features")
            or meta.get("scaled_cols")
            or meta.get("num_cols")
        )
        try:
            if sc_names is not None and all(c in X_df.columns for c in sc_names):
                idx_list = [X_df.columns.get_loc(c) for c in sc_names]
                X_tmp = X_mat.copy()
                X_tmp[:, idx_list] = scaler.transform(X_tmp[:, idx_list])
                X_in = X_tmp
            elif n_exp is None or n_exp == X_mat.shape[1]:
                X_in = scaler.transform(X_mat)
            elif isinstance(cont_idx, list) and len(cont_idx) == n_exp:
                X_tmp = X_mat.copy()
                X_tmp[:, cont_idx] = scaler.transform(X_tmp[:, cont_idx])
                X_in = X_tmp
            elif isinstance(cont_cols, list) and len(cont_cols) == n_exp and all(c in X_df.columns for c in cont_cols):
                idx_list = [X_df.columns.get_loc(c) for c in cont_cols]
                X_tmp = X_mat.copy()
                X_tmp[:, idx_list] = scaler.transform(X_tmp[:, idx_list])
                X_in = X_tmp
            else:
                note = f"Scaler dilewati: ekspektasi {n_exp} fitur vs input {X_mat.shape[1]}."
        except Exception as e:
            note = f"Scaler dilewati ({e})."

    if not is_keras and hasattr(model, "n_features_in_"):
        exp_f = int(model.n_features_in_)
        if X_in.shape[1] != exp_f:
            if X_in.shape[1] > exp_f:
                X_in = X_in[:, :exp_f]
                note = f"Dimensi fitur dipotong {X_mat.shape[1]} → {exp_f} (cek keselarasan meta.json)."
            else:
                pad = np.zeros((X_in.shape[0], exp_f - X_in.shape[1]), dtype=np.float32)
                X_in = np.hstack([X_in, pad])
                note = f"Dimensi fitur di-pad {X_mat.shape[1]} → {exp_f} (cek keselarasan meta.json)."

    if is_keras:
        in_shape = model.input_shape
        if isinstance(in_shape, tuple) and len(in_shape) == 2 and in_shape[1] is not None:
            exp_f = int(in_shape[1])
            if X_in.shape[1] != exp_f:
                if X_in.shape[1] > exp_f:
                    X_in = X_in[:, :exp_f]
                    note = f"Input Keras dipotong {X_mat.shape[1]} → {exp_f}."
                else:
                    pad = np.zeros((X_in.shape[0], exp_f - X_in.shape[1]), dtype=np.float32)
                    X_in = np.hstack([X_in, pad])
                    note = f"Input Keras di-pad {X_mat.shape[1]} → {exp_f}."
        raw_out = np.asarray(model.predict(X_in, verbose=0), dtype=float)
        if raw_out.ndim == 1:
            raw_out = raw_out.reshape(-1, 1)
        row_sums = raw_out.sum(axis=1)
        if not np.allclose(row_sums, 1.0, atol=0.05) or (raw_out < 0).any():
            probs = _softmax(raw_out)
        else:
            probs = raw_out
    else:
        if hasattr(model, "predict_proba"):
            probs = np.asarray(model.predict_proba(X_in), dtype=float)
        else:
            preds = np.asarray(model.predict(X_in), dtype=int)
            probs = np.zeros((len(preds), n_classes), dtype=float)
            for i, c in enumerate(preds):
                if 0 <= c < n_classes:
                    probs[i, c] = 1.0

    applied_cal = False
    if apply_calibration:
        mult, temp = get_calibration_vector(meta, model_info.get("id", ""), probs.shape[1])
        if temp != 1.0 and temp > 0:
            log_p = np.log(np.clip(probs, 1e-12, 1.0)) / temp
            probs = _softmax(log_p)
            applied_cal = True
        if mult is not None:
            probs = probs * mult.reshape(1, -1)
            probs = probs / np.clip(probs.sum(axis=1, keepdims=True), 1e-12, None)
            applied_cal = True

    return probs, applied_cal, note


def operational_recommendation(pred_class: str) -> Tuple[str, str]:
    norm = str(pred_class).lower()
    if norm in ("high", "tinggi"):
        return (
            "Siaga Puncak (Express Dispatch)",
            "Pertimbangkan penambahan rangkaian cadangan, pembukaan loket/gate tambahan, dan penempatan petugas peron untuk mengurai antrean.",
        )
    if norm in ("medium", "sedang"):
        return (
            "Operasi Normal-Padat",
            "Pertahankan headway standar dengan pemantauan arus naik-turun real-time serta kesiapan staf cadangan bila mendekati jam sibuk.",
        )
    return (
        "Operasi Efisien (Standar Rendah)",
        "Kapasitas standar sudah mencukupi; cocok untuk penjadwalan pemeliharaan ringan atau efisiensi rotasi armada.",
    )


# ==============================================================================
# 4. MAIN APPLICATION
# ==============================================================================

def main() -> None:
    st.set_page_config(
        page_title="RailForecast v4 • Rainbow Line Dispatch Console",
        page_icon="🚆",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_css()

    meta = load_meta()
    best_info = load_best_model_info()
    artifacts = discover_artifacts()
    class_names = get_class_names(meta)
    model_catalog = artifacts["models"]
    scaler = load_scaler_bundle(tuple(artifacts["scalers"]))
    eval_df = load_eval_table(tuple(artifacts["eval_files"]), json.dumps(meta))

    hero_metrics = pick_hero_metrics(eval_df, meta, best_info)
    best_model_label = hero_metrics["best_model_label"]
    best_f1_str = hero_metrics["best_f1_str"]
    best_acc_str = hero_metrics["best_acc_str"]
    split_tag = hero_metrics["split_tag"]
    val_best_note = hero_metrics["val_best_note"]
    total_rows_str = hero_metrics["total_rows_str"]

    f1_card_label = f"Best Macro F1 ({split_tag})" if split_tag else "Best Macro F1"
    acc_card_label = f"Best Accuracy ({split_tag})" if split_tag else "Best Accuracy"
    model_card_label = f"Best Model ({split_tag})" if split_tag else "Best Model"

    n_features = len(meta.get("features") or meta.get("feature_names") or [])
    n_features_str = str(n_features) if n_features else "—"
    thresholds = meta.get("thresholds") or {}

    with st.sidebar:
        st.markdown('<div class="rainbow-bar"></div>', unsafe_allow_html=True)
        st.markdown(
            """
            <div style="text-align:center;margin-bottom:0.75rem;">
              <div style="font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:0.68rem;letter-spacing:0.15em;color:#E60012;font-weight:800;">
                RESSHA SENTAI • RAINBOW LINE
              </div>
              <div style="font-size:1.32rem;font-weight:800;color:#15192B;margin-top:0.1rem;">
                🚆 RailForecast v4
              </div>
              <div style="font-size:0.78rem;color:#64748B;">
                Dispatch Control Panel
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        for num, code, color, desc in RESSHA_LINES:
            fg = "#111827" if color == TOQ["yellow"] else "#FFFFFF"
            st.markdown(
                f"""
                <div class="ressha-row">
                  <span>
                    <span class="ressha-pill" style="background:{color};color:{fg};">{num}</span>
                    <strong style="color:#15192B;">{code}</strong>
                  </span>
                  <span style="color:#64748B;font-size:0.73rem;">{desc}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.divider()

        st.markdown("**🎯 Model Aktif**")
        selected_model_info: Optional[Dict[str, Any]] = None
        if model_catalog:
            options = [f"{m['label']}  [{m['ext'].lstrip('.')}]" for m in model_catalog]
            default_idx, default_reason = resolve_default_model_idx(model_catalog, best_info, eval_df, meta)
            chosen_opt = st.selectbox(
                "Pilih model terlatih dari `models/`:",
                options=options,
                index=default_idx,
                label_visibility="collapsed",
            )
            selected_idx = options.index(chosen_opt)
            selected_model_info = model_catalog[selected_idx]
            cap = f"File: `{selected_model_info['id']}` • {selected_model_info['family']} / {selected_model_info['scenario']}"
            if selected_idx == default_idx and default_reason:
                cap += f" • Default: {default_reason}"
            st.caption(cap)
        else:
            st.warning("Belum ada file model (`.pkl` / `.keras`) di folder `models/`.")

        apply_cal = st.toggle(
            "Gunakan Kalibrasi Macro F1",
            value=True,
            help="Mengaktifkan multiplier/temperature kalibrasi Macro F1 bila tersimpan di models/meta.json.",
        )

        st.divider()

        st.markdown("**📦 Status Artefak Lokal**")
        st.markdown(
            f"""
- Model (`models/`): **{len(model_catalog)}** file
- Metadata (`meta.json`): **{'✅ Siap' if meta else '⚠️ Kosong'}**
- Scaler: **{'✅ Siap' if scaler is not None else 'ℹ️ Internal/None'}**
- CSV Data (`data/`): **{len(artifacts['data_csvs'])}** file
- Grafik (`assets/`): **{len(artifacts['assets'])}** file
- TensorFlow: **{'✅ Aktif' if HAS_TF else '⚠️ Tidak ada'}**
            """
        )

        if st.button("🔄 Muat Ulang Artefak", use_container_width=True):
            st.cache_data.clear()
            st.cache_resource.clear()
            st.rerun()

    is_ready = bool(model_catalog)
    status_cls = "" if is_ready else "warn"
    status_txt = "DISPATCH ONLINE" if is_ready else "MENUNGGU MODEL"

    st.markdown(
        f"""
        <div class="hero-board">
          <div class="rainbow-bar"></div>
          <div class="hero-top">
            <div>
              <div class="hero-kicker">STATION DEPARTURE BOARD • ROUTE-LEVEL 6-HOUR FORECAST</div>
              <h1 class="hero-title">RAILFORECAST v4 — RAINBOW LINE DISPATCH CONSOLE</h1>
              <p class="hero-sub">
                Prediksi kelas kepadatan penumpang (Low / Medium / High) menggunakan fitur historis rute bebas leakage,
                model RF • HGB • FNN • FNN-TL (Denoising Autoencoder), dan kalibrasi Macro F1.
              </p>
            </div>
            <div class="status-pill {status_cls}">
              <span class="status-dot {status_cls}"></span>
              {status_txt}
            </div>
          </div>
          <div class="dep-grid">
            <div class="dep-cell" style="--accent:{TOQ['red']};">
              <div class="dep-label">Model Terdeteksi</div>
              <div class="dep-val">{len(model_catalog)} File</div>
            </div>
            <div class="dep-cell" style="--accent:{TOQ['blue']};">
              <div class="dep-label">Dimensi Fitur</div>
              <div class="dep-val">{n_features_str} Fitur</div>
            </div>
            <div class="dep-cell" style="--accent:{TOQ['yellow']};">
              <div class="dep-label">{html.escape(f1_card_label)}</div>
              <div class="dep-val">{html.escape(best_f1_str)}</div>
            </div>
            <div class="dep-cell" style="--accent:{TOQ['green']};">
              <div class="dep-label">{html.escape(acc_card_label)}</div>
              <div class="dep-val">{html.escape(best_acc_str)}</div>
            </div>
            <div class="dep-cell" style="--accent:{TOQ['pink']};">
              <div class="dep-label">Total Baris Raw</div>
              <div class="dep-val">{html.escape(total_rows_str)}</div>
            </div>
            <div class="dep-cell" style="--accent:{TOQ['violet']};">
              <div class="dep-label">{html.escape(model_card_label)}</div>
              <div class="dep-val compact">{html.escape(best_model_label)}</div>
            </div>
          </div>
          {f'<div style="margin-top:0.55rem;font-size:0.78rem;color:#475569;">Model seleksi validasi (default inferensi): <strong>{html.escape(val_best_note)}</strong></div>' if val_best_note else ''}
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not model_catalog:
        st.info(
            "Folder `models/` belum berisi file model terlatih. Pastikan kamu mengekstrak ZIP ini ke root proyek "
            "(sejajar dengan folder `models/`, `data/`, dan `assets/` hasil `train.py`), lalu klik **Muat Ulang Artefak**."
        )

    cats = extract_known_categories(meta, artifacts["data_csvs"])
    catalog_lookup = build_station_catalog_lookup(meta, cats)

    tab_single, tab_batch, tab_eval, tab_analytics = st.tabs([
        "🎫 Prediksi Satuan",
        "📦 Prediksi Massal",
        "📊 Perbandingan Evaluasi",
        "📈 Traffic Analytics",
    ])

    with tab_single:
        st.subheader("Simulasi Prediksi Kepadatan Rute (Satuan)")
        st.caption("Pilih rute secara berjenjang (`City → Railway Line → From → To`) agar selalu cocok dengan profil historis train-only, lalu lengkapi jadwal & tiket.")

        st.markdown("**📍 Rute & Lini (Filter Berjenjang)**")
        rc1, rc2, rc3, rc4 = st.columns(4)
        city_opts = list(catalog_lookup.keys()) or cats["City"]
        with rc1:
            city = st.selectbox("City", city_opts, index=0, key="single_city")
        line_map = catalog_lookup.get(city, {})
        line_opts = list(line_map.keys()) or cats["Railway_Line"]
        with rc2:
            railway_line = st.selectbox("Railway Line", line_opts, index=0, key="single_line")
        from_map = line_map.get(railway_line, {})
        from_opts = list(from_map.keys()) or cats["From_Station"]
        with rc3:
            from_station = st.selectbox("From Station", from_opts, index=0, key="single_from")
        to_opts = from_map.get(from_station) or [t for t in cats["To_Station"] if t != from_station] or cats["To_Station"]
        with rc4:
            to_station = st.selectbox("To Station", to_opts, index=0, key="single_to")
        st.caption(f"Rute aktif: **`{city} • {railway_line} • {from_station} → {to_station}`** ({len(to_opts)} tujuan valid dari `{from_station}`)")

        with st.form("single_predict_form"):
            c2, c3 = st.columns(2)
            with c2:
                st.markdown("**🕒 Jadwal Perjalanan**")
                travel_date = st.date_input("Date", value=date(2026, 12, 25))
                travel_time = st.time_input("Time", value=dt_time(8, 30))
                b_idx, b_lbl = time_bucket_6h(travel_time.hour, meta)
                st.info(f"Slot {int(meta.get('block_hours') or 6)} Jam otomatis: **Bucket {b_idx}** ({b_lbl})")
            with c3:
                st.markdown("**🎟️ Transaksi & Tiket**")
                ticket_type = st.selectbox("Ticket Type", cats["Ticket_Type"], index=0)
                booking_mode = st.selectbox("Booking Mode", cats["Booking_Mode"], index=0)
                payment_type = st.selectbox("Payment Type", cats["Payment_Type"], index=0)
                passengers = st.number_input("Passengers", min_value=1, max_value=500, value=2, step=1)
                total_fare = st.number_input("Total Fare", min_value=0.0, value=150.0, step=10.0)

            submitted = st.form_submit_button("🚆 Prediksi Kepadatan Sekarang", type="primary", use_container_width=True)

        if submitted:
            if selected_model_info is None:
                st.error("Tidak ada model yang bisa dipakai. Pastikan folder `models/` berisi file hasil `train.py`.")
            else:
                model_obj, load_err = load_single_model(selected_model_info["path"])
                if model_obj is None:
                    st.error(load_err)
                else:
                    row_df = pd.DataFrame([{
                        "Booking_ID": "SIM-0001",
                        "Date": travel_date.isoformat(),
                        "Month": travel_date.month,
                        "Week": int(travel_date.isocalendar()[1]),
                        "Time": travel_time.strftime("%H:%M"),
                        "Ticket_Type": ticket_type,
                        "Booking_Mode": booking_mode,
                        "From_Station": from_station,
                        "To_Station": to_station,
                        "Passengers": passengers,
                        "Total_Fare": total_fare,
                        "Payment_Type": payment_type,
                        "Railway_Line": railway_line,
                        "City": city,
                    }])

                    X_single, missing_feats, route_stats = build_feature_dataframe(row_df, meta)
                    probs, cal_used, note = predict_probabilities(
                        model_obj, selected_model_info, X_single, scaler, meta, apply_calibration=apply_cal
                    )
                    p_vec = probs[0]
                    pred_idx = int(np.argmax(p_vec))
                    labels_used = class_names if len(class_names) == len(p_vec) else [f"Class {i}" for i in range(len(p_vec))]
                    pred_label = labels_used[pred_idx]
                    conf = float(p_vec[pred_idx])

                    if note:
                        st.warning(f"Catatan inferensi: {note}")
                    n_matched = len(X_single.columns) - len(missing_feats)
                    if route_stats["exact_3"] > 0:
                        st.caption(
                            f"✅ Seluruh fitur selaras (**{n_matched}/{len(X_single.columns)}**) • "
                            f"Profil historis rute cocok langsung: `{railway_line}||{from_station}||{to_station}`."
                        )
                    elif route_stats["fallback_2"] > 0:
                        st.caption(
                            f"ℹ️ Fitur selaras (**{n_matched}/{len(X_single.columns)}**) • "
                            f"Profil rute memakai fallback `{from_station}||{to_station}`."
                        )
                    else:
                        n_prof = len(meta.get("profile_columns") or []) or 15
                        st.warning(
                            f"Kombinasi `{railway_line} • {from_station} → {to_station}` tidak ada di `route_profiles` latih; "
                            f"{n_prof} fitur profil historis memakai `global_profile_fallback`."
                        )
                    if missing_feats:
                        with st.expander(f"ℹ️ {len(missing_feats)} fitur dari `meta.json` tidak ada di input langsung (diisi 0 / default)"):
                            st.caption("Normal bila `train.py` menghasilkan fitur historis/lag tambahan di luar `route_profiles`.")
                            st.write(missing_feats[:40])

                    col_sig, col_pass = st.columns([1, 2.3])
                    with col_sig:
                        st.markdown(render_signal_svg(pred_label), unsafe_allow_html=True)
                    with col_pass:
                        _, b_lbl = time_bucket_6h(travel_time.hour, meta)
                        st.markdown(
                            render_rainbow_pass_html(
                                from_station=from_station,
                                to_station=to_station,
                                railway_line=railway_line,
                                city=city,
                                travel_date=travel_date,
                                slot_label=b_lbl,
                                passengers=int(passengers),
                                total_fare=float(total_fare),
                                ticket_type=ticket_type,
                                booking_mode=booking_mode,
                                payment_type=payment_type,
                                pred_class=pred_label,
                                confidence=conf,
                                model_name=selected_model_info["label"],
                                calibrated=cal_used,
                            ),
                            unsafe_allow_html=True,
                        )
                        rec_title, rec_desc = operational_recommendation(pred_label)
                        st.markdown(f"**🧭 Rekomendasi Dispatch — {rec_title}:** {rec_desc}")

                    prob_df = pd.DataFrame({
                        "Kelas Kepadatan": labels_used,
                        "Probabilitas (%)": [float(v) * 100.0 for v in p_vec],
                    })
                    fig_prob = go.Figure(
                        go.Bar(
                            x=prob_df["Probabilitas (%)"],
                            y=prob_df["Kelas Kepadatan"],
                            orientation="h",
                            marker=dict(
                                color=[CLASS_COLOR_MAP.get(k, TOQ["blue"]) for k in prob_df["Kelas Kepadatan"]],
                                line=dict(color="#FFFFFF", width=1),
                            ),
                            text=[f"{v:.1f}%" for v in prob_df["Probabilitas (%)"]],
                            textposition="auto",
                        )
                    )
                    fig_prob.update_xaxes(range=[0, 100], title="Probabilitas (%)")
                    plotly_light_layout(fig_prob, title="Distribusi Probabilitas per Kelas Kepadatan", height=250)
                    st.plotly_chart(fig_prob, use_container_width=True, theme=None)

                    if len(model_catalog) > 1:
                        with st.expander("🔁 Bandingkan hasil prediksi di semua model terdeteksi"):
                            cmp_rows = []
                            for m_info in model_catalog:
                                m_obj, err = load_single_model(m_info["path"])
                                if m_obj is None:
                                    cmp_rows.append({
                                        "Model": m_info["label"],
                                        "Keluarga": m_info["family"],
                                        "Skenario": m_info["scenario"],
                                        "Prediksi": f"ERROR ({err[:35]})",
                                        "Confidence": "—",
                                        "Kalibrasi": "—",
                                    })
                                    continue
                                try:
                                    pr, cu, _ = predict_probabilities(
                                        m_obj, m_info, X_single, scaler, meta, apply_calibration=apply_cal
                                    )
                                    pv = pr[0]
                                    pi = int(np.argmax(pv))
                                    lbls = class_names if len(class_names) == len(pv) else [f"Class {i}" for i in range(len(pv))]
                                    cmp_rows.append({
                                        "Model": m_info["label"],
                                        "Keluarga": m_info["family"],
                                        "Skenario": m_info["scenario"],
                                        "Prediksi": lbls[pi],
                                        "Confidence": f"{float(pv[pi]) * 100:.1f}%",
                                        "Kalibrasi": "Ya" if cu else "Tidak",
                                    })
                                except Exception as ex:
                                    cmp_rows.append({
                                        "Model": m_info["label"],
                                        "Keluarga": m_info["family"],
                                        "Skenario": m_info["scenario"],
                                        "Prediksi": f"ERR: {str(ex)[:35]}",
                                        "Confidence": "—",
                                        "Kalibrasi": "—",
                                    })
                            st.dataframe(pd.DataFrame(cmp_rows), use_container_width=True, hide_index=True)

    with tab_batch:
        st.subheader("Prediksi Massal via Unggahan CSV")
        st.caption("Unggah file transaksi berformat `Uts_Data.csv` (13 kolom fitur; `Booking_ID` opsional) untuk mendapatkan prediksi batch & laporan unduhan.")

        sample_r1, sample_r2 = get_valid_route_samples(catalog_lookup, cats)
        sample_df = pd.DataFrame([
            {
                "Booking_ID": "BKG-0001",
                "Date": "2026-12-25",
                "Month": 12,
                "Week": 52,
                "Time": "08:15",
                "Ticket_Type": cats["Ticket_Type"][0],
                "Booking_Mode": cats["Booking_Mode"][0],
                "From_Station": sample_r1["From_Station"],
                "To_Station": sample_r1["To_Station"],
                "Passengers": 2,
                "Total_Fare": 150.0,
                "Payment_Type": cats["Payment_Type"][0],
                "Railway_Line": sample_r1["Railway_Line"],
                "City": sample_r1["City"],
            },
            {
                "Booking_ID": "BKG-0002",
                "Date": "2026-12-26",
                "Month": 12,
                "Week": 52,
                "Time": "18:40",
                "Ticket_Type": cats["Ticket_Type"][-1],
                "Booking_Mode": cats["Booking_Mode"][-1],
                "From_Station": sample_r2["From_Station"],
                "To_Station": sample_r2["To_Station"],
                "Passengers": 5,
                "Total_Fare": 420.0,
                "Payment_Type": cats["Payment_Type"][-1],
                "Railway_Line": sample_r2["Railway_Line"],
                "City": sample_r2["City"],
            },
        ])
        st.download_button(
            "⬇️ Unduh Template CSV",
            data=sample_df.to_csv(index=False).encode("utf-8"),
            file_name="railforecast_batch_template.csv",
            mime="text/csv",
        )

        uploaded = st.file_uploader("Pilih file CSV transaksi", type=["csv"])
        if uploaded is not None:
            try:
                batch_df = pd.read_csv(uploaded)
                st.success(f"Berhasil membaca **{len(batch_df):,}** baris dan **{len(batch_df.columns)}** kolom.")
                with st.expander("Pratinjau 5 baris pertama input"):
                    st.dataframe(batch_df.head(5), use_container_width=True)

                if st.button("🚀 Jalankan Prediksi Batch", type="primary"):
                    if selected_model_info is None:
                        st.error("Belum ada model aktif di `models/`.")
                    else:
                        model_obj, err = load_single_model(selected_model_info["path"])
                        if model_obj is None:
                            st.error(err)
                        else:
                            with st.spinner("Menjalankan feature engineering & inferensi..."):
                                X_batch, missing_f, route_stats = build_feature_dataframe(batch_df, meta)
                                probs, cal_used, note = predict_probabilities(
                                    model_obj, selected_model_info, X_batch, scaler, meta, apply_calibration=apply_cal
                                )
                                labels_used = class_names if len(class_names) == probs.shape[1] else [f"Class {i}" for i in range(probs.shape[1])]
                                pred_idxs = np.argmax(probs, axis=1)
                                res_df = batch_df.copy()
                                res_df["Predicted_Demand"] = [labels_used[i] for i in pred_idxs]
                                res_df["Confidence"] = np.round(np.max(probs, axis=1), 4)
                                for i, lbl in enumerate(labels_used):
                                    res_df[f"Prob_{lbl}"] = np.round(probs[:, i], 4)

                            if note:
                                st.warning(note)
                            n_matched = len(X_batch.columns) - len(missing_f)
                            st.caption(
                                f"✅ Fitur selaras (**{n_matched}/{len(X_batch.columns)}**) • "
                                f"Pencocokan `route_profiles`: **{route_stats['exact_3']:,}** cocok langsung, "
                                f"**{route_stats['fallback_2']:,}** fallback `From||To`, "
                                f"**{route_stats['global']:,}** `global_profile_fallback`."
                            )
                            if missing_f:
                                st.caption(f"ℹ️ {len(missing_f)} fitur tambahan di `meta.json` tidak tersedia langsung pada CSV dan diisi nilai default 0.")

                            vc = res_df["Predicted_Demand"].value_counts()
                            high_cnt = int(vc.get("High", vc.get("Tinggi", 0)))
                            k1, k2, k3, k4 = st.columns(4)
                            with k1:
                                st.markdown(f'<div class="kpi-card" style="--accent:{TOQ["blue"]};"><div class="kpi-lbl">Total Baris</div><div class="kpi-num">{len(res_df):,}</div><div class="kpi-note">{selected_model_info["label"]}</div></div>', unsafe_allow_html=True)
                            with k2:
                                st.markdown(f'<div class="kpi-card" style="--accent:{TOQ["red"]};"><div class="kpi-lbl">Prediksi High</div><div class="kpi-num">{high_cnt:,}</div><div class="kpi-note">{high_cnt / max(len(res_df), 1) * 100:.1f}% dari batch</div></div>', unsafe_allow_html=True)
                            with k3:
                                st.markdown(f'<div class="kpi-card" style="--accent:{TOQ["green"]};"><div class="kpi-lbl">Rata-rata Confidence</div><div class="kpi-num">{res_df["Confidence"].mean() * 100:.1f}%</div><div class="kpi-note">{"Kalibrasi F1 aktif" if cal_used else "Raw probability"}</div></div>', unsafe_allow_html=True)
                            with k4:
                                mode_cls = vc.index[0] if len(vc) else "—"
                                st.markdown(f'<div class="kpi-card" style="--accent:{TOQ["violet"]};"><div class="kpi-lbl">Kelas Dominan</div><div class="kpi-num">{mode_cls}</div><div class="kpi-note">{int(vc.iloc[0]) if len(vc) else 0:,} baris</div></div>', unsafe_allow_html=True)

                            c_left, c_right = st.columns(2)
                            with c_left:
                                dist_df = vc.reset_index()
                                dist_df.columns = ["Demand_Class", "Count"]
                                fig_d = px.bar(
                                    dist_df, x="Demand_Class", y="Count",
                                    color="Demand_Class", color_discrete_map=CLASS_COLOR_MAP, text_auto=True,
                                )
                                plotly_light_layout(fig_d, title="Distribusi Hasil Prediksi", height=320)
                                st.plotly_chart(fig_d, use_container_width=True, theme=None)
                            with c_right:
                                if "From_Station" in res_df.columns and "To_Station" in res_df.columns:
                                    if "Railway_Line" in res_df.columns:
                                        res_df["_Route"] = (
                                            res_df["Railway_Line"].astype(str)
                                            + " | "
                                            + res_df["From_Station"].astype(str)
                                            + " → "
                                            + res_df["To_Station"].astype(str)
                                        )
                                    else:
                                        res_df["_Route"] = res_df["From_Station"].astype(str) + " → " + res_df["To_Station"].astype(str)
                                    top_r = (
                                        res_df[res_df["Predicted_Demand"].isin(["High", "Tinggi"])]["_Route"]
                                        .value_counts().head(10).reset_index()
                                    )
                                    if len(top_r) > 0:
                                        top_r.columns = ["Route", "High_Count"]
                                        fig_r = px.bar(
                                            top_r.sort_values("High_Count"), x="High_Count", y="Route",
                                            orientation="h", color_discrete_sequence=[TOQ["orange"]], text_auto=True,
                                        )
                                        plotly_light_layout(fig_r, title="Top 10 Rute Prediksi High", height=320)
                                        st.plotly_chart(fig_r, use_container_width=True, theme=None)
                                    else:
                                        st.info("Tidak ada baris terprediksi High pada batch ini.")
                                    res_df.drop(columns=["_Route"], inplace=True)

                            st.dataframe(res_df.head(100), use_container_width=True)
                            st.download_button(
                                "⬇️ Unduh Hasil Prediksi (.csv)",
                                data=res_df.to_csv(index=False).encode("utf-8"),
                                file_name=f"railforecast_v4_predictions_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
                                mime="text/csv",
                                type="primary",
                            )
            except Exception as e:
                st.error(f"Gagal memproses file CSV: {e}")

    with tab_eval:
        st.subheader("Perbandingan Evaluasi Model & Grafik Uji")
        if len(eval_df) > 0:
            st.dataframe(prepare_eval_display(eval_df), use_container_width=True, hide_index=True)
            label_col = next(
                (c for c in eval_df.columns if c.lower() in ("model", "name", "model_name", "label", "id")),
                eval_df.columns[0],
            )
            aug_col = next(
                (c for c in eval_df.columns if c.lower() in ("aug_key", "augmentation", "scenario")),
                None,
            )
            metric_candidates = [
                c for c in eval_df.columns
                if any(k in c.lower() for k in ("acc", "f1", "precision", "recall", "roc", "auc"))
                and "mult" not in c.lower()
                and "per_class" not in c.lower()
                and _coerce_numeric_series(eval_df[c]).notna().any()
            ]
            if metric_candidates:
                default_metrics = [
                    c for c in ("val_macro_f1", "test_macro_f1", "test_acc")
                    if c in metric_candidates
                ]
                if not default_metrics:
                    default_metrics = metric_candidates[: min(3, len(metric_candidates))]
                selected_metrics = st.multiselect(
                    "Pilih metrik untuk dibandingkan:",
                    options=metric_candidates,
                    default=default_metrics,
                )
                if selected_metrics:
                    plot_df = eval_df.copy()
                    x_col = "_ModelScenario"
                    plot_df[x_col] = plot_df.apply(
                        lambda r: _combine_model_aug_label(r, label_col, aug_col),
                        axis=1,
                    )
                    melted = plot_df[[x_col] + selected_metrics].copy()
                    for mc in selected_metrics:
                        melted[mc] = _coerce_numeric_series(melted[mc])
                    melted = melted.melt(id_vars=[x_col], var_name="Metrik", value_name="Skor")
                    fig_m = px.bar(
                        melted, x=x_col, y="Skor", color="Metrik",
                        barmode="group", color_discrete_sequence=RAINBOW_SEQ,
                    )
                    fig_m.update_xaxes(title="Model (Skenario)", tickangle=-28)
                    plotly_light_layout(fig_m, title="Perbandingan Metrik Evaluasi Antar Model & Skenario", height=420)
                    st.plotly_chart(fig_m, use_container_width=True, theme=None)
        else:
            st.info(
                "Tabel metrik evaluasi (`evaluation*.csv` / `results*.json` atau kunci evaluasi di `meta.json`) "
                "belum ditemukan di `models/` atau `data/`. Daftar file yang saat ini ada di `models/`:"
            )
            if MODELS_DIR.exists():
                st.code("\n".join(sorted(p.name for p in MODELS_DIR.iterdir())) or "(folder kosong)")

        if thresholds or meta.get("split_sizes"):
            c_t, c_s = st.columns(2)
            with c_t:
                st.markdown("**🎯 Ambang Batas `Demand_Class`**")
                st.json(thresholds if thresholds else {"info": "Tidak tersimpan di meta.json"})
            with c_s:
                st.markdown("**✂️ Ukuran Split Train / Val / Test**")
                st.json(meta.get("split_sizes") or {"info": "Tidak tersimpan di meta.json"})

        st.markdown("### 🖼️ Grafik Evaluasi (`assets/`)")
        if artifacts["assets"]:
            cols = st.columns(2)
            for idx, img_path in enumerate(artifacts["assets"]):
                with cols[idx % 2]:
                    st.image(img_path, caption=humanize_model_name(Path(img_path).stem), use_container_width=True)
        else:
            st.info("Belum ada gambar `.png` di folder `assets/`. Setelah `train.py` menyimpan grafik evaluasi ke `assets/`, semuanya akan tampil otomatis di sini.")

    with tab_analytics:
        st.subheader("Traffic Analytics & Route Intelligence")
        csv_list = artifacts["data_csvs"]

        if not csv_list:
            st.info("Belum ada file `.csv` agregasi di folder `data/`. Setelah `train.py` menghasilkan `agg_demand.csv` dan file EDA lainnya, visualisasi akan aktif otomatis.")
        else:
            agg_path = next((p for p in csv_list if Path(p).name.lower() == "agg_demand.csv"), csv_list[0])
            agg_df = load_csv_cached(agg_path)
            st.caption(f"Sumber analitik utama: **`{Path(agg_path).name}`** ({len(agg_df):,} baris, {len(agg_df.columns)} kolom)")

            f_df = agg_df.copy()
            demand_col: Optional[str] = None
            if "Demand_Label" in f_df.columns:
                demand_col = "Demand_Label"
            elif "Demand_Class" in f_df.columns:
                dc_num = pd.to_numeric(f_df["Demand_Class"], errors="coerce")
                if dc_num.notna().all() and len(f_df) > 0:
                    idx_map = {i: lbl for i, lbl in enumerate(class_names)}
                    f_df["_Demand_Label"] = dc_num.astype(int).map(lambda x: idx_map.get(x, str(x)))
                    demand_col = "_Demand_Label"
                else:
                    demand_col = "Demand_Class"

            f_cols = st.columns(3)
            with f_cols[0]:
                if "Railway_Line" in f_df.columns:
                    all_l = sorted(f_df["Railway_Line"].dropna().astype(str).unique().tolist())
                    sel_l = st.multiselect("Filter Railway Line", all_l, default=[])
                    if sel_l:
                        f_df = f_df[f_df["Railway_Line"].astype(str).isin(sel_l)]
            with f_cols[1]:
                if demand_col is not None:
                    preferred_order = [lbl for lbl in class_names if lbl in set(f_df[demand_col].dropna().astype(str))]
                    extra_c = sorted(set(f_df[demand_col].dropna().astype(str)) - set(preferred_order))
                    all_c = preferred_order + extra_c
                    sel_c = st.multiselect("Filter Demand Class", all_c, default=[])
                    if sel_c:
                        f_df = f_df[f_df[demand_col].astype(str).isin(sel_c)]
            with f_cols[2]:
                if "City" in f_df.columns:
                    all_ct = sorted(f_df["City"].dropna().astype(str).unique().tolist())
                    sel_ct = st.multiselect("Filter City", all_ct, default=[])
                    if sel_ct:
                        f_df = f_df[f_df["City"].astype(str).isin(sel_ct)]

            pax_col = next((c for c in ("Total_Passengers", "Passengers", "passenger_count", "total_passengers") if c in f_df.columns), None)
            rev_col = next((c for c in ("Total_Revenue", "Revenue", "total_revenue") if c in f_df.columns), None)
            fare_col = rev_col or next((c for c in ("Total_Fare", "Avg_Fare", "total_fare") if c in f_df.columns), None)

            ak1, ak2, ak3, ak4 = st.columns(4)
            with ak1:
                st.markdown(f'<div class="kpi-card" style="--accent:{TOQ["blue"]};"><div class="kpi-lbl">Total Record</div><div class="kpi-num">{len(f_df):,}</div><div class="kpi-note">Setelah filter</div></div>', unsafe_allow_html=True)
            with ak2:
                total_pax_num = pd.to_numeric(f_df[pax_col], errors="coerce").sum() if pax_col else np.nan
                pv = f"{total_pax_num:,.0f}" if pax_col else "—"
                st.markdown(f'<div class="kpi-card" style="--accent:{TOQ["green"]};"><div class="kpi-lbl">Total Penumpang</div><div class="kpi-num">{pv}</div><div class="kpi-note">{pax_col or "Kolom tidak ada"}</div></div>', unsafe_allow_html=True)
            with ak3:
                if rev_col:
                    rev_series = pd.to_numeric(f_df[rev_col], errors="coerce")
                    fv = f"{rev_series.mean():,.1f}" if len(f_df) > 0 else "—"
                    if pax_col and total_pax_num > 0:
                        avg_fare_pax = rev_series.sum() / total_pax_num
                        rev_note = f"Tarif rata-rata: {avg_fare_pax:,.2f} / pnp"
                    else:
                        rev_note = rev_col
                    rev_lbl = "Rata-rata Revenue / Slot"
                else:
                    fv = f"{pd.to_numeric(f_df[fare_col], errors='coerce').mean():,.1f}" if fare_col and len(f_df) > 0 else "—"
                    rev_note = fare_col or "Kolom tidak ada"
                    rev_lbl = "Rata-rata Tarif"
                st.markdown(f'<div class="kpi-card" style="--accent:{TOQ["yellow"]};"><div class="kpi-lbl">{rev_lbl}</div><div class="kpi-num">{fv}</div><div class="kpi-note">{rev_note}</div></div>', unsafe_allow_html=True)
            with ak4:
                if demand_col is not None and len(f_df) > 0:
                    hs = (f_df[demand_col].astype(str).str.lower().isin(["high", "tinggi"]).mean()) * 100.0
                    hs_str = f"{hs:.1f}%"
                else:
                    hs_str = "—"
                st.markdown(f'<div class="kpi-card" style="--accent:{TOQ["red"]};"><div class="kpi-lbl">Porsi High Demand</div><div class="kpi-num">{hs_str}</div><div class="kpi-note">Ambang train-only</div></div>', unsafe_allow_html=True)

            gc1, gc2 = st.columns(2)
            with gc1:
                if demand_col is not None:
                    dc = f_df[demand_col].value_counts().reset_index()
                    dc.columns = ["Demand_Class", "Count"]
                    fig_dc = px.pie(
                        dc, values="Count", names="Demand_Class", hole=0.52,
                        color="Demand_Class", color_discrete_map=CLASS_COLOR_MAP,
                        category_orders={"Demand_Class": class_names},
                    )
                    plotly_light_layout(fig_dc, title="Komposisi Kelas Kepadatan", height=340)
                    st.plotly_chart(fig_dc, use_container_width=True, theme=None)
            with gc2:
                slot_col = next((c for c in ("Time_Block", "Time_Bucket", "Bucket_6h", "Slot_6h", "Hour", "hour") if c in f_df.columns), None)
                if slot_col and pax_col:
                    ts = f_df.groupby(slot_col, as_index=False)[pax_col].sum()
                    ts_num = pd.to_numeric(ts[slot_col], errors="coerce")
                    block_labels = get_block_labels(meta)
                    if slot_col in ("Time_Block", "Time_Bucket", "Bucket_6h", "Slot_6h") and ts_num.notna().all():
                        ts["_blk"] = ts_num.astype(int)
                        ts = ts.sort_values("_blk")
                        ts["_slot_lbl"] = ts["_blk"].map(lambda b: block_labels.get(b, f"Slot {b}"))
                        ordered_slots = ts["_slot_lbl"].tolist()
                        fig_ts = px.bar(
                            ts, x="_slot_lbl", y=pax_col,
                            color_discrete_sequence=[TOQ["blue"]], text_auto=".2s",
                            category_orders={"_slot_lbl": ordered_slots},
                        )
                        fig_ts.update_xaxes(title="Slot Waktu", categoryorder="array", categoryarray=ordered_slots)
                        plotly_light_layout(fig_ts, title="Volume Penumpang per Slot Waktu", height=340)
                    else:
                        if ts_num.notna().all():
                            ts[slot_col] = ts_num
                            ts = ts.sort_values(slot_col)
                        fig_ts = px.bar(ts, x=slot_col, y=pax_col, color_discrete_sequence=[TOQ["blue"]], text_auto=".2s")
                        plotly_light_layout(fig_ts, title=f"Volume Penumpang per {slot_col}", height=340)
                    st.plotly_chart(fig_ts, use_container_width=True, theme=None)

            gc3, gc4 = st.columns(2)
            with gc3:
                if "From_Station" in f_df.columns and "To_Station" in f_df.columns and pax_col:
                    tmp = f_df.copy()
                    if "Railway_Line" in tmp.columns:
                        tmp["Route"] = (
                            tmp["Railway_Line"].astype(str)
                            + " | "
                            + tmp["From_Station"].astype(str)
                            + " → "
                            + tmp["To_Station"].astype(str)
                        )
                    else:
                        tmp["Route"] = tmp["From_Station"].astype(str) + " → " + tmp["To_Station"].astype(str)
                    top_routes = tmp.groupby("Route", as_index=False)[pax_col].sum().sort_values(pax_col, ascending=False).head(12)
                    fig_rt = px.bar(top_routes.sort_values(pax_col), x=pax_col, y="Route", orientation="h", color_discrete_sequence=[TOQ["pink"]])
                    plotly_light_layout(fig_rt, title="Top 12 Rute Berdasarkan Total Penumpang", height=360)
                    st.plotly_chart(fig_rt, use_container_width=True, theme=None)
            with gc4:
                time_axis = next((c for c in ("Date", "Month", "MonthNum", "Week") if c in f_df.columns), None)
                if time_axis and pax_col:
                    if time_axis == "Date":
                        tmp_tr = f_df.copy()
                        tmp_tr["_dt"] = pd.to_datetime(tmp_tr["Date"], errors="coerce")
                        tmp_tr = tmp_tr.dropna(subset=["_dt"])
                        tr = tmp_tr.groupby("_dt", as_index=False)[pax_col].sum().sort_values("_dt")
                        fig_tr = px.line(tr, x="_dt", y=pax_col, markers=True, color_discrete_sequence=[TOQ["orange"]])
                        fig_tr.update_xaxes(title="Date")
                    else:
                        tmp_tr = f_df.copy()
                        num_ax = pd.to_numeric(tmp_tr[time_axis], errors="coerce")
                        if num_ax.notna().all():
                            tmp_tr[time_axis] = num_ax
                        tr = tmp_tr.groupby(time_axis, as_index=False)[pax_col].sum().sort_values(time_axis)
                        fig_tr = px.line(tr, x=time_axis, y=pax_col, markers=True, color_discrete_sequence=[TOQ["orange"]])
                    plotly_light_layout(fig_tr, title=f"Tren Penumpang Berdasarkan {time_axis}", height=360)
                    st.plotly_chart(fig_tr, use_container_width=True, theme=None)

            if "From_Station" in f_df.columns and "To_Station" in f_df.columns and pax_col:
                piv = f_df.pivot_table(index="From_Station", columns="To_Station", values=pax_col, aggfunc="sum", fill_value=0)
                if 2 <= piv.shape[0] <= 25 and 2 <= piv.shape[1] <= 25:
                    fig_hm = px.imshow(
                        piv, text_auto=True, aspect="auto",
                        color_continuous_scale=[[0.0, "#F1F5F9"], [0.35, "#38BDF8"], [0.7, TOQ["yellow"]], [1.0, TOQ["red"]]],
                    )
                    plotly_light_layout(fig_hm, title="Heatmap Origin–Destination (Total Penumpang)", height=420)
                    st.plotly_chart(fig_hm, use_container_width=True, theme=None)

            with st.expander(f"📂 Jelajahi Seluruh File EDA di `data/` ({len(csv_list)} CSV)"):
                chosen_csv = st.selectbox("Pilih CSV:", options=csv_list, format_func=lambda x: Path(x).name)
                exp_df = load_csv_cached(chosen_csv)
                st.caption(f"{len(exp_df):,} baris × {len(exp_df.columns)} kolom")
                st.dataframe(exp_df.head(200), use_container_width=True)
                st.download_button(
                    f"⬇️ Unduh {Path(chosen_csv).name}",
                    data=exp_df.to_csv(index=False).encode("utf-8"),
                    file_name=Path(chosen_csv).name,
                    mime="text/csv",
                )


if __name__ == "__main__":
    main()
