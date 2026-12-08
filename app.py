"""
Analisis Data Statistik | Hotel Reservation Cancellation Analytics
===============================================
File yang harus berada di folder yang sama dengan app.py:
  - hotel_reservations_clean_dataset.csv
  - model_metadata.json
  - best_hotel_cancellation_model.joblib
  - model_comparison_summary.csv
  - repeated_holdout_detail.csv
  - 10_fold_cv_detail.csv

Seluruh angka evaluasi dibaca dari file CSV yang disediakan. Tidak ada metrik
performa model yang ditulis manual atau diperkirakan di dalam file ini.
"""

from __future__ import annotations

import calendar
import html
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

# ============================================================
# 1. KONFIGURASI
# ============================================================
APP_DIR = Path(__file__).parent
DATA_PATH = APP_DIR / "hotel_reservations_clean_dataset.csv"
MODEL_PATH = APP_DIR / "best_hotel_cancellation_model.joblib"
METADATA_PATH = APP_DIR / "model_metadata.json"
SUMMARY_PATH = APP_DIR / "model_comparison_summary.csv"
HOLDOUT_PATH = APP_DIR / "repeated_holdout_detail.csv"
CV_PATH = APP_DIR / "10_fold_cv_detail.csv"

st.set_page_config(
    page_title="Analisis Data Statistik | Hotel Reservation Cancellation Analytics",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Palet: biru tua sebagai warna utama, aksen biru, warna status secukupnya.
NAVY = "#0B2545"
BLUE = "#1D4E89"
MID_BLUE = "#4F8FC9"
STEEL = "#A9BBD0"
PALE = "#F3F5F8"
RULE = "#D9E0E8"
INK = "#1B2A41"
MUTED = "#5B6B7F"
RED = "#B23A32"
ORANGE = "#C77D1A"
GREEN = "#2F7D57"

# Kunci = nilai pada data; tampilan = bahasa Indonesia.
STATUS_COLORS = {"Canceled": RED, "Not Canceled": BLUE}
STATUS_ID = {"Canceled": "Dibatalkan", "Not Canceled": "Tidak Dibatalkan"}
MODEL_COLORS = {"Logistic Regression": "#9AA8B8", "Random Forest": NAVY, "XGBoost": MID_BLUE}
FONT = "Inter, 'Segoe UI', Helvetica, Arial, sans-serif"
SERIF = "'Source Serif 4', Georgia, 'Times New Roman', serif"

PAGES = [
    "Ringkasan Eksekutif",
    "Analisis Eksploratif",
    "Performa Model",
    "Faktor Pembatalan",
    "Pusat Prediksi",
    "Penjelajah Data",
    "Metodologi",
]

LEAD_BINS = [-1, 7, 30, 90, 180, np.inf]
LEAD_LABELS = ["0–7 hari", "8–30 hari", "31–90 hari", "91–180 hari", "181+ hari"]
MIN_GROUP = 30  # kelompok lebih kecil dari ini tidak ditampilkan sebagai tingkat pembatalan

FEATURE_LABELS = {
    "no_of_adults": "Dewasa",
    "no_of_children": "Anak-anak",
    "no_of_weekend_nights": "Malam akhir pekan",
    "no_of_week_nights": "Malam hari kerja",
    "type_of_meal_plan": "Paket makan",
    "required_car_parking_space": "Butuh tempat parkir",
    "room_type_reserved": "Tipe kamar",
    "lead_time": "Lead time (hari)",
    "arrival_year": "Tahun kedatangan",
    "arrival_month": "Bulan kedatangan",
    "arrival_date": "Tanggal kedatangan",
    "market_segment_type": "Segmen pasar",
    "repeated_guest": "Tamu berulang",
    "no_of_previous_cancellations": "Pembatalan sebelumnya",
    "no_of_previous_bookings_not_canceled": "Reservasi sebelumnya yang tidak dibatalkan",
    "avg_price_per_room": "Harga rata-rata per kamar",
    "no_of_special_requests": "Permintaan khusus",
    "total_nights": "Total malam",
    "total_guests": "Total tamu",
    "arrival_month_sin": "Bulan kedatangan (sinus)",
    "arrival_month_cos": "Bulan kedatangan (kosinus)",
}

FEATURE_DESCRIPTIONS = {
    "booking_id": "Pengenal unik reservasi.",
    "no_of_adults": "Jumlah tamu dewasa pada reservasi.",
    "no_of_children": "Jumlah anak-anak pada reservasi.",
    "no_of_weekend_nights": "Jumlah malam akhir pekan (Sabtu atau Minggu) yang dipesan.",
    "no_of_week_nights": "Jumlah malam hari kerja (Senin sampai Jumat) yang dipesan.",
    "type_of_meal_plan": "Paket makan yang dipilih pada reservasi.",
    "required_car_parking_space": "1 jika tamu meminta tempat parkir, selain itu 0.",
    "room_type_reserved": "Kode tipe kamar (dianonimkan).",
    "lead_time": "Jumlah hari antara tanggal pemesanan dan tanggal kedatangan.",
    "arrival_year": "Tahun kedatangan.",
    "arrival_month": "Bulan kedatangan (1–12).",
    "arrival_date": "Tanggal kedatangan dalam bulan.",
    "market_segment_type": "Saluran pemesanan atau segmen pasar.",
    "repeated_guest": "1 jika tamu pernah menginap sebelumnya, selain itu 0.",
    "no_of_previous_cancellations": "Jumlah reservasi sebelumnya yang dibatalkan tamu.",
    "no_of_previous_bookings_not_canceled": "Jumlah reservasi sebelumnya yang tidak dibatalkan tamu.",
    "avg_price_per_room": "Harga rata-rata per kamar (mata uang tidak dinyatakan dalam dataset).",
    "no_of_special_requests": "Jumlah permintaan khusus yang tercatat.",
    "booking_status": "Label hasil: Canceled (dibatalkan) atau Not Canceled (tidak dibatalkan).",
    "booking_status_binary": "Label hasil numerik: 1 = dibatalkan, 0 = tidak dibatalkan.",
}

# ============================================================
# 2. SISTEM DESAIN (CSS)
# ============================================================
CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Source+Serif+4:opsz,wght@8..60,500;8..60,600;8..60,700&display=swap');

.stApp {{ background:#FFFFFF; color:{INK}; font-family:{FONT}; }}
.stApp p, .stApp li, .stApp label, .stApp input, .stApp textarea,
.stApp [data-baseweb="select"], .stApp [data-testid="stCaptionContainer"] {{ font-family:{FONT}; }}
header[data-testid="stHeader"] {{ background:transparent; }}
.block-container {{ max-width:1320px; padding:2.2rem 2.6rem 3rem; }}
#MainMenu, footer {{ visibility:hidden; }}

/* ---------- Sidebar ---------- */
section[data-testid="stSidebar"] {{ background:{NAVY}; border-right:0; }}
section[data-testid="stSidebar"] * {{ color:#DCE6F2; }}
section[data-testid="stSidebar"] [role="radiogroup"] {{ gap:1px; }}
section[data-testid="stSidebar"] label[data-baseweb="radio"] {{
    width:100%; margin:0; padding:.55rem .85rem; border-left:3px solid transparent; border-radius:0; }}
section[data-testid="stSidebar"] label[data-baseweb="radio"] > div:first-child {{ display:none; }}
section[data-testid="stSidebar"] label[data-baseweb="radio"] p {{ font-size:.92rem; font-weight:500; }}
section[data-testid="stSidebar"] label[data-baseweb="radio"]:hover {{ background:rgba(255,255,255,.06); }}
section[data-testid="stSidebar"] label[data-baseweb="radio"]:has(input:checked) {{
    background:rgba(255,255,255,.11); border-left-color:#7FB2E5; }}
section[data-testid="stSidebar"] label[data-baseweb="radio"]:has(input:checked) p {{ color:#FFFFFF; font-weight:600; }}
.brand {{ padding:.4rem .2rem 1.1rem; border-bottom:1px solid rgba(255,255,255,.14); margin-bottom:1rem; }}
.brand-name {{ font-family:{SERIF}; font-size:1.6rem; font-weight:700; color:#FFFFFF !important; letter-spacing:.2px; }}
.brand-sub {{ font-size:.78rem; color:#9FB3CC !important; margin-top:.15rem; }}
.side-note {{ font-size:.78rem; line-height:1.5; color:#9FB3CC !important; border-top:1px solid rgba(255,255,255,.14);
    padding-top:.9rem; margin-top:1.2rem; }}
.side-note b {{ color:#FFFFFF !important; font-weight:600; }}

/* ---------- Header halaman ---------- */
.page-header {{ border-bottom:2px solid {NAVY}; padding-bottom:1rem; margin-bottom:1.6rem; }}
.page-title {{ font-family:{SERIF}; font-size:2.15rem; font-weight:700; color:{NAVY}; line-height:1.15; margin:0; }}
.page-sub {{ color:{MUTED}; font-size:1rem; margin:.5rem 0 0; max-width:860px; line-height:1.55; }}
.sec-title {{ font-family:{SERIF}; font-size:1.35rem; font-weight:600; color:{NAVY}; margin:2.2rem 0 .25rem; }}
.sec-sub {{ color:{MUTED}; font-size:.92rem; margin:0 0 .9rem; max-width:860px; line-height:1.5; }}

/* ---------- KPI ---------- */
.kpi {{ background:{PALE}; border-left:4px solid {BLUE}; padding:1rem 1.2rem; height:100%; }}
.kpi.red {{ border-left-color:{RED}; }} .kpi.green {{ border-left-color:{GREEN}; }}
.kpi.orange {{ border-left-color:{ORANGE}; }} .kpi.navy {{ border-left-color:{NAVY}; }}
.kpi-label {{ font-size:.82rem; color:{MUTED}; font-weight:500; }}
.kpi-value {{ font-family:{SERIF}; font-size:2rem; font-weight:700; color:{NAVY}; line-height:1.2; margin:.25rem 0 .15rem; }}
.kpi-note {{ font-size:.78rem; color:{MUTED}; line-height:1.4; }}

/* ---------- Callout & temuan ---------- */
.callout {{ background:#EEF3F9; border-left:4px solid {BLUE}; padding:.9rem 1.15rem; margin:.7rem 0 1.1rem;
    font-size:.93rem; line-height:1.6; color:{INK}; }}
.callout.caution {{ background:#FBF3E6; border-left-color:{ORANGE}; }}
.callout.positive {{ background:#EAF4EE; border-left-color:{GREEN}; }}
.callout.alert {{ background:#FAEDEC; border-left-color:{RED}; }}
.callout-title {{ font-weight:600; color:{NAVY}; margin-bottom:.2rem; }}
.finding {{ border-top:2px solid {NAVY}; padding:.7rem 0 1rem; height:100%; }}
.finding-title {{ font-weight:600; color:{NAVY}; font-size:.98rem; margin-bottom:.3rem; }}
.finding-text {{ color:{INK}; font-size:.9rem; line-height:1.55; }}
.note {{ color:{MUTED}; font-size:.82rem; line-height:1.5; margin:.2rem 0 .6rem; }}

/* ---------- Tab ---------- */
.stTabs [data-baseweb="tab-list"] {{ gap:1.7rem; border-bottom:1px solid {RULE}; }}
.stTabs [data-baseweb="tab"] {{ padding:.6rem 0; background:transparent; height:auto; }}
.stTabs [data-baseweb="tab"] p {{ font-weight:500; color:{MUTED}; font-size:.95rem; }}
.stTabs [aria-selected="true"] p {{ color:{NAVY}; font-weight:600; }}
.stTabs [data-baseweb="tab-highlight"] {{ background:{NAVY}; height:2px; }}

/* ---------- Form & tombol ---------- */
div[data-testid="stForm"] {{ background:{PALE}; border:1px solid {RULE}; border-radius:3px; padding:1.3rem 1.4rem; }}
[data-testid="stFormSubmitButton"] button {{ background:{NAVY}; color:#FFFFFF; border:0; border-radius:3px;
    font-weight:600; width:100%; padding:.6rem 1rem; }}
[data-testid="stFormSubmitButton"] button:hover {{ background:{BLUE}; color:#FFFFFF; }}
.form-group {{ font-weight:600; color:{NAVY}; font-size:.95rem; border-bottom:1px solid {RULE};
    padding-bottom:.3rem; margin:1rem 0 .6rem; }}
.form-group.first {{ margin-top:0; }}

/* ---------- Tabel model ---------- */
table.mt {{ width:100%; border-collapse:collapse; font-size:.92rem; margin:.3rem 0 .4rem; }}
table.mt th {{ text-align:right; color:{MUTED}; font-weight:600; font-size:.8rem; padding:.6rem .8rem;
    border-bottom:2px solid {NAVY}; }}
table.mt th:first-child, table.mt td:first-child {{ text-align:left; }}
table.mt td {{ text-align:right; padding:.7rem .8rem; border-bottom:1px solid {RULE}; font-variant-numeric:tabular-nums; }}
table.mt td.best {{ background:#EEF3F9; color:{NAVY}; font-weight:700; }}
table.mt td.name {{ font-weight:600; color:{NAVY}; }}
table.mt .sd {{ color:{MUTED}; font-weight:400; font-size:.8rem; }}

/* ---------- Bar probabilitas ---------- */
.pcard {{ background:{PALE}; border:1px solid {RULE}; padding:1.3rem 1.4rem; }}
.p-label {{ font-size:.85rem; color:{MUTED}; }}
.p-value {{ font-family:{SERIF}; font-size:3.2rem; font-weight:700; line-height:1.1; }}
.p-status {{ font-weight:600; font-size:1rem; margin:.1rem 0 1rem; }}
.pbar {{ position:relative; height:14px; background:#DDE4EC; margin:.4rem 0 .3rem; }}
.pbar-fill {{ position:absolute; left:0; top:0; bottom:0; }}
.pbar-thr {{ position:absolute; top:-5px; bottom:-5px; width:2px; background:{NAVY}; left:50%; }}
.pbar-scale {{ display:flex; justify-content:space-between; font-size:.75rem; color:{MUTED}; }}
.empty {{ border:1px dashed {STEEL}; padding:2.2rem 1.4rem; text-align:center; color:{MUTED}; font-size:.93rem; line-height:1.6; }}

/* ---------- Alur kerja ---------- */
.step {{ border-top:2px solid {NAVY}; padding:.7rem .2rem 1rem 0; }}
.step-n {{ font-family:{SERIF}; font-size:1.4rem; font-weight:700; color:{BLUE}; }}
.step-t {{ font-weight:600; color:{NAVY}; font-size:.95rem; margin:.1rem 0 .3rem; }}
.step-d {{ font-size:.85rem; color:{INK}; line-height:1.5; }}

@media (max-width: 700px) {{
    .block-container {{ padding:1.2rem 1rem 2rem; }}
    .page-title {{ font-size:1.6rem; }}
    .kpi-value {{ font-size:1.6rem; }}
    .p-value {{ font-size:2.5rem; }}
}}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ============================================================
# 3. LAPISAN DATA
# ============================================================
@st.cache_data(show_spinner=False)
def load_data() -> pd.DataFrame | None:
    return pd.read_csv(DATA_PATH) if DATA_PATH.exists() else None


@st.cache_data(show_spinner=False)
def load_metadata() -> dict:
    if METADATA_PATH.exists():
        with open(METADATA_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


@st.cache_data(show_spinner=False)
def load_csv(path_string: str) -> pd.DataFrame | None:
    path = Path(path_string)
    return pd.read_csv(path) if path.exists() else None


@st.cache_resource(show_spinner=False)
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data(show_spinner=False)
def prepare_data(raw: pd.DataFrame) -> pd.DataFrame:
    """Normalisasi target sama seperti aplikasi awal, ditambah kolom bantu untuk analisis."""
    data = raw.copy()
    data["booking_status"] = data["booking_status"].astype(str).str.replace("_", " ", regex=False)
    data["_status_norm"] = data["booking_status"].str.lower().str.strip()
    data["_canceled"] = data["_status_norm"].eq("canceled").astype(int)
    if "lead_time" in data:
        data["lead_band"] = pd.cut(data["lead_time"], bins=LEAD_BINS, labels=LEAD_LABELS)
    if {"arrival_year", "arrival_month"}.issubset(data.columns):
        data["year_month"] = (
            data["arrival_year"].astype(str) + "-" + data["arrival_month"].astype(str).str.zfill(2)
        )
    if "repeated_guest" in data:
        data["guest_type"] = data["repeated_guest"].map({0: "Tamu baru", 1: "Tamu berulang"})
    if "required_car_parking_space" in data:
        data["parking"] = data["required_car_parking_space"].map({0: "Tidak diperlukan", 1: "Diperlukan"})
    return data


# ============================================================
# 4. REKAYASA FITUR MODEL (tidak diubah dari aplikasi awal)
# ============================================================
def make_model_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Menyamakan konstruksi fitur dengan alur kerja pelatihan."""
    data = frame.copy()
    if {"no_of_weekend_nights", "no_of_week_nights"}.issubset(data.columns):
        data["total_nights"] = (
            pd.to_numeric(data["no_of_weekend_nights"], errors="coerce")
            + pd.to_numeric(data["no_of_week_nights"], errors="coerce")
        )
    if {"no_of_adults", "no_of_children"}.issubset(data.columns):
        data["total_guests"] = (
            pd.to_numeric(data["no_of_adults"], errors="coerce")
            + pd.to_numeric(data["no_of_children"], errors="coerce")
        )
    if "arrival_month" in data.columns:
        month = pd.to_numeric(data["arrival_month"], errors="coerce")
        data["arrival_month_sin"] = np.sin(2 * np.pi * (month - 1) / 12)
        data["arrival_month_cos"] = np.cos(2 * np.pi * (month - 1) / 12)
        data = data.drop(columns=["arrival_month"])
    return data


def extract_feature_importance(model):
    """Mengembalikan (tabel kepentingan, deskripsi metode, bisa_diagregasi) jika model mendukung, selain itu None."""
    try:
        steps = getattr(model, "named_steps", {})
        classifier = steps.get("classifier")
        preprocessor = steps.get("preprocessor")
        if classifier is None and hasattr(model, "steps"):
            classifier = model.steps[-1][1]
        if classifier is None:
            return None
        if hasattr(classifier, "feature_importances_"):
            values = np.asarray(classifier.feature_importances_)
            method = f"Skor kepentingan bawaan dari {type(classifier).__name__} yang telah dilatih"
            aggregable = True
        elif hasattr(classifier, "coef_"):
            values = np.abs(np.asarray(classifier.coef_)).ravel()
            method = f"Besar koefisien absolut dari {type(classifier).__name__} yang telah dilatih"
            aggregable = False
        else:
            return None
        if preprocessor is not None and hasattr(preprocessor, "get_feature_names_out"):
            names = preprocessor.get_feature_names_out()
        else:
            names = np.array([f"Fitur {i + 1}" for i in range(len(values))])
        if len(names) != len(values):
            names = np.array([f"Fitur {i + 1}" for i in range(len(values))])
        result = pd.DataFrame({"Feature": names, "Importance": values})
        result["Feature"] = result["Feature"].astype(str).str.replace(r"^(num|cat)__", "", regex=True)
        return result.sort_values("Importance", ascending=False), method, aggregable
    except Exception:
        return None


# ============================================================
# 5. FUNGSI BANTU ANALITIK
# ============================================================
def pct(value: float, digits: int = 1) -> str:
    return f"{value:.{digits}%}"


def label_of(feature: str) -> str:
    return FEATURE_LABELS.get(feature, feature.replace("_", " ").capitalize())


def rate_table(frame: pd.DataFrame, col: str, min_n: int = 0) -> pd.DataFrame:
    """Jumlah reservasi, jumlah dibatalkan, dan tingkat pembatalan per kelompok."""
    if frame.empty:
        return pd.DataFrame(columns=[col, "Reservations", "Canceled", "Rate"])
    table = (
        frame.groupby(col, observed=True)["_canceled"]
        .agg(Reservations="size", Canceled="sum", Rate="mean")
        .reset_index()
    )
    return table[table["Reservations"] >= min_n].reset_index(drop=True)


def gap(table: pd.DataFrame, col: str):
    """Kelompok dengan tingkat tertinggi dan terendah, atau None bila kelompok kurang dari dua."""
    if len(table) < 2:
        return None
    hi_i, lo_i = table["Rate"].idxmax(), table["Rate"].idxmin()
    return (str(table.loc[hi_i, col]), float(table.loc[hi_i, "Rate"]),
            str(table.loc[lo_i, col]), float(table.loc[lo_i, "Rate"]))


def quantile_groups(series: pd.Series, q: int) -> pd.Series | None:
    """Mengelompokkan variabel numerik ke rentang kuantil dengan label yang mudah dibaca."""
    edges = np.unique(series.quantile(np.linspace(0, 1, q + 1)).values)
    if len(edges) < 3:
        return None
    labels = [f"≤{edges[1]:g}"]
    labels += [f"{edges[i]:g}–{edges[i + 1]:g}" for i in range(1, len(edges) - 2)]
    labels += [f">{edges[-2]:g}"]
    return pd.cut(series, bins=edges, labels=labels, include_lowest=True)


def discretize(series: pd.Series, q: int = 5) -> pd.Series:
    """Tampilan kategorikal untuk variabel apa pun (kuantil untuk numerik kontinu)."""
    if pd.api.types.is_numeric_dtype(series) and series.nunique() > 12:
        grouped = quantile_groups(series, q)
        if grouped is not None:
            return grouped
        return (series > series.min()).map({True: "Di atas minimum", False: "Pada minimum"})
    return series.astype(str)


def cramers_v(x: pd.Series, y: pd.Series) -> float:
    """Kekuatan asosiasi antara dua variabel kategorikal, dari 0 sampai 1."""
    ct = pd.crosstab(x, y).values.astype(float)
    n = ct.sum()
    k = min(ct.shape) - 1
    if n == 0 or k < 1:
        return float("nan")
    expected = ct.sum(axis=1, keepdims=True) * ct.sum(axis=0, keepdims=True) / n
    chi2 = ((ct - expected) ** 2 / expected).sum()
    return float(np.sqrt(chi2 / (n * k)))


# ============================================================
# 6. KOMPONEN ANTARMUKA
# ============================================================
def page_header(title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="page-header"><h1 class="page-title">{title}</h1>'
        f'<p class="page-sub">{subtitle}</p></div>',
        unsafe_allow_html=True,
    )


def section(title: str, subtitle: str = "") -> None:
    sub = f'<p class="sec-sub">{subtitle}</p>' if subtitle else ""
    st.markdown(f'<div class="sec-title">{title}</div>{sub}', unsafe_allow_html=True)


def kpi(label: str, value: str, note: str = "", tone: str = "") -> None:
    st.markdown(
        f'<div class="kpi {tone}"><div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div><div class="kpi-note">{note}</div></div>',
        unsafe_allow_html=True,
    )


def callout(text: str, kind: str = "", title: str = "") -> None:
    head = f'<div class="callout-title">{title}</div>' if title else ""
    st.markdown(f'<div class="callout {kind}">{head}{text}</div>', unsafe_allow_html=True)


def note(text: str) -> None:
    st.markdown(f'<div class="note">{text}</div>', unsafe_allow_html=True)


def finding(title: str, text: str) -> None:
    st.markdown(
        f'<div class="finding"><div class="finding-title">{title}</div>'
        f'<div class="finding-text">{text}</div></div>',
        unsafe_allow_html=True,
    )


def empty_state(message: str) -> None:
    st.markdown(f'<div class="empty">{message}</div>', unsafe_allow_html=True)


def show_chart(fig: go.Figure) -> None:
    """Menampilkan grafik Plotly selebar kolom, kompatibel dengan versi Streamlit lama dan baru."""
    config = {"displayModeBar": False}
    try:
        st.plotly_chart(fig, width="stretch", theme=None, config=config)
    except Exception:
        st.plotly_chart(fig, use_container_width=True, theme=None, config=config)


def show_table(data: pd.DataFrame, **kwargs) -> None:
    try:
        st.dataframe(data, width="stretch", **kwargs)
    except Exception:
        st.dataframe(data, use_container_width=True, **kwargs)


def style_fig(fig: go.Figure, title: str, height: int = 380, xtitle: str | None = None,
              ytitle: str | None = None, legend: bool = True) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        height=height,
        title=dict(text=title, x=0, xanchor="left", font=dict(size=15, color=NAVY, family=FONT)),
        font=dict(family=FONT, size=12, color=MUTED),
        margin=dict(l=8, r=8, t=62, b=8),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1, title_text=""),
        hoverlabel=dict(bgcolor="white", font_size=12, font_family=FONT),
    )
    fig.update_xaxes(title_text=xtitle, showgrid=False, zeroline=False, linecolor=RULE, ticks="outside",
                     tickcolor=RULE)
    fig.update_yaxes(title_text=ytitle, gridcolor="#E8ECF1", zeroline=False, showline=False)
    return fig


def rate_chart(table: pd.DataFrame, col: str, title: str, xtitle: str, overall: float,
               height: int = 360) -> go.Figure:
    """Tingkat pembatalan per kelompok; batang lebih gelap berarti melebihi tingkat keseluruhan."""
    t = table.copy()
    colors = [NAVY if r > overall else STEEL for r in t["Rate"]]
    fig = go.Figure(
        go.Bar(
            x=t[col].astype(str),
            y=t["Rate"] * 100,
            marker_color=colors,
            text=[f"{r:.1%}" for r in t["Rate"]],
            textposition="outside",
            cliponaxis=False,
            customdata=np.column_stack([t["Reservations"], t["Canceled"]]),
            hovertemplate="<b>%{x}</b><br>Tingkat pembatalan: %{y:.1f}%<br>"
                          "Reservasi: %{customdata[0]:,}<br>Dibatalkan: %{customdata[1]:,}<extra></extra>",
        )
    )
    fig.add_hline(y=overall * 100, line_dash="dot", line_color=RED, line_width=1.5,
                  annotation_text=f"Keseluruhan {overall:.1%}", annotation_position="top right",
                  annotation_font=dict(color=RED, size=11))
    top = max(t["Rate"].max() * 100, overall * 100) if len(t) else 100
    fig.update_yaxes(range=[0, top * 1.2], ticksuffix="%")
    fig.update_xaxes(type="category")
    return style_fig(fig, title, height, xtitle, "Tingkat pembatalan", legend=False)


def render_rate_chart(frame: pd.DataFrame, col: str, title: str, xtitle: str, height: int = 360):
    """Agregasi, buang kelompok kecil, gambar grafik, dan kembalikan tabel untuk interpretasi."""
    full = rate_table(frame, col)
    table = full[full["Reservations"] >= MIN_GROUP].reset_index(drop=True)
    if table.empty:
        empty_state("Jumlah reservasi pada pilihan saat ini tidak cukup untuk menampilkan grafik ini.")
        return table
    show_chart(rate_chart(table, col, title, xtitle, float(frame["_canceled"].mean()), height))
    omitted = len(full) - len(table)
    if omitted:
        note(f"{omitted} kelompok dengan kurang dari {MIN_GROUP} reservasi tidak ditampilkan karena tingkat pembatalannya tidak andal.")
    return table


# ============================================================
# 7. HALAMAN: RINGKASAN EKSEKUTIF
# ============================================================
def page_overview(df: pd.DataFrame, summary: pd.DataFrame | None) -> None:
    n = len(df)
    canceled = int(df["_canceled"].sum())
    rate = canceled / n

    page_header(
        "Ringkasan Eksekutif",
        "Pembatalan reservasi pada dataset hotel yang disediakan: seberapa besar masalahnya, di mana "
        "pembatalan terkonsentrasi, dan seberapa baik model machine learning dapat mengantisipasinya.",
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kpi("Total reservasi", f"{n:,}", "Catatan pada dataset yang sudah dibersihkan", "navy")
    with c2:
        kpi("Reservasi dibatalkan", f"{canceled:,}", "Berlabel Canceled", "red")
    with c3:
        kpi("Tingkat pembatalan", pct(rate), f"Sekitar 1 dari {1 / rate:.0f} reservasi", "red")
    with c4:
        kpi("Tingkat reservasi berhasil", pct(1 - rate), f"{n - canceled:,} reservasi tidak dibatalkan", "green")

    # ----- temuan utama dihitung dari data -----
    lead = rate_table(df, "lead_band")
    seg = rate_table(df, "market_segment_type", MIN_GROUP)
    req = rate_table(df, "no_of_special_requests", MIN_GROUP).set_index("no_of_special_requests")["Rate"]
    guest = rate_table(df, "guest_type").set_index("guest_type")["Rate"]
    years = rate_table(df, "arrival_year").set_index("arrival_year")["Rate"]

    findings = []
    if len(lead) >= 2:
        findings.append(("Lead time paling tajam membedakan risiko",
                         f"Tingkat pembatalan bergerak dari {pct(lead['Rate'].iloc[0])} untuk reservasi yang dibuat 0–7 hari sebelumnya "
                         f"menjadi {pct(lead['Rate'].iloc[-1])} untuk yang dibuat lebih dari 180 hari sebelumnya."))
    if len(seg) >= 2:
        top = seg.loc[seg["Rate"].idxmax()]
        low = seg.loc[seg["Rate"].idxmin()]
        share = top["Reservations"] / n
        findings.append(("Saluran pemesanan berpengaruh",
                         f"Reservasi {top['market_segment_type']} mencakup {share:.0%} volume dan memiliki tingkat pembatalan "
                         f"tertinggi ({pct(top['Rate'])}); {low['market_segment_type']} terendah ({pct(low['Rate'])})."))
    if len(req) >= 2 and 0 in req.index and 1 in req.index:
        extra = f", dan {pct(req[2])} dengan dua permintaan" if 2 in req.index else ""
        findings.append(("Keterlibatan tamu menandakan stabilitas",
                         f"Reservasi tanpa permintaan khusus dibatalkan {pct(req[0])}, dibandingkan {pct(req[1])} "
                         f"dengan satu permintaan{extra}."))
    if len(guest) == 2:
        findings.append(("Tamu berulang jarang membatalkan",
                         f"Tamu berulang membatalkan {pct(guest['Tamu berulang'])} dibandingkan "
                         f"{pct(guest['Tamu baru'])} untuk tamu baru, meskipun tamu berulang hanya porsi kecil dari reservasi."))
    if len(years) == 2:
        ys = sorted(years.index)
        findings.append(("Tingkat pembatalan berbeda tajam menurut tahun",
                         f"Pembatalan sebesar {pct(years[ys[0]])} untuk kedatangan {ys[0]} dan {pct(years[ys[1]])} untuk kedatangan {ys[1]}, "
                         f"sehingga efek periode perlu dipertimbangkan sebelum membaca pola musiman."))
    if {"lead_time", "avg_price_per_room"}.issubset(df.columns):
        m1 = df.loc[df["_canceled"] == 1, "lead_time"].median()
        m0 = df.loc[df["_canceled"] == 0, "lead_time"].median()
        findings.append(("Reservasi yang dibatalkan dibuat lebih awal",
                         f"Median lead time adalah {m1:.0f} hari untuk reservasi yang dibatalkan, dibandingkan {m0:.0f} hari untuk yang tidak dibatalkan."))

    section("Temuan utama", "Pola deskriptif dari analisis eksploratif atas seluruh dataset.")
    for start in range(0, len(findings), 3):
        cols = st.columns(3)
        for col, (title, text) in zip(cols, findings[start:start + 3]):
            with col:
                finding(title, text)

    # ----- wawasan eksekutif -----
    section("Wawasan eksekutif")
    hot = df[(df["lead_time"] > 90) & (df["market_segment_type"] == "Online") & (df["no_of_special_requests"] == 0)]
    if len(hot) >= MIN_GROUP:
        hot_rate = hot["_canceled"].mean()
        hot_share = hot["_canceled"].sum() / canceled
        callout(
            f"Eksposur pembatalan terkonsentrasi, bukan tersebar merata. Reservasi Online dengan lead time lebih dari "
            f"90 hari dan tanpa permintaan khusus mencakup {len(hot) / n:.0%} dari seluruh reservasi, tetapi dibatalkan "
            f"<b>{pct(hot_rate)}</b> dan menyumbang <b>{pct(hot_share, 0)}</b> dari seluruh pembatalan. "
            f"Atribut-atribut ini layak menjadi kandidat pemantauan lebih ketat, peninjauan kebijakan deposit atau tarif, "
            f"dan pendekatan yang terarah. Namun data hanya menunjukkan asosiasi, bukan sebab-akibat: intervensi apa pun "
            f"perlu diuji sebelum dianggap berhasil.",
            title="Di mana eksposur berada",
        )
    else:
        callout("Pembatalan bervariasi cukup besar menurut lead time, saluran pemesanan, dan perilaku tamu. "
                "Ini adalah asosiasi dalam data dan tidak menunjukkan sebab-akibat.", title="Di mana eksposur berada")

    if summary is not None and {"model", "evaluation", "roc_auc_mean"}.issubset(summary.columns):
        best_row = summary.groupby("model")["roc_auc_mean"].mean().idxmax()
        rows = summary[summary["model"] == best_row]
        parts = "; ".join(f"{r['evaluation']}: ROC-AUC {r['roc_auc_mean']:.3f}, sensitivitas {r['sensitivity_mean']:.3f}, "
                          f"spesifisitas {r['specificity_mean']:.3f}" for _, r in rows.iterrows())
        callout(f"{best_row} memiliki rata-rata ROC-AUC tertinggi pada kedua protokol evaluasi. {parts}. "
                f"Lihat halaman Performa Model untuk perbandingan lengkap.", "positive", "Performa prediktif")

    # ----- grafik pola -----
    section("Pola penting", "Batang yang lebih gelap melebihi tingkat pembatalan keseluruhan; garis putus-putus menandai tingkat tersebut.")
    left, right = st.columns(2)
    with left:
        render_rate_chart(df, "lead_band", "Tingkat pembatalan menurut lead time", "Lead time")
    with right:
        render_rate_chart(df, "market_segment_type", "Tingkat pembatalan menurut segmen pasar", "Segmen pasar")

    if "year_month" in df:
        monthly = df.groupby("year_month")["_canceled"].agg(Reservations="size", Rate="mean").reset_index()
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_bar(x=monthly["year_month"], y=monthly["Reservations"], name="Reservasi (sumbu kiri)",
                    marker_color="#DCE4EE", hovertemplate="%{x}<br>Reservasi: %{y:,}<extra></extra>",
                    secondary_y=False)
        fig.add_scatter(x=monthly["year_month"], y=monthly["Rate"] * 100, name="Tingkat pembatalan (sumbu kanan)",
                        mode="lines+markers", line=dict(color=NAVY, width=2.5), marker=dict(size=6),
                        hovertemplate="%{x}<br>Tingkat pembatalan: %{y:.1f}%<extra></extra>", secondary_y=True)
        fig.update_yaxes(title_text="Reservasi", secondary_y=False, showgrid=False)
        fig.update_yaxes(title_text="Tingkat pembatalan", ticksuffix="%", secondary_y=True, rangemode="tozero",
                         gridcolor="#E8ECF1")
        fig.update_xaxes(type="category", tickangle=-45)
        show_chart(style_fig(fig, "Volume reservasi dan tingkat pembatalan menurut bulan kedatangan", 400))
        peak = monthly.loc[monthly["Rate"].idxmax()]
        trough = monthly.loc[monthly["Rate"].idxmin()]
        note(f"Tingkat pembatalan per bulan kedatangan berkisar dari {pct(trough['Rate'])} ({trough['year_month']}) hingga "
             f"{pct(peak['Rate'])} ({peak['year_month']}). Dataset hanya mencakup {len(monthly)} bulan kalender, "
             f"sehingga musiman tidak dapat dipisahkan dari perubahan antar tahun.")


# ============================================================
# 8. HALAMAN: ANALISIS EKSPLORATIF
# ============================================================
def page_eda(df: pd.DataFrame) -> None:
    page_header(
        "Analisis Data Eksploratif",
        "Tingkat pembatalan menurut dimensi properti, pelanggan, waktu, dan musim. Gunakan filter untuk "
        "berfokus pada sebagian reservasi; setiap grafik dan pembacaan di bawahnya ikut berubah sesuai pilihan.",
    )

    f1, f2, f3 = st.columns(3)
    with f1:
        years = sorted(df["arrival_year"].unique().tolist())
        sel_years = st.multiselect("Tahun kedatangan", years, default=years)
    with f2:
        segs = sorted(df["market_segment_type"].unique().tolist())
        sel_segs = st.multiselect("Segmen pasar", segs, default=segs)
    with f3:
        rooms = sorted(df["room_type_reserved"].unique().tolist())
        sel_rooms = st.multiselect("Tipe kamar", rooms, default=rooms)

    view = df[df["arrival_year"].isin(sel_years) & df["market_segment_type"].isin(sel_segs)
              & df["room_type_reserved"].isin(sel_rooms)]
    if view.empty:
        empty_state("Tidak ada reservasi yang cocok dengan filter saat ini. Pilih setidaknya satu nilai pada setiap filter.")
        return

    overall = float(view["_canceled"].mean())
    k1, k2, k3 = st.columns(3)
    with k1:
        kpi("Reservasi dalam pilihan", f"{len(view):,}", f"{len(view) / len(df):.1%} dari dataset", "navy")
    with k2:
        kpi("Tingkat pembatalan", pct(overall), f"{int(view['_canceled'].sum()):,} dibatalkan", "red")
    with k3:
        kpi("Selisih dari seluruh dataset", f"{(overall - df['_canceled'].mean()) * 100:+.1f} poin",
            "Tingkat pada pilihan dikurangi tingkat keseluruhan")

    tabs = st.tabs(["Properti", "Pelanggan dan segmen", "Lead time dan harga", "Musiman", "Korelasi"])

    # ---- Properti ----
    with tabs[0]:
        left, right = st.columns([1, 1.2])
        with left:
            counts = view["booking_status"].value_counts().reindex(["Not Canceled", "Canceled"]).dropna()
            fig = go.Figure(go.Bar(
                y=[STATUS_ID[s] for s in counts.index], x=counts.values, orientation="h",
                marker_color=[STATUS_COLORS[s] for s in counts.index],
                text=[f"{v:,} ({v / len(view):.1%})" for v in counts.values], textposition="outside",
                cliponaxis=False, hovertemplate="%{y}: %{x:,}<extra></extra>"))
            fig.update_xaxes(range=[0, counts.max() * 1.3])
            show_chart(style_fig(fig, "Distribusi pembatalan", 330, "Reservasi", None, legend=False))
        with right:
            rooms_t = render_rate_chart(view, "room_type_reserved", "Tingkat pembatalan menurut tipe kamar", "Tipe kamar", 330)
        g = gap(rooms_t, "room_type_reserved")
        if g:
            callout(f"Di antara tipe kamar dengan volume cukup, pembatalan berkisar dari {pct(g[3])} ({g[2]}) hingga {pct(g[1])} ({g[0]}). "
                    f"Selisihnya {(g[1] - g[3]) * 100:.1f} poin persentase. Bandingkan dengan selisih pada lead time dan segmen pasar "
                    f"sebelum memprioritaskan tipe kamar, dan periksa volumenya terlebih dahulu karena tipe kamar kecil mudah menggeser tingkat pembatalan.",
                    title="Pembacaan")
        left, right = st.columns(2)
        with left:
            meal_t = render_rate_chart(view, "type_of_meal_plan", "Tingkat pembatalan menurut paket makan", "Paket makan")
        with right:
            park_t = render_rate_chart(view, "parking", "Tingkat pembatalan menurut kebutuhan parkir", "Tempat parkir")
        gm = gap(meal_t, "type_of_meal_plan")
        gp = gap(park_t, "parking")
        text = []
        if gm:
            text.append(f"Paket makan berkisar dari {pct(gm[3])} ({gm[2]}) hingga {pct(gm[1])} ({gm[0]}).")
        if gp:
            text.append(f"Kelompok dengan tingkat lebih tinggi adalah parkir \"{gp[0].lower()}\" ({pct(gp[1])}), dibandingkan {pct(gp[3])} untuk parkir \"{gp[2].lower()}\". "
                        f"Permintaan parkir bisa menandakan rencana perjalanan yang lebih pasti, tetapi data tidak dapat memastikan mekanisme tersebut.")
        if text:
            callout(" ".join(text), title="Pembacaan")

    # ---- Pelanggan & segmen ----
    with tabs[1]:
        left, right = st.columns(2)
        with left:
            seg_t = render_rate_chart(view, "market_segment_type", "Tingkat pembatalan menurut segmen pasar", "Segmen pasar")
        with right:
            guest_t = render_rate_chart(view, "guest_type", "Tingkat pembatalan menurut status tamu berulang", "Jenis tamu")
        gs = gap(seg_t, "market_segment_type")
        gg = gap(guest_t, "guest_type")
        text = []
        if gs:
            text.append(f"Segmen adalah pembeda yang kuat: {gs[0]} dibatalkan {pct(gs[1])} sedangkan {gs[2]} dibatalkan {pct(gs[3])}. "
                        f"Eksposur keseluruhan karenanya bergantung pada tingkat pembatalan tiap segmen sekaligus porsi volumenya.")
        if gg and len(guest_t) == 2:
            n_rep = int(guest_t.set_index("guest_type").loc["Tamu berulang", "Reservations"]) if "Tamu berulang" in set(guest_t["guest_type"]) else None
            n_text = f"{n_rep:,} reservasi" if n_rep is not None else "tidak tersedia"
            text.append(f"{gg[0]} membatalkan {pct(gg[1])} dibandingkan {pct(gg[3])} untuk {gg[2].lower()}; menginap berulang berasosiasi dengan "
                        f"pembatalan yang lebih rendah, dan kelompok tamu berulang kecil ({n_text}), "
                        f"sehingga kontribusinya terhadap total pembatalan kecil.")
        if text:
            callout(" ".join(text), title="Pembacaan")
        req_t = render_rate_chart(view, "no_of_special_requests", "Tingkat pembatalan menurut jumlah permintaan khusus",
                                  "Permintaan khusus", 340)
        gr = gap(req_t, "no_of_special_requests")
        if gr:
            callout(f"Pembatalan sebesar {pct(gr[1])} pada {gr[0]} permintaan khusus dan {pct(gr[3])} pada {gr[2]} permintaan khusus. "
                    f"Tamu yang mencantumkan permintaan mungkin lebih berkomitmen, sehingga jumlah permintaan dapat menjadi sinyal "
                    f"keterlibatan dini dalam pemantauan. Permintaan mencerminkan perilaku pemesanan; ini bukan tuas yang pasti "
                    f"menurunkan pembatalan.",
                    title="Pembacaan")

    # ---- Lead time & harga ----
    with tabs[2]:
        left, right = st.columns(2)
        with left:
            lead_t = render_rate_chart(view, "lead_band", "Tingkat pembatalan menurut lead time", "Lead time")
        with right:
            fig = go.Figure()
            for status in ["Not Canceled", "Canceled"]:
                sub = view[view["booking_status"] == status]
                fig.add_histogram(x=sub["lead_time"], name=STATUS_ID[status], histnorm="percent", xbins=dict(size=15),
                                  marker_color=STATUS_COLORS[status], opacity=0.65,
                                  hovertemplate="Lead time %{x} hari<br>%{y:.1f}% dari kelompok<extra></extra>")
            fig.update_layout(barmode="overlay")
            fig.update_yaxes(ticksuffix="%")
            show_chart(style_fig(fig, "Distribusi lead time menurut status reservasi", 360, "Lead time (hari)", "Porsi kelompok"))
        if len(lead_t) >= 2:
            first, last = lead_t.iloc[0], lead_t.iloc[-1]
            m1 = view.loc[view["_canceled"] == 1, "lead_time"].median()
            m0 = view.loc[view["_canceled"] == 0, "lead_time"].median()
            callout(f"Tingkat pembatalan bergerak dari {pct(first['Rate'])} ({first['lead_band']}) menjadi {pct(last['Rate'])} ({last['lead_band']}). "
                    f"Reservasi yang dibatalkan memiliki median lead time {m1:.0f} hari dibandingkan {m0:.0f} hari untuk sisanya. "
                    f"Rentang waktu yang lebih panjang memberi lebih banyak ruang bagi rencana untuk berubah, sehingga lead time menjadi "
                    f"kandidat sinyal untuk memprioritaskan reservasi yang perlu dipantau; ini adalah interpretasi, bukan sesuatu yang dibuktikan data.", title="Pembacaan")

        left, right = st.columns(2)
        with left:
            fig = go.Figure()
            for status in ["Not Canceled", "Canceled"]:
                sub = view[view["booking_status"] == status]
                fig.add_box(y=sub["avg_price_per_room"], name=STATUS_ID[status], marker_color=STATUS_COLORS[status],
                            boxpoints=False, hovertemplate="%{y:.2f}<extra></extra>")
            show_chart(style_fig(fig, "Harga rata-rata kamar menurut status reservasi", 380, None, "Harga rata-rata per kamar", legend=False))
        with right:
            pivot = view.pivot_table(index="market_segment_type", columns="lead_band", values="_canceled",
                                     aggfunc="mean", observed=False)
            counts = view.pivot_table(index="market_segment_type", columns="lead_band", values="_canceled",
                                      aggfunc="size", observed=False)
            pivot = pivot.where(counts >= MIN_GROUP)
            fig = go.Figure(go.Heatmap(
                z=pivot.values, x=[str(c) for c in pivot.columns], y=pivot.index.tolist(),
                colorscale=[[0, "#FFFFFF"], [1, NAVY]], zmin=0, zmax=1, texttemplate="%{z:.0%}",
                hoverongaps=False, colorbar=dict(title="Tingkat", tickformat=".0%"),
                hovertemplate="%{y}, %{x}<br>Tingkat pembatalan: %{z:.1%}<extra></extra>"))
            show_chart(style_fig(fig, "Tingkat pembatalan: segmen menurut lead time", 380, "Lead time", None, legend=False))
        p1 = view.loc[view["_canceled"] == 1, "avg_price_per_room"].median()
        p0 = view.loc[view["_canceled"] == 0, "avg_price_per_room"].median()
        callout(f"Median harga adalah {p1:,.2f} untuk reservasi dibatalkan dan {p0:,.2f} untuk yang tidak dibatalkan "
                f"(selisih relatif {(p1 / p0 - 1) * 100:+.1f}%). Pada peta panas, bacalah sepanjang baris untuk melihat efek lead time "
                f"di dalam satu segmen, dan sepanjang kolom untuk melihat efek segmen di dalam satu rentang lead time; jika pola bertahan "
                f"di setiap baris, lead time bukan sekadar pengganti saluran pemesanan. Sel dengan kurang dari {MIN_GROUP} reservasi dikosongkan.", title="Pembacaan")

    # ---- Musiman ----
    with tabs[3]:
        monthly = view.groupby("year_month")["_canceled"].agg(Reservations="size", Rate="mean").reset_index()
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_bar(x=monthly["year_month"], y=monthly["Reservations"], name="Reservasi (sumbu kiri)",
                    marker_color="#DCE4EE", secondary_y=False,
                    hovertemplate="%{x}<br>Reservasi: %{y:,}<extra></extra>")
        fig.add_scatter(x=monthly["year_month"], y=monthly["Rate"] * 100, name="Tingkat pembatalan (sumbu kanan)",
                        mode="lines+markers", line=dict(color=NAVY, width=2.5), secondary_y=True,
                        hovertemplate="%{x}<br>Tingkat pembatalan: %{y:.1f}%<extra></extra>")
        fig.update_yaxes(title_text="Reservasi", secondary_y=False, showgrid=False)
        fig.update_yaxes(title_text="Tingkat pembatalan", ticksuffix="%", secondary_y=True, rangemode="tozero",
                         gridcolor="#E8ECF1")
        fig.update_xaxes(type="category", tickangle=-45)
        show_chart(style_fig(fig, "Linimasa bulanan volume dan tingkat pembatalan", 400))

        pivot = view.pivot_table(index="arrival_year", columns="arrival_month", values="_canceled", aggfunc="mean")
        counts = view.pivot_table(index="arrival_year", columns="arrival_month", values="_canceled", aggfunc="size")
        pivot = pivot.reindex(columns=range(1, 13)).where(counts.reindex(columns=range(1, 13)) >= MIN_GROUP)
        zmax = float(np.nanmax(pivot.values)) if pivot.size and not np.all(np.isnan(pivot.values)) else 0.6
        fig = go.Figure(go.Heatmap(
            z=pivot.values, x=[calendar.month_abbr[m] for m in pivot.columns], y=[str(y) for y in pivot.index],
            colorscale=[[0, "#FFFFFF"], [1, NAVY]], zmin=0, zmax=max(0.6, zmax),
            texttemplate="%{z:.0%}", hoverongaps=False, colorbar=dict(title="Tingkat", tickformat=".0%"),
            hovertemplate="%{y} %{x}<br>Tingkat pembatalan: %{z:.1%}<extra></extra>"))
        show_chart(style_fig(fig, "Tingkat pembatalan menurut bulan dan tahun kedatangan", 260, None, None, legend=False))
        if len(monthly) >= 2:
            peak = monthly.loc[monthly["Rate"].idxmax()]
            low = monthly.loc[monthly["Rate"].idxmin()]
            callout(f"Tingkat pembatalan bulanan berkisar dari {pct(low['Rate'])} ({low['year_month']}) hingga {pct(peak['Rate'])} "
                    f"({peak['year_month']}). Bulan tanpa sel berarti tidak ada kedatangan atau kurang dari {MIN_GROUP} reservasi. Cakupan "
                    f"pada tahun pertama tidak lengkap dan seluruh periode kurang dari dua tahun, sehingga efek bulan dalam setahun "
                    f"bercampur dengan perubahan antar tahun. Anggap pembacaan musiman bersifat sementara dan jangan memproyeksikan "
                    f"siklus musiman berulang hanya dari pola ini.", "caution", "Dibaca dengan hati-hati")

    # ---- Korelasi ----
    with tabs[4]:
        numeric = [c for c in ["no_of_adults", "no_of_children", "no_of_weekend_nights", "no_of_week_nights",
                               "required_car_parking_space", "lead_time", "arrival_month", "repeated_guest",
                               "no_of_previous_cancellations", "no_of_previous_bookings_not_canceled",
                               "avg_price_per_room", "no_of_special_requests"] if c in view.columns]
        target_label = "Dibatalkan (1/0)"
        corr_frame = view[numeric + ["_canceled"]].rename(columns={**{c: label_of(c) for c in numeric},
                                                                   "_canceled": target_label})
        corr_frame = corr_frame.loc[:, corr_frame.nunique() > 1]
        corr = corr_frame.corr()
        fig = go.Figure(go.Heatmap(
            z=corr.values, x=corr.columns, y=corr.columns, zmin=-1, zmax=1,
            colorscale=[[0, BLUE], [0.5, "#FFFFFF"], [1, RED]], texttemplate="%{z:.2f}", textfont=dict(size=10),
            colorbar=dict(title="r"), hovertemplate="%{y} / %{x}<br>Korelasi Pearson: %{z:.2f}<extra></extra>"))
        fig.update_yaxes(autorange="reversed")
        fig.update_xaxes(tickangle=-40)
        show_chart(style_fig(fig, "Matriks korelasi Pearson variabel numerik", 620, None, None, legend=False))
        if target_label in corr.columns:
            target = corr[target_label].drop(target_label)
            if not target.empty:
                strongest = target.abs().sort_values(ascending=False).index[:2]
                parts = ", ".join(f"{s} (r = {target[s]:+.2f})" for s in strongest)
                callout(f"Variabel numerik yang paling berkorelasi linear dengan pembatalan adalah {parts}. Korelasi hanya menangkap "
                        f"hubungan linear; variabel seperti permintaan khusus dan lead time juga memiliki pola non-linear "
                        f"yang terlihat pada tab sebelumnya. Korelasi tidak menunjukkan sebab-akibat.", title="Pembacaan")


# ============================================================
# 9. HALAMAN: PERFORMA MODEL
# ============================================================
METRICS = [("accuracy", "Akurasi"), ("sensitivity", "Sensitivitas (Recall)"),
           ("specificity", "Spesifisitas"), ("roc_auc", "ROC-AUC")]


def scorecard_html(perf: pd.DataFrame) -> str:
    best = {m: perf[f"{m}_mean"].idxmax() for m, _ in METRICS}
    head = "".join(f"<th>{lab}</th>" for _, lab in METRICS)
    rows = ""
    for idx, r in perf.iterrows():
        cells = ""
        for m, _ in METRICS:
            cls = "best" if idx == best[m] else ""
            cells += (f'<td class="{cls}">{r[f"{m}_mean"]:.4f} <span class="sd">± {r[f"{m}_std"]:.4f}</span></td>')
        rows += f'<tr><td class="name">{html.escape(str(r["model"]))}</td>{cells}</tr>'
    return f'<table class="mt"><thead><tr><th>Model</th>{head}</tr></thead><tbody>{rows}</tbody></table>'


def page_models(summary: pd.DataFrame | None, holdout: pd.DataFrame | None, cv: pd.DataFrame | None,
                meta: dict) -> None:
    page_header(
        "Perbandingan Performa Model",
        "Logistic Regression, Random Forest, dan XGBoost dievaluasi dengan repeated holdout dan "
        "stratified 10-fold cross-validation. Seluruh angka dibaca langsung dari file evaluasi yang disediakan.",
    )
    required = {"model", "evaluation"} | {f"{m}_{s}" for m, _ in METRICS for s in ("mean", "std")}
    if summary is None or not required.issubset(summary.columns):
        empty_state("File model_comparison_summary.csv tidak ditemukan atau kolomnya tidak sesuai. "
                    "Letakkan file tersebut di folder yang sama dengan app.py untuk mengaktifkan halaman ini.")
        return

    protocols = summary["evaluation"].dropna().unique().tolist()
    protocol = st.radio("Protokol evaluasi", protocols, horizontal=True)
    perf = summary[summary["evaluation"] == protocol].reset_index(drop=True)
    detail = cv if "fold" in protocol.lower() or "cv" in protocol.lower() else holdout
    unit = "fold" if detail is cv else "ulangan"

    best_idx = perf["roc_auc_mean"].idxmax()
    best = perf.loc[best_idx]
    wins = sum(1 for m, _ in METRICS if perf[f"{m}_mean"].idxmax() == best_idx)
    n_runs = int(detail.groupby("model").size().max()) if detail is not None and "model" in detail else None
    runs_text = f" Setiap model dievaluasi pada {n_runs} {unit}." if n_runs else ""

    callout(f"<b>{best['model']}</b> menempati peringkat pertama pada ROC-AUC ({best['roc_auc_mean']:.4f} ± {best['roc_auc_std']:.4f}) "
            f"dan unggul pada {wins} dari 4 metrik di bawah {protocol}.{runs_text} Peringkat ditentukan berdasarkan rata-rata ROC-AUC, "
            f"ukuran yang tidak bergantung pada ambang klasifikasi tentang seberapa baik model mengurutkan reservasi yang dibatalkan "
            f"di atas yang tidak dibatalkan.",
            "positive", "Model berperforma terbaik")
    deployed = meta.get("best_model_name")
    if deployed:
        if deployed == best["model"]:
            note(f"Model yang dipakai di model_metadata.json ({deployed}) sesuai dengan model peringkat teratas pada evaluasi ini.")
        else:
            callout(f"Model yang dipakai di model_metadata.json adalah {deployed}, berbeda dari model peringkat teratas "
                    f"pada evaluasi ini ({best['model']}).", "caution")

    section("Kartu skor performa", "Rata-rata ± simpangan baku antar ulangan. Sel berlatar menandai model terbaik pada tiap metrik.")
    st.markdown(scorecard_html(perf), unsafe_allow_html=True)
    note("Sensitivitas adalah porsi reservasi yang dibatalkan dan berhasil dikenali (kelas positif: Canceled). "
         "Spesifisitas adalah porsi reservasi yang tidak dibatalkan dan berhasil dikenali.")

    left, right = st.columns([1.25, 1])
    with left:
        fig = go.Figure()
        labels = [lab for _, lab in METRICS]
        for _, r in perf.iterrows():
            fig.add_scatter(
                x=labels, y=[r[f"{m}_mean"] for m, _ in METRICS], name=r["model"], mode="markers",
                marker=dict(size=13, color=MODEL_COLORS.get(r["model"], STEEL)),
                error_y=dict(type="data", array=[r[f"{m}_std"] for m, _ in METRICS], thickness=1.5, width=4),
                hovertemplate="<b>" + str(r["model"]) + "</b><br>%{x}: %{y:.4f}<extra></extra>")
        fig.update_yaxes(range=[0.5, 1.0], tickformat=".2f")
        show_chart(style_fig(fig, "Rata-rata performa per metrik (batang galat: ±1 SD)", 400, None, "Skor"))
    with right:
        fig = go.Figure()
        for _, r in perf.iterrows():
            fig.add_scatter(
                x=[r["specificity_mean"]], y=[r["sensitivity_mean"]], name=r["model"], mode="markers+text",
                text=[r["model"]], textposition="top center",
                marker=dict(size=16, color=MODEL_COLORS.get(r["model"], STEEL)),
                hovertemplate="<b>" + str(r["model"]) + "</b><br>Spesifisitas: %{x:.4f}<br>Sensitivitas: %{y:.4f}<extra></extra>")
        fig.update_xaxes(range=[0.85, 1.0], tickformat=".2f", showgrid=True, gridcolor="#E8ECF1")
        fig.update_yaxes(range=[0.55, 0.85], tickformat=".2f")
        show_chart(style_fig(fig, "Sensitivitas versus spesifisitas", 400, "Spesifisitas", "Sensitivitas", legend=False))

    gaps = (perf["specificity_mean"] - perf["sensitivity_mean"]).min()
    ranked = perf.sort_values("roc_auc_mean", ascending=False).reset_index(drop=True)
    margin = ranked.loc[0, "roc_auc_mean"] - ranked.loc[1, "roc_auc_mean"] if len(ranked) > 1 else 0
    max_sd = float(perf["roc_auc_std"].max())
    sd_text = (f"selisih yang lebih besar daripada simpangan baku antar ulangan terbesar ({max_sd:.4f})"
               if margin > max_sd else "selisih yang masih dalam rentang variasi antar ulangan, sehingga peringkatnya kurang tegas")
    sens_text = (f"Pada setiap model, spesifisitas lebih tinggi daripada sensitivitas (selisih terkecil {gaps:.3f}): model lebih baik "
                 f"mengenali reservasi yang akan dipenuhi daripada menangkap setiap pembatalan. "
                 if gaps > 0 else "Spesifisitas tidak lebih tinggi daripada sensitivitas pada setiap model. ")
    callout(f"Model teratas unggul dari peringkat kedua ({ranked.loc[1, 'model'] if len(ranked) > 1 else 'n/a'}) sebesar {margin:.4f} ROC-AUC, "
            f"{sd_text}. {sens_text}Untuk pengelolaan pembatalan, sensitivitas perlu ditimbang terhadap biaya alarm palsu.",
            title="Pembacaan")

    section("Stabilitas antar ulangan", "Sebaran skor tiap model pada setiap ulangan atau fold.")
    if detail is None or not {"model"}.issubset(detail.columns):
        empty_state("File detail untuk protokol ini tidak ditemukan, sehingga hasil per ulangan tidak dapat ditampilkan.")
    else:
        metric_key = st.selectbox("Metrik", [m for m, _ in METRICS], index=3, format_func=dict(METRICS).get)
        left, right = st.columns([1.2, 1])
        with left:
            fig = go.Figure()
            for model_name in perf["model"]:
                sub = detail[detail["model"] == model_name]
                fig.add_box(y=sub[metric_key], name=model_name, boxpoints="all", jitter=0.4, pointpos=0,
                            marker=dict(color=MODEL_COLORS.get(model_name, STEEL), size=6),
                            line=dict(color=MODEL_COLORS.get(model_name, STEEL)),
                            fillcolor="rgba(0,0,0,0)",
                            hovertemplate=f"{model_name}<br>%{{y:.4f}}<extra></extra>")
            show_chart(style_fig(fig, f"{dict(METRICS)[metric_key]} pada setiap {unit}", 380, None,
                                 dict(METRICS)[metric_key], legend=False))
        with right:
            fig = go.Figure()
            for proto, symbol in zip(protocols, ["circle", "diamond", "square", "triangle-up"]):
                sub = summary[summary["evaluation"] == proto]
                fig.add_scatter(
                    x=sub["model"], y=sub[f"{metric_key}_mean"], name=proto, mode="markers",
                    marker=dict(size=12, symbol=symbol, color=BLUE if symbol == "circle" else ORANGE),
                    error_y=dict(type="data", array=sub[f"{metric_key}_std"], thickness=1.3, width=4),
                    hovertemplate="%{x}<br>" + proto + ": %{y:.4f}<extra></extra>")
            show_chart(style_fig(fig, "Konsistensi antar protokol evaluasi", 380, None,
                                 dict(METRICS)[metric_key]))
        spread = detail.groupby("model")[metric_key].agg(["mean", "std", "min", "max"])
        same_rank = all(
            perf.sort_values("roc_auc_mean")["model"].tolist() ==
            summary[summary["evaluation"] == p].sort_values("roc_auc_mean")["model"].tolist()
            for p in protocols)
        callout("Model mempertahankan urutan ROC-AUC yang sama pada kedua protokol, sehingga kesimpulan tidak bergantung pada satu "
                "skema evaluasi tertentu. Bandingkan lebar kotak dengan selisih antar model untuk menilai kestabilan setiap hasil."
                if same_rank else
                "Urutan model berbeda antar protokol; interpretasikan perbandingan ini dengan kehati-hatian tambahan.",
                title="Pembacaan")
        with st.expander("Lihat hasil per ulangan"):
            show_table(detail.round(4), hide_index=True)
        with st.expander("Statistik ringkas metrik terpilih"):
            show_table(spread.round(4).reset_index().rename(columns={"model": "Model", "mean": "Rata-rata", "std": "Simpangan baku",
                                                                    "min": "Minimum", "max": "Maksimum"}), hide_index=True)


# ============================================================
# 10. HALAMAN: FAKTOR PEMBATALAN
# ============================================================
def page_drivers(df: pd.DataFrame, meta: dict) -> None:
    page_header(
        "Faktor Pembatalan",
        "Apa saja yang berasosiasi dengan pembatalan. Asosiasi deskriptif berasal dari dataset itu sendiri; kepentingan "
        "berbasis model berasal dari model yang tersimpan. Keduanya tidak menunjukkan sebab-akibat.",
    )
    tabs = st.tabs(["Asosiasi deskriptif", "Kepentingan berbasis model"])

    candidates = [c for c in ["lead_time", "market_segment_type", "no_of_special_requests", "avg_price_per_room",
                              "repeated_guest", "arrival_year", "arrival_month", "no_of_previous_cancellations",
                              "no_of_previous_bookings_not_canceled", "room_type_reserved", "type_of_meal_plan",
                              "required_car_parking_space", "no_of_adults", "no_of_children",
                              "no_of_weekend_nights", "no_of_week_nights", "arrival_date"] if c in df.columns]

    v_col = "Asosiasi (Cramér's V)"
    with tabs[0]:
        section("Kekuatan asosiasi dengan pembatalan",
                "Cramér's V mengukur seberapa kuat suatu variabel berhubungan dengan hasil (0 = tidak ada, 1 = sempurna), "
                "dan berlaku untuk variabel kategorikal maupun numerik yang dikelompokkan. Variabel dengan banyak nilai dikelompokkan menjadi kuintil.")
        rows = []
        for feat in candidates:
            grouped = discretize(df[feat])
            v = cramers_v(grouped, df["_canceled"])
            tmp = df.assign(_g=grouped)
            tbl = rate_table(tmp, "_g", MIN_GROUP)
            g = gap(tbl, "_g")
            rows.append({"Variabel": label_of(feat), v_col: v,
                         "Kelompok dengan tingkat tertinggi": f"{g[0]} ({pct(g[1])})" if g else "—",
                         "Kelompok dengan tingkat terendah": f"{g[2]} ({pct(g[3])})" if g else "—"})
        assoc = pd.DataFrame(rows).dropna(subset=[v_col]).sort_values(v_col, ascending=False).reset_index(drop=True)
        plot = assoc.sort_values(v_col)
        fig = go.Figure(go.Bar(
            x=plot[v_col], y=plot["Variabel"], orientation="h",
            marker_color=[NAVY if i >= len(plot) - 3 else STEEL for i in range(len(plot))],
            text=[f"{v:.3f}" for v in plot[v_col]], textposition="outside", cliponaxis=False,
            hovertemplate="%{y}: V = %{x:.3f}<extra></extra>"))
        fig.update_xaxes(range=[0, plot[v_col].max() * 1.2])
        show_chart(style_fig(fig, "Asosiasi dengan pembatalan, tiga terkuat disorot",
                             max(420, 26 * len(plot) + 90), "Cramér's V", None, legend=False))
        top3 = assoc["Variabel"].head(3).tolist()
        if len(top3) == 3:
            callout(f"Asosiasi terkuat adalah dengan <b>{top3[0]}</b>, <b>{top3[1]}</b>, dan <b>{top3[2]}</b>. "
                    f"Kekuatan asosiasi menunjukkan seberapa baik suatu variabel memisahkan reservasi yang dibatalkan dari yang tidak "
                    f"dibatalkan dalam dataset ini; ini tidak menunjukkan bahwa mengubah variabel tersebut akan mengubah hasil. Beberapa variabel "
                    f"saling berhubungan (misalnya saluran pemesanan dan lead time), sehingga asosiasi masing-masing saling tumpang tindih.",
                    title="Pembacaan")
        show_table(assoc.assign(**{v_col: assoc[v_col].round(3)}), hide_index=True)
        note(f"Rentang tingkat pembatalan memakai kelompok dengan minimal {MIN_GROUP} reservasi.")

        section("Telaah satu variabel")
        c1, c2 = st.columns([2, 1])
        with c1:
            feat = st.selectbox("Variabel", candidates, format_func=label_of,
                                index=candidates.index("lead_time") if "lead_time" in candidates else 0)
        series = df[feat]
        grouped = None
        if pd.api.types.is_numeric_dtype(series) and series.nunique() > 12:
            with c2:
                q = st.slider("Jumlah kelompok", 3, 10, 6)
            grouped = quantile_groups(series, q)
        if grouped is None:
            grouped = series.astype(str) if not pd.api.types.is_numeric_dtype(series) else series
        work = df.assign(_g=grouped)
        tbl = rate_table(work, "_g")
        if pd.api.types.is_numeric_dtype(series) and series.nunique() <= 12:
            tbl = tbl.sort_values("_g").reset_index(drop=True)
        chart_tbl = tbl[tbl["Reservations"] >= MIN_GROUP]
        if chart_tbl.empty:
            empty_state("Tidak ada kelompok dengan jumlah reservasi yang cukup untuk menampilkan variabel ini.")
        else:
            show_chart(rate_chart(chart_tbl, "_g", f"Tingkat pembatalan menurut {label_of(feat).lower()}",
                                  label_of(feat), float(df["_canceled"].mean())))
            show_table(tbl.rename(columns={"_g": label_of(feat), "Reservations": "Reservasi", "Canceled": "Dibatalkan",
                                           "Rate": "Tingkat pembatalan"}).assign(
                **{"Tingkat pembatalan": lambda d: (d["Tingkat pembatalan"] * 100).round(1).astype(str) + "%"}),
                hide_index=True)
            note("Tingkat pembatalan = reservasi dibatalkan dibagi seluruh reservasi dalam kelompok. Rentang seperti 12–30 berarti (batas bawah, batas atas].")

    with tabs[1]:
        section("Kepentingan fitur berbasis model",
                "Bagaimana model yang tersimpan menggunakan inputnya. Ini adalah sifat model yang telah dilatih, bukan bukti efek sebab-akibat.")
        if not MODEL_PATH.exists():
            callout("File best_hotel_cancellation_model.joblib tidak ditemukan di samping app.py, sehingga kepentingan berbasis model tidak dapat ditampilkan. "
                    "Tidak ada nilai kepentingan yang diperkirakan atau diganti.", "caution", "File model tidak tersedia")
            return
        try:
            model = load_model()
        except Exception as exc:
            callout(f"Model yang tersimpan tidak dapat dimuat ({html.escape(type(exc).__name__)}). Periksa apakah versi scikit-learn pada "
                    f"requirements.txt sama dengan versi yang dipakai saat melatih model.", "alert", "Model tidak dapat dimuat")
            return
        result = extract_feature_importance(model)
        if result is None:
            callout("Model yang tersimpan tidak menyediakan skor kepentingan fitur (tidak ditemukan atribut kepentingan maupun koefisien). "
                    "Agar tidak menampilkan nilai yang tidak andal, tidak ada yang ditampilkan. Gunakan asosiasi deskriptif sebagai gantinya.",
                    "caution", "Kepentingan fitur tidak tersedia")
            return
        importance, method, aggregable = result
        st.markdown(f'<div class="note">Sumber: {html.escape(method)} ({html.escape(str(meta.get("best_model_name", "model yang digunakan")))}). '
                    f'Skor berada pada skala fitur hasil preprocessing.</div>', unsafe_allow_html=True)
        cat_feats = meta.get("raw_categorical_features", [])
        collapse = False
        if aggregable:
            collapse = st.toggle("Gabungkan kolom one-hot menjadi variabel aslinya", value=True)
        shown = importance.copy()
        if collapse:
            def parent(name: str) -> str:
                for c in cat_feats:
                    if name.startswith(c + "_"):
                        return c
                return name
            shown["Feature"] = shown["Feature"].map(parent)
            shown = shown.groupby("Feature", as_index=False)["Importance"].sum()
        shown = shown.sort_values("Importance", ascending=False)
        shown["Label"] = shown["Feature"].map(label_of)
        top_n = st.slider("Jumlah fitur yang ditampilkan", 5, max(5, min(25, len(shown))), min(12, len(shown))) if len(shown) > 5 else len(shown)
        top = shown.head(top_n).sort_values("Importance")
        fig = go.Figure(go.Bar(
            x=top["Importance"], y=top["Label"], orientation="h",
            marker_color=[NAVY if i >= len(top) - 3 else STEEL for i in range(len(top))],
            text=[f"{v:.3f}" for v in top["Importance"]], textposition="outside", cliponaxis=False,
            hovertemplate="%{y}: %{x:.4f}<extra></extra>"))
        fig.update_xaxes(range=[0, top["Importance"].max() * 1.2])
        show_chart(style_fig(fig, f"{top_n} fitur teratas model", max(360, 28 * top_n + 90), "Skor kepentingan", None, legend=False))
        lead_names = shown["Label"].head(3).tolist()
        callout(f"Model yang tersimpan paling banyak bergantung pada <b>{', '.join(lead_names)}</b>. Kepentingan menggambarkan seberapa besar model memakai "
                f"suatu fitur untuk memisahkan kelas; ini tidak menyatakan apakah fitur tersebut menaikkan atau menurunkan risiko pembatalan, dan fitur yang "
                f"saling berkorelasi dapat berbagi atau menyembunyikan kepentingan. Hanya artefak model yang digunakan yang tersedia, sehingga kepentingan untuk "
                f"dua model lainnya tidak ditampilkan.", title="Pembacaan")
        with st.expander("Bandingkan dengan asosiasi deskriptif"):
            note("Variabel yang berperingkat tinggi pada kedua tampilan (misalnya lead time) memiliki bukti yang lebih kuat sebagai informatif "
                 "dibandingkan variabel yang hanya muncul pada salah satunya.")


# ============================================================
# 11. HALAMAN: PUSAT PREDIKSI
# ============================================================
BINARY_YES_NO = {"required_car_parking_space", "repeated_guest"}
SLIDER_FEATURES = {"lead_time", "no_of_special_requests"}
FEATURE_HELP = {
    "lead_time": "Jumlah hari antara tanggal pemesanan dan tanggal kedatangan.",
    "avg_price_per_room": "Harga rata-rata per kamar (mata uang sesuai yang tercatat pada dataset).",
    "no_of_special_requests": "Jumlah permintaan khusus yang tercatat pada reservasi.",
    "repeated_guest": "Apakah tamu pernah menginap sebelumnya.",
    "required_car_parking_space": "Apakah tamu meminta tempat parkir.",
    "no_of_previous_cancellations": "Reservasi sebelumnya yang dibatalkan tamu ini.",
    "no_of_previous_bookings_not_canceled": "Reservasi sebelumnya yang tidak dibatalkan tamu ini.",
}
FORM_GROUPS = [
    ("Menginap dan tamu", ["no_of_adults", "no_of_children", "no_of_weekend_nights", "no_of_week_nights",
                           "required_car_parking_space"]),
    ("Waktu kedatangan", ["lead_time", "arrival_year", "arrival_month", "arrival_date"]),
    ("Riwayat tamu", ["repeated_guest", "no_of_previous_cancellations", "no_of_previous_bookings_not_canceled"]),
    ("Harga dan permintaan", ["avg_price_per_room", "no_of_special_requests"]),
    ("Saluran pemesanan dan produk", ["market_segment_type", "room_type_reserved", "type_of_meal_plan"]),
]
MONTH_ID = ["", "Januari", "Februari", "Maret", "April", "Mei", "Juni", "Juli", "Agustus",
            "September", "Oktober", "November", "Desember"]


def pred_widget(feature: str, meta: dict):
    defaults = meta.get("numeric_defaults", {})
    ranges = meta.get("numeric_minmax", {})
    integers = set(meta.get("integer_features", []))
    categories = meta.get("category_options", {})
    key, label, help_text = f"pred_{feature}", label_of(feature), FEATURE_HELP.get(feature)

    if feature in meta.get("raw_categorical_features", []):
        return st.selectbox(label, categories.get(feature, ["Unknown"]), key=key, help=help_text)

    limits = ranges.get(feature, {"min": 0, "max": 100})
    low, high = float(limits.get("min", 0)), float(limits.get("max", 100))
    if high <= low:
        high = low + 1
    default = float(np.clip(defaults.get(feature, low), low, high))
    lo, hi = int(np.floor(low)), int(np.ceil(high))

    if feature == "arrival_month":
        months = list(range(lo, hi + 1))
        return st.selectbox(label, months, index=months.index(int(round(default))),
                            format_func=lambda m: MONTH_ID[m], key=key)
    if feature == "arrival_year":
        years = list(range(lo, hi + 1))
        return st.selectbox(label, years, index=years.index(int(round(default))), key=key)
    if feature in BINARY_YES_NO and lo == 0 and hi == 1:
        return st.selectbox(label, [0, 1], index=int(round(default)),
                            format_func=lambda v: "Ya" if v else "Tidak", key=key, help=help_text)
    if feature in integers:
        value = int(np.clip(round(default), lo, hi))
        if feature in SLIDER_FEATURES:
            return st.slider(label, lo, hi, value, key=key, help=help_text)
        return st.number_input(label, min_value=lo, max_value=hi, value=value, step=1, key=key, help=help_text)
    return st.number_input(label, min_value=low, max_value=high, value=default, step=1.0, format="%.2f",
                           key=key, help=help_text)


def probability_panel(prob: float, threshold: float) -> None:
    canceled = prob >= threshold
    color = RED if canceled else GREEN
    status = "Prediksi: Dibatalkan" if canceled else "Prediksi: Tidak Dibatalkan"
    st.markdown(
        f'<div class="pcard"><div class="p-label">Estimasi probabilitas pembatalan</div>'
        f'<div class="p-value" style="color:{color}">{prob:.1%}</div>'
        f'<div class="p-status" style="color:{color}">{status}</div>'
        f'<div class="pbar"><div class="pbar-fill" style="width:{prob * 100:.1f}%;background:{color}"></div>'
        f'<div class="pbar-thr" style="left:{threshold * 100:.0f}%"></div></div>'
        f'<div class="pbar-scale"><span>0%</span><span>Ambang klasifikasi {threshold:.0%}</span><span>100%</span></div></div>',
        unsafe_allow_html=True,
    )


def history_context(df: pd.DataFrame, values: dict) -> pd.DataFrame:
    """Tingkat pembatalan historis untuk kelompok yang cocok dengan reservasi yang dimasukkan."""
    rows = []

    def add(name: str, shown: str, mask: pd.Series) -> None:
        n = int(mask.sum())
        if n >= MIN_GROUP:
            rows.append({"Atribut": name, "Reservasi ini": shown,
                         "Tingkat pembatalan historis": pct(df.loc[mask, "_canceled"].mean()),
                         "Reservasi serupa": f"{n:,}"})

    if "market_segment_type" in values:
        add("Segmen pasar", str(values["market_segment_type"]), df["market_segment_type"] == values["market_segment_type"])
    if "lead_time" in values:
        band = pd.cut([values["lead_time"]], bins=LEAD_BINS, labels=LEAD_LABELS)[0]
        add("Rentang lead time", str(band), df["lead_band"] == band)
    if "no_of_special_requests" in values:
        add("Permintaan khusus", str(values["no_of_special_requests"]), df["no_of_special_requests"] == values["no_of_special_requests"])
    if "repeated_guest" in values:
        add("Jenis tamu", "Tamu berulang" if values["repeated_guest"] else "Tamu baru", df["repeated_guest"] == values["repeated_guest"])
    if "room_type_reserved" in values:
        add("Tipe kamar", str(values["room_type_reserved"]), df["room_type_reserved"] == values["room_type_reserved"])
    return pd.DataFrame(rows)


def page_prediction(df: pd.DataFrame, meta: dict) -> None:
    page_header(
        "Pusat Prediksi",
        "Masukkan karakteristik sebuah reservasi untuk memperkirakan probabilitas pembatalannya dengan model yang tersimpan. "
        "Hasilnya adalah estimasi statistik, bukan kepastian.",
    )
    if not MODEL_PATH.exists() or not meta:
        callout("Model prediksi atau metadatanya tidak ditemukan. Letakkan best_hotel_cancellation_model.joblib dan "
                "model_metadata.json di folder yang sama dengan app.py.", "alert", "Prediksi tidak tersedia")
        return

    numeric_features = meta.get("raw_numeric_features", [])
    categorical_features = meta.get("raw_categorical_features", [])
    all_features = numeric_features + categorical_features
    grouped = {f for _, fs in FORM_GROUPS for f in fs}
    groups = [(name, [f for f in fs if f in all_features]) for name, fs in FORM_GROUPS]
    extra = [f for f in all_features if f not in grouped]
    if extra:
        groups.append(("Input lainnya", extra))

    left, right = st.columns([1.35, 1], gap="large")
    collected: dict = {}
    with left:
        with st.form("prediction_form"):
            first = True
            for name, feats in groups:
                if not feats:
                    continue
                st.markdown(f'<div class="form-group {"first" if first else ""}">{name}</div>', unsafe_allow_html=True)
                first = False
                cols = st.columns(2)
                for i, feat in enumerate(feats):
                    with cols[i % 2]:
                        collected[feat] = pred_widget(feat, meta)
            submitted = st.form_submit_button("Buat prediksi")

    with right:
        if not submitted:
            empty_state("Lengkapi detail reservasi lalu pilih <b>Buat prediksi</b>.<br>"
                        "Estimasi probabilitas, status prediksi, dan konteks pendukung akan muncul di sini.")
            return

        # Struktur input sama seperti aplikasi awal: fitur numerik lebih dulu, lalu kategorikal.
        values = {f: collected[f] for f in all_features if f in collected}
        if {"arrival_year", "arrival_month", "arrival_date"}.issubset(values):
            days = calendar.monthrange(int(values["arrival_year"]), int(values["arrival_month"]))[1]
            if values["arrival_date"] > days:
                st.warning("Tanggal kedatangan yang dipilih tidak ada pada bulan tersebut. Model tetap menghitung "
                           "hasil, tetapi periksa kembali tanggalnya.")
        try:
            model = load_model()
            model_input = make_model_features(pd.DataFrame([values]))
            proba = model.predict_proba(model_input)
            classes = list(getattr(model, "classes_", [0, 1]))
            idx = classes.index(1) if 1 in classes else (classes.index("Canceled") if "Canceled" in classes else 1)
            probability = float(proba[0, idx])
        except Exception as exc:
            callout("Model tidak dapat memproses input ini. Periksa apakah versi pustaka pada requirements.txt sama dengan "
                    "versi yang dipakai saat melatih model.", "alert", "Prediksi gagal")
            with st.expander("Detail teknis"):
                st.exception(exc)
            return

        threshold = 0.50
        probability_panel(probability, threshold)
        canceled = probability >= threshold
        close = abs(probability - threshold) <= 0.10
        explanation = (
            f"Model memperkirakan peluang <b>{probability:.1%}</b> bahwa reservasi ini dibatalkan, "
            f"{'sama dengan atau di atas' if canceled else 'di bawah'} ambang {threshold:.0%}, sehingga diklasifikasikan sebagai "
            f"<b>{'kemungkinan dibatalkan' if canceled else 'kemungkinan tidak dibatalkan'}</b>."
        )
        if close:
            explanation += " Estimasi ini berada dalam 10 poin persentase dari ambang, sehingga klasifikasinya kurang tegas."
        callout(explanation, "alert" if canceled else "positive", "Interpretasi")

    section("Konteks historis", "Tingkat pembatalan dalam dataset untuk reservasi yang memiliki satu atribut yang sama dengan reservasi ini. "
                                "Ini adalah konteks deskriptif, bukan penjelasan tentang bagaimana model sampai pada estimasinya.")
    context = history_context(df, values)
    if context.empty:
        empty_state("Reservasi serupa dalam dataset tidak cukup untuk memberikan konteks.")
    else:
        show_table(context, hide_index=True)
    y_min = int(meta.get("numeric_minmax", {}).get("arrival_year", {}).get("min", 0))
    y_max = int(meta.get("numeric_minmax", {}).get("arrival_year", {}).get("max", 0))
    note(f"Model yang digunakan: {html.escape(str(meta.get('best_model_name', 'model tersimpan')))}. Prediksi mengasumsikan reservasi baru mirip "
         f"dengan data pelatihan (tahun kedatangan {y_min}–{y_max}).")


# ============================================================
# 12. HALAMAN: PENJELAJAH DATA
# ============================================================
def page_explorer(df: pd.DataFrame) -> None:
    page_header(
        "Penjelajah Data",
        "Cari, saring, dan periksa catatan reservasi, definisi variabel, serta statistik deskriptif.",
    )
    display_cols = [c for c in df.columns if not c.startswith("_") and c not in {"lead_band", "year_month", "guest_type", "parking"}]
    raw = df[display_cols]

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kpi("Baris", f"{len(raw):,}", "Catatan reservasi", "navy")
    with c2:
        kpi("Kolom", f"{raw.shape[1]}", "Variabel termasuk hasil", "navy")
    with c3:
        kpi("Sel kosong", f"{int(raw.isna().sum().sum()):,}", "Pada seluruh kolom", "green" if raw.isna().sum().sum() == 0 else "orange")
    with c4:
        kpi("Baris duplikat", f"{int(raw.duplicated().sum()):,}", "Catatan yang identik sepenuhnya",
            "green" if raw.duplicated().sum() == 0 else "orange")

    tabs = st.tabs(["Telusuri dan saring", "Informasi kolom", "Statistik deskriptif"])

    with tabs[0]:
        f1, f2, f3 = st.columns(3)
        with f1:
            search = st.text_input("Cari ID reservasi", placeholder="mis. INN00123")
            statuses = st.multiselect("Status reservasi", ["Canceled", "Not Canceled"], default=["Canceled", "Not Canceled"],
                                      format_func=lambda s: STATUS_ID[s])
        with f2:
            segs = sorted(df["market_segment_type"].unique().tolist())
            sel_segs = st.multiselect("Segmen pasar", segs, default=segs)
            years = sorted(df["arrival_year"].unique().tolist())
            sel_years = st.multiselect("Tahun kedatangan", years, default=years)
        with f3:
            lo, hi = int(df["lead_time"].min()), int(df["lead_time"].max())
            lead_range = st.slider("Lead time (hari)", lo, hi, (lo, hi))
            plo, phi = float(df["avg_price_per_room"].min()), float(df["avg_price_per_room"].max())
            price_range = st.slider("Harga rata-rata per kamar", plo, phi, (plo, phi))

        mask = (df["booking_status"].isin(statuses) & df["market_segment_type"].isin(sel_segs)
                & df["arrival_year"].isin(sel_years)
                & df["lead_time"].between(*lead_range) & df["avg_price_per_room"].between(*price_range))
        if search and "booking_id" in df:
            mask &= df["booking_id"].astype(str).str.contains(search.strip(), case=False, na=False, regex=False)
        filtered = raw[mask]

        a, b = st.columns([3, 1])
        with a:
            if len(filtered):
                st.markdown(f"**{len(filtered):,}** reservasi cocok, tingkat pembatalan "
                            f"**{pct(df.loc[mask, '_canceled'].mean())}**.")
            else:
                st.markdown("**0** reservasi cocok.")
        with b:
            rows = st.selectbox("Baris yang ditampilkan", [50, 100, 250, 500], index=1)
        if filtered.empty:
            empty_state("Tidak ada reservasi yang cocok dengan filter ini. Perluas rentang atau hapus kata pencarian.")
        else:
            show_table(filtered.head(rows), hide_index=True, height=420)
            note(f"Menampilkan {min(rows, len(filtered)):,} baris pertama dari {len(filtered):,} baris yang cocok agar halaman tetap responsif.")

    with tabs[1]:
        info = pd.DataFrame({
            "Variabel": display_cols,
            "Deskripsi": [FEATURE_DESCRIPTIONS.get(c, "—") for c in display_cols],
            "Tipe": [str(raw[c].dtype) for c in display_cols],
            "Nilai unik": [int(raw[c].nunique()) for c in display_cols],
            "Kosong": [int(raw[c].isna().sum()) for c in display_cols],
            "Rentang atau paling sering": [
                f"{raw[c].min():g} sampai {raw[c].max():g}" if pd.api.types.is_numeric_dtype(raw[c])
                else (str(raw[c].mode().iat[0]) if raw[c].nunique() < len(raw) else "Semua berbeda")
                for c in display_cols],
        })
        show_table(info, hide_index=True)

    with tabs[2]:
        numeric_cols = [c for c in display_cols if pd.api.types.is_numeric_dtype(raw[c])]
        st.markdown("**Variabel numerik**")
        desc = raw[numeric_cols].describe().T.round(2).reset_index()
        desc.columns = ["Variabel", "Jumlah", "Rata-rata", "Simpangan baku", "Minimum", "Q1 (25%)", "Median", "Q3 (75%)", "Maksimum"]
        show_table(desc, hide_index=True)
        cat_cols = [c for c in display_cols if c not in numeric_cols and c != "booking_id"]
        if cat_cols:
            choice = st.selectbox("Variabel kategorikal", cat_cols, format_func=label_of)
            counts = raw[choice].value_counts().rename_axis(label_of(choice)).reset_index(name="Reservasi")
            counts["Porsi"] = (counts["Reservasi"] / len(raw) * 100).round(1).astype(str) + "%"
            show_table(counts, hide_index=True)


# ============================================================
# 13. HALAMAN: METODOLOGI
# ============================================================
def page_methodology(df: pd.DataFrame, meta: dict, summary, holdout, cv) -> None:
    page_header(
        "Metodologi",
        "Bagaimana analisis ini dibangun, hanya dengan informasi yang terdokumentasi pada file proyek yang disediakan. "
        "Rincian yang ditentukan di notebook pelatihan tetapi tidak ada pada file ini ditandai, bukan diasumsikan.",
    )

    section("Alur kerja analitik")
    steps = [
        ("Data", "Dataset reservasi yang sudah dibersihkan dengan hasil biner: Canceled atau Not Canceled."),
        ("Preprocessing", "Input numerik dan kategorikal mentah diteruskan ke langkah preprocessing pada pipeline yang tersimpan."),
        ("Rekayasa fitur", "Total malam, total tamu, dan pengodean siklik bulan kedatangan diturunkan."),
        ("Evaluasi", "Repeated holdout dan stratified 10-fold cross-validation untuk setiap model."),
        ("Pemilihan", "Model terbaik dipilih dari hasil evaluasi dan disimpan untuk digunakan."),
    ]
    cols = st.columns(len(steps))
    for i, (col, (title, text)) in enumerate(zip(cols, steps), start=1):
        with col:
            st.markdown(f'<div class="step"><div class="step-n">{i}</div><div class="step-t">{title}</div>'
                        f'<div class="step-d">{text}</div></div>', unsafe_allow_html=True)

    section("Dataset")
    years = sorted(df["arrival_year"].unique().tolist()) if "arrival_year" in df else []
    helper_cols = {"lead_band", "year_month", "guest_type", "parking"}
    n_vars = df.shape[1] - sum(c.startswith("_") or c in helper_cols for c in df.columns)
    n_missing = int(df.drop(columns=[c for c in df.columns if c.startswith("_")]).isna().sum().sum())
    st.markdown(
        f"Dataset berisi **{len(df):,} reservasi** dan **{n_vars} variabel**. "
        f"Variabel hasilnya adalah `booking_status` (kelas positif: **{meta.get('positive_class', 'Canceled')}**). "
        f"Kedatangan mencakup tahun {', '.join(map(str, years))}, dan file ini memuat "
        f"{n_missing:,} nilai kosong.")

    section("Preprocessing data dan fitur")
    num = meta.get("raw_numeric_features", [])
    cat = meta.get("raw_categorical_features", [])
    st.markdown(f"**Input numerik mentah ({len(num)}):** " + ", ".join(f"`{c}`" for c in num))
    st.markdown(f"**Input kategorikal mentah ({len(cat)}):** " + ", ".join(f"`{c}`" for c in cat))
    st.markdown("**Fitur turunan yang diterapkan sebelum model** (diimplementasikan pada `make_model_features`, tidak diubah dari aplikasi awal):")
    st.markdown(
        "- `total_nights` = malam akhir pekan + malam hari kerja\n"
        "- `total_guests` = dewasa + anak-anak\n"
        "- `arrival_month_sin` dan `arrival_month_cos` = pengodean siklik bulan kedatangan, `sin(2π(bulan−1)/12)` dan `cos(2π(bulan−1)/12)`; kolom mentah `arrival_month` kemudian dihapus")
    note("Proses penskalaan dan pengodean yang tepat di dalam langkah preprocessing pada pipeline tersimpan ditentukan di notebook pelatihan, yang tidak termasuk dalam file yang disediakan.")
    if MODEL_PATH.exists():
        with st.expander("Struktur pipeline tersimpan"):
            try:
                model = load_model()
                if hasattr(model, "steps"):
                    show_table(pd.DataFrame([{"Langkah": n, "Komponen": type(s).__name__} for n, s in model.steps]),
                               hide_index=True)
                else:
                    st.write(type(model).__name__)
            except Exception as exc:
                st.write(f"Model tidak dapat diperiksa ({type(exc).__name__}).")

    section("Pengembangan dan evaluasi model")
    st.markdown("Tiga pengklasifikasi dibandingkan: **Logistic Regression**, **Random Forest**, dan **XGBoost**. "
                f"Model yang dipilih untuk digunakan pada metadata adalah **{meta.get('best_model_name', 'tidak ditentukan')}**. "
                "Hyperparameter dan prosedur tuning ditentukan di notebook pelatihan dan tidak direproduksi di sini.")
    parts = []
    if holdout is not None and "model" in holdout:
        parts.append(f"- **Repeated holdout:** {int(holdout.groupby('model').size().max())} evaluasi latih-uji berulang per model.")
    if cv is not None and "model" in cv:
        parts.append(f"- **Stratified 10-fold cross-validation:** {int(cv.groupby('model').size().max())} fold per model, dengan proporsi kelas yang terjaga pada setiap fold.")
    if parts:
        st.markdown("\n".join(parts))
    note("Proporsi data yang disisihkan pada setiap ulangan tidak tercatat pada file yang disediakan.")

    section("Metrik evaluasi")
    metric_rows = pd.DataFrame([
        {"Metrik": "Akurasi", "Definisi": "Prediksi benar ÷ seluruh prediksi", "Cara membaca": "Tingkat ketepatan keseluruhan; dapat menutupi ketidakseimbangan kelas"},
        {"Metrik": "Sensitivitas (Recall)", "Definisi": "Positif benar ÷ (positif benar + negatif palsu)", "Cara membaca": "Porsi pembatalan sebenarnya yang berhasil ditangkap model"},
        {"Metrik": "Spesifisitas", "Definisi": "Negatif benar ÷ (negatif benar + positif palsu)", "Cara membaca": "Porsi reservasi yang dipenuhi dan dikenali dengan benar"},
        {"Metrik": "ROC-AUC", "Definisi": "Luas di bawah kurva ROC", "Cara membaca": "Peluang bahwa reservasi dibatalkan acak diurutkan di atas reservasi tidak dibatalkan acak"},
    ])
    show_table(metric_rows, hide_index=True)

    section("Keterbatasan")
    callout("Dasbor ini melaporkan asosiasi statistik dan estimasi model. Pola yang terlihat tidak membuktikan efek sebab-akibat. "
            "Evaluasi memakai resampling di dalam data yang disediakan; performa pada reservasi masa depan, hotel lain, atau periode lain "
            "bisa berbeda. Data mencakup kurang dari dua tahun kalender, sehingga membatasi kesimpulan tentang musiman.", "caution")


# ============================================================
# 14. KERANGKA APLIKASI
# ============================================================
def main() -> None:
    raw = load_data()
    meta = load_metadata()
    summary = load_csv(str(SUMMARY_PATH))
    holdout = load_csv(str(HOLDOUT_PATH))
    cv = load_csv(str(CV_PATH))

    with st.sidebar:
        st.markdown('<div class="brand"><div class="brand-name"> Analisis Data Statistik </div>'
                    '<div class="brand-sub">Hotel Reservation Cancellation Analytics</div></div>', unsafe_allow_html=True)
        page = st.radio("Navigasi", PAGES, label_visibility="collapsed")
        n_text = f"{len(raw):,} reservasi" if raw is not None else "Dataset belum dimuat"
        # Daftar model diambil dari file evaluasi; urutan tampilan: Random Forest, Logistic Regression, XGBoost.
        preferred = ["Random Forest", "Logistic Regression", "XGBoost"]
        if summary is not None and "model" in summary.columns:
            found = summary["model"].dropna().unique().tolist()
            names = [m for m in preferred if m in found] + [m for m in found if m not in preferred]
        else:
            names = preferred
        compared_models = "<br>".join(html.escape(str(m)) for m in names)
        st.markdown(
            f'<div class="side-note"><b>Dataset</b><br>{n_text}<br><br>'
            f'<b>Model yang dibandingkan</b><br>{compared_models}<br><br>'
            f'<b>Model untuk prediksi</b><br>{html.escape(str(meta.get("best_model_name", "Tidak tersedia")))}<br><br>'
            f'Final Project, Analisis Data Statistik</div>', unsafe_allow_html=True)

    if raw is None:
        callout("File hotel_reservations_clean_dataset.csv tidak ditemukan. Letakkan di folder yang sama dengan app.py lalu muat ulang halaman.",
                "alert", "Dataset tidak ditemukan")
        st.stop()
    if "booking_status" not in raw.columns:
        callout("Dataset tidak memiliki kolom <code>booking_status</code> yang dibutuhkan dasbor ini.", "alert", "Dataset tidak valid")
        st.stop()

    df = prepare_data(raw)

    if page == "Ringkasan Eksekutif":
        page_overview(df, summary)
    elif page == "Analisis Eksploratif":
        page_eda(df)
    elif page == "Performa Model":
        page_models(summary, holdout, cv, meta)
    elif page == "Faktor Pembatalan":
        page_drivers(df, meta)
    elif page == "Pusat Prediksi":
        page_prediction(df, meta)
    elif page == "Penjelajah Data":
        page_explorer(df)
    else:
        page_methodology(df, meta, summary, holdout, cv)

    st.markdown("<hr style='border:0;border-top:1px solid #D9E0E8;margin-top:3rem'>", unsafe_allow_html=True)
    st.caption("StayWise: Analitik Pembatalan Reservasi Hotel. Temuan menggambarkan asosiasi pada data yang disediakan dan tidak menunjukkan sebab-akibat.")


main()
