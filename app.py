"""
StayWise | Hotel Reservation Cancellation Analytics
====================================================
Files required in the same folder as app.py:
  - hotel_reservations_clean_dataset.csv
  - model_metadata.json
  - best_hotel_cancellation_model.joblib
  - model_comparison_summary.csv
  - repeated_holdout_detail.csv
  - 10_fold_cv_detail.csv

All evaluation numbers are read from the supplied CSV files. Nothing in this
file hardcodes or estimates model performance.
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
# 1. CONFIGURATION
# ============================================================
APP_DIR = Path(__file__).parent
DATA_PATH = APP_DIR / "hotel_reservations_clean_dataset.csv"
MODEL_PATH = APP_DIR / "best_hotel_cancellation_model.joblib"
METADATA_PATH = APP_DIR / "model_metadata.json"
SUMMARY_PATH = APP_DIR / "model_comparison_summary.csv"
HOLDOUT_PATH = APP_DIR / "repeated_holdout_detail.csv"
CV_PATH = APP_DIR / "10_fold_cv_detail.csv"

st.set_page_config(
    page_title="StayWise | Hotel Cancellation Analytics",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Palette: navy primary, blue accents, restrained status colours.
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

STATUS_COLORS = {"Canceled": RED, "Not Canceled": BLUE}
MODEL_COLORS = {"Logistic Regression": "#9AA8B8", "Random Forest": NAVY, "XGBoost": MID_BLUE}
FONT = "Inter, 'Segoe UI', Helvetica, Arial, sans-serif"
SERIF = "'Source Serif 4', Georgia, 'Times New Roman', serif"

PAGES = [
    "Executive Overview",
    "Exploratory Analysis",
    "Model Performance",
    "Cancellation Drivers",
    "Prediction Center",
    "Dataset Explorer",
    "Methodology",
]

LEAD_BINS = [-1, 7, 30, 90, 180, np.inf]
LEAD_LABELS = ["0–7 days", "8–30 days", "31–90 days", "91–180 days", "181+ days"]
MIN_GROUP = 30  # groups smaller than this are not charted as rates

FEATURE_LABELS = {
    "no_of_adults": "Adults",
    "no_of_children": "Children",
    "no_of_weekend_nights": "Weekend nights",
    "no_of_week_nights": "Week nights",
    "type_of_meal_plan": "Meal plan",
    "required_car_parking_space": "Parking space required",
    "room_type_reserved": "Room type",
    "lead_time": "Lead time (days)",
    "arrival_year": "Arrival year",
    "arrival_month": "Arrival month",
    "arrival_date": "Arrival day of month",
    "market_segment_type": "Market segment",
    "repeated_guest": "Repeated guest",
    "no_of_previous_cancellations": "Previous cancellations",
    "no_of_previous_bookings_not_canceled": "Previous bookings not canceled",
    "avg_price_per_room": "Average price per room",
    "no_of_special_requests": "Special requests",
    "total_nights": "Total nights",
    "total_guests": "Total guests",
    "arrival_month_sin": "Arrival month (sine)",
    "arrival_month_cos": "Arrival month (cosine)",
}

FEATURE_DESCRIPTIONS = {
    "booking_id": "Unique reservation identifier.",
    "no_of_adults": "Number of adults on the reservation.",
    "no_of_children": "Number of children on the reservation.",
    "no_of_weekend_nights": "Weekend nights (Saturday or Sunday) booked.",
    "no_of_week_nights": "Week nights (Monday to Friday) booked.",
    "type_of_meal_plan": "Meal plan selected with the reservation.",
    "required_car_parking_space": "1 if a parking space was requested, otherwise 0.",
    "room_type_reserved": "Anonymised room type code.",
    "lead_time": "Days between booking date and arrival date.",
    "arrival_year": "Year of arrival.",
    "arrival_month": "Month of arrival (1–12).",
    "arrival_date": "Day of the month of arrival.",
    "market_segment_type": "Booking channel or market segment.",
    "repeated_guest": "1 if the guest has stayed before, otherwise 0.",
    "no_of_previous_cancellations": "Prior bookings canceled by the guest.",
    "no_of_previous_bookings_not_canceled": "Prior bookings by the guest that were not canceled.",
    "avg_price_per_room": "Average price per room (currency not stated in the dataset).",
    "no_of_special_requests": "Number of special requests recorded.",
    "booking_status": "Outcome label: Canceled or Not Canceled.",
    "booking_status_binary": "Numeric outcome label: 1 = Canceled, 0 = Not Canceled.",
}

# ============================================================
# 2. DESIGN SYSTEM (CSS)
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

/* ---------- Page header ---------- */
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

/* ---------- Callouts & findings ---------- */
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

/* ---------- Tabs ---------- */
.stTabs [data-baseweb="tab-list"] {{ gap:1.7rem; border-bottom:1px solid {RULE}; }}
.stTabs [data-baseweb="tab"] {{ padding:.6rem 0; background:transparent; height:auto; }}
.stTabs [data-baseweb="tab"] p {{ font-weight:500; color:{MUTED}; font-size:.95rem; }}
.stTabs [aria-selected="true"] p {{ color:{NAVY}; font-weight:600; }}
.stTabs [data-baseweb="tab-highlight"] {{ background:{NAVY}; height:2px; }}

/* ---------- Forms & buttons ---------- */
div[data-testid="stForm"] {{ background:{PALE}; border:1px solid {RULE}; border-radius:3px; padding:1.3rem 1.4rem; }}
[data-testid="stFormSubmitButton"] button {{ background:{NAVY}; color:#FFFFFF; border:0; border-radius:3px;
    font-weight:600; width:100%; padding:.6rem 1rem; }}
[data-testid="stFormSubmitButton"] button:hover {{ background:{BLUE}; color:#FFFFFF; }}
.form-group {{ font-weight:600; color:{NAVY}; font-size:.95rem; border-bottom:1px solid {RULE};
    padding-bottom:.3rem; margin:1rem 0 .6rem; }}
.form-group.first {{ margin-top:0; }}

/* ---------- Model table ---------- */
table.mt {{ width:100%; border-collapse:collapse; font-size:.92rem; margin:.3rem 0 .4rem; }}
table.mt th {{ text-align:right; color:{MUTED}; font-weight:600; font-size:.8rem; padding:.6rem .8rem;
    border-bottom:2px solid {NAVY}; }}
table.mt th:first-child, table.mt td:first-child {{ text-align:left; }}
table.mt td {{ text-align:right; padding:.7rem .8rem; border-bottom:1px solid {RULE}; font-variant-numeric:tabular-nums; }}
table.mt td.best {{ background:#EEF3F9; color:{NAVY}; font-weight:700; }}
table.mt td.name {{ font-weight:600; color:{NAVY}; }}
table.mt .sd {{ color:{MUTED}; font-weight:400; font-size:.8rem; }}

/* ---------- Probability bar ---------- */
.pcard {{ background:{PALE}; border:1px solid {RULE}; padding:1.3rem 1.4rem; }}
.p-label {{ font-size:.85rem; color:{MUTED}; }}
.p-value {{ font-family:{SERIF}; font-size:3.2rem; font-weight:700; line-height:1.1; }}
.p-status {{ font-weight:600; font-size:1rem; margin:.1rem 0 1rem; }}
.pbar {{ position:relative; height:14px; background:#DDE4EC; margin:.4rem 0 .3rem; }}
.pbar-fill {{ position:absolute; left:0; top:0; bottom:0; }}
.pbar-thr {{ position:absolute; top:-5px; bottom:-5px; width:2px; background:{NAVY}; left:50%; }}
.pbar-scale {{ display:flex; justify-content:space-between; font-size:.75rem; color:{MUTED}; }}
.empty {{ border:1px dashed {STEEL}; padding:2.2rem 1.4rem; text-align:center; color:{MUTED}; font-size:.93rem; line-height:1.6; }}

/* ---------- Workflow steps ---------- */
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
# 3. DATA LAYER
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
    """Same target normalisation as the original app, plus analysis helper columns."""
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
        data["guest_type"] = data["repeated_guest"].map({0: "New guest", 1: "Repeated guest"})
    if "required_car_parking_space" in data:
        data["parking"] = data["required_car_parking_space"].map({0: "Not required", 1: "Required"})
    return data


# ============================================================
# 4. MODEL FEATURE ENGINEERING (unchanged from the original app)
# ============================================================
def make_model_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Match the feature construction used by the training workflow."""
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
    """Return (importance table, method description) when the saved model supports it, else None."""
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
            method = f"Built-in importance scores of the fitted {type(classifier).__name__}"
            aggregable = True
        elif hasattr(classifier, "coef_"):
            values = np.abs(np.asarray(classifier.coef_)).ravel()
            method = f"Absolute coefficient magnitude of the fitted {type(classifier).__name__}"
            aggregable = False
        else:
            return None
        if preprocessor is not None and hasattr(preprocessor, "get_feature_names_out"):
            names = preprocessor.get_feature_names_out()
        else:
            names = np.array([f"Feature {i + 1}" for i in range(len(values))])
        if len(names) != len(values):
            names = np.array([f"Feature {i + 1}" for i in range(len(values))])
        result = pd.DataFrame({"Feature": names, "Importance": values})
        result["Feature"] = result["Feature"].astype(str).str.replace(r"^(num|cat)__", "", regex=True)
        return result.sort_values("Importance", ascending=False), method, aggregable
    except Exception:
        return None


# ============================================================
# 5. ANALYTICS HELPERS
# ============================================================
def pct(value: float, digits: int = 1) -> str:
    return f"{value:.{digits}%}"


def label_of(feature: str) -> str:
    return FEATURE_LABELS.get(feature, feature.replace("_", " ").capitalize())


def rate_table(frame: pd.DataFrame, col: str, min_n: int = 0) -> pd.DataFrame:
    """Reservations, canceled count and cancellation rate per group."""
    if frame.empty:
        return pd.DataFrame(columns=[col, "Reservations", "Canceled", "Rate"])
    table = (
        frame.groupby(col, observed=True)["_canceled"]
        .agg(Reservations="size", Canceled="sum", Rate="mean")
        .reset_index()
    )
    return table[table["Reservations"] >= min_n].reset_index(drop=True)


def gap(table: pd.DataFrame, col: str):
    """Highest and lowest rate groups, or None when fewer than two groups exist."""
    if len(table) < 2:
        return None
    hi_i, lo_i = table["Rate"].idxmax(), table["Rate"].idxmin()
    return (str(table.loc[hi_i, col]), float(table.loc[hi_i, "Rate"]),
            str(table.loc[lo_i, col]), float(table.loc[lo_i, "Rate"]))


def quantile_groups(series: pd.Series, q: int) -> pd.Series | None:
    """Group a numeric variable into quantile ranges with readable labels."""
    edges = np.unique(series.quantile(np.linspace(0, 1, q + 1)).values)
    if len(edges) < 3:
        return None
    labels = [f"≤{edges[1]:g}"]
    labels += [f"{edges[i]:g}–{edges[i + 1]:g}" for i in range(1, len(edges) - 2)]
    labels += [f">{edges[-2]:g}"]
    return pd.cut(series, bins=edges, labels=labels, include_lowest=True)


def discretize(series: pd.Series, q: int = 5) -> pd.Series:
    """Categorical view of any variable (quantile groups for continuous numerics)."""
    if pd.api.types.is_numeric_dtype(series) and series.nunique() > 12:
        grouped = quantile_groups(series, q)
        if grouped is not None:
            return grouped
        return (series > series.min()).map({True: "Above minimum", False: "At minimum"})
    return series.astype(str)


def cramers_v(x: pd.Series, y: pd.Series) -> float:
    """Association strength between two categorical variables, from 0 to 1."""
    ct = pd.crosstab(x, y).values.astype(float)
    n = ct.sum()
    k = min(ct.shape) - 1
    if n == 0 or k < 1:
        return float("nan")
    expected = ct.sum(axis=1, keepdims=True) * ct.sum(axis=0, keepdims=True) / n
    chi2 = ((ct - expected) ** 2 / expected).sum()
    return float(np.sqrt(chi2 / (n * k)))


# ============================================================
# 6. UI COMPONENTS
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
    """Render a Plotly figure full-width, compatible with old and new Streamlit versions."""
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
    """Cancellation rate per group; darker bars exceed the overall rate."""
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
            hovertemplate="<b>%{x}</b><br>Cancellation rate: %{y:.1f}%<br>"
                          "Reservations: %{customdata[0]:,}<br>Canceled: %{customdata[1]:,}<extra></extra>",
        )
    )
    fig.add_hline(y=overall * 100, line_dash="dot", line_color=RED, line_width=1.5,
                  annotation_text=f"Overall {overall:.1%}", annotation_position="top right",
                  annotation_font=dict(color=RED, size=11))
    top = max(t["Rate"].max() * 100, overall * 100) if len(t) else 100
    fig.update_yaxes(range=[0, top * 1.2], ticksuffix="%")
    fig.update_xaxes(type="category")
    return style_fig(fig, title, height, xtitle, "Cancellation rate", legend=False)


def render_rate_chart(frame: pd.DataFrame, col: str, title: str, xtitle: str, height: int = 360):
    """Aggregate, drop tiny groups, draw, and return the table for interpretation."""
    full = rate_table(frame, col)
    table = full[full["Reservations"] >= MIN_GROUP].reset_index(drop=True)
    if table.empty:
        empty_state("Not enough reservations in the current selection to chart this view.")
        return table
    show_chart(rate_chart(table, col, title, xtitle, float(frame["_canceled"].mean()), height))
    omitted = len(full) - len(table)
    if omitted:
        note(f"{omitted} group(s) with fewer than {MIN_GROUP} reservations are omitted because their rates are unreliable.")
    return table


# ============================================================
# 7. PAGE: EXECUTIVE OVERVIEW
# ============================================================
def page_overview(df: pd.DataFrame, summary: pd.DataFrame | None) -> None:
    n = len(df)
    canceled = int(df["_canceled"].sum())
    rate = canceled / n

    page_header(
        "Executive Overview",
        "Reservation cancellations in the supplied hotel dataset: how large the problem is, where it "
        "concentrates, and how well machine-learning models can anticipate it.",
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kpi("Total reservations", f"{n:,}", "Records in the cleaned dataset", "navy")
    with c2:
        kpi("Canceled reservations", f"{canceled:,}", "Labeled Canceled", "red")
    with c3:
        kpi("Cancellation rate", pct(rate), f"About 1 in {1 / rate:.0f} reservations", "red")
    with c4:
        kpi("Successful reservation rate", pct(1 - rate), f"{n - canceled:,} reservations not canceled", "green")

    # ----- key findings computed from the data -----
    lead = rate_table(df, "lead_band")
    seg = rate_table(df, "market_segment_type", MIN_GROUP)
    req = rate_table(df, "no_of_special_requests", MIN_GROUP).set_index("no_of_special_requests")["Rate"]
    guest = rate_table(df, "guest_type").set_index("guest_type")["Rate"]
    years = rate_table(df, "arrival_year").set_index("arrival_year")["Rate"]

    findings = []
    if len(lead) >= 2:
        findings.append(("Lead time separates risk most sharply",
                         f"Cancellation moves from {pct(lead['Rate'].iloc[0])} for bookings made 0–7 days ahead "
                         f"to {pct(lead['Rate'].iloc[-1])} for those made more than 180 days ahead."))
    if len(seg) >= 2:
        top = seg.loc[seg["Rate"].idxmax()]
        low = seg.loc[seg["Rate"].idxmin()]
        share = top["Reservations"] / n
        findings.append(("Booking channel matters",
                         f"{top['market_segment_type']} reservations are {share:.0%} of volume and have the highest "
                         f"cancellation rate ({pct(top['Rate'])}); {low['market_segment_type']} is lowest ({pct(low['Rate'])})."))
    if len(req) >= 2 and 0 in req.index and 1 in req.index:
        extra = f", and {pct(req[2])} with two" if 2 in req.index else ""
        findings.append(("Engagement signals stability",
                         f"Reservations with no special requests cancel at {pct(req[0])}, versus {pct(req[1])} "
                         f"with one request{extra}."))
    if len(guest) == 2:
        findings.append(("Repeat guests rarely cancel",
                         f"Repeated guests cancel at {pct(guest['Repeated guest'])} against "
                         f"{pct(guest['New guest'])} for new guests, though repeated guests are a small share of bookings."))
    if len(years) == 2:
        ys = sorted(years.index)
        findings.append(("Rates differ sharply by arrival year",
                         f"Cancellation was {pct(years[ys[0]])} for {ys[0]} arrivals and {pct(years[ys[1]])} for {ys[1]} arrivals, "
                         f"so period effects should be considered before reading seasonal patterns."))
    if {"lead_time", "avg_price_per_room"}.issubset(df.columns):
        m1 = df.loc[df["_canceled"] == 1, "lead_time"].median()
        m0 = df.loc[df["_canceled"] == 0, "lead_time"].median()
        findings.append(("Canceled bookings are booked earlier",
                         f"Median lead time is {m1:.0f} days for canceled reservations versus {m0:.0f} days for those not canceled."))

    section("Key findings", "Descriptive patterns from exploratory analysis of the full dataset.")
    for start in range(0, len(findings), 3):
        cols = st.columns(3)
        for col, (title, text) in zip(cols, findings[start:start + 3]):
            with col:
                finding(title, text)

    # ----- executive insight -----
    section("Executive insight")
    hot = df[(df["lead_time"] > 90) & (df["market_segment_type"] == "Online") & (df["no_of_special_requests"] == 0)]
    if len(hot) >= MIN_GROUP:
        hot_rate = hot["_canceled"].mean()
        hot_share = hot["_canceled"].sum() / canceled
        callout(
            f"Cancellation exposure is concentrated rather than evenly spread. Online reservations booked more than "
            f"90 days ahead with no special requests make up {len(hot) / n:.0%} of all reservations but cancel at "
            f"<b>{pct(hot_rate)}</b> and account for <b>{pct(hot_share, 0)}</b> of all cancellations. "
            f"These attributes are natural candidates for closer monitoring, deposit or rate-policy review, and "
            f"targeted engagement, but the data show association, not cause: any intervention should be tested before "
            f"it is assumed to work.",
            title="Where the exposure sits",
        )
    else:
        callout("Cancellations vary substantially across lead time, booking channel and guest behaviour. "
                "These are associations in the data and do not establish cause.", title="Where the exposure sits")

    if summary is not None and {"model", "evaluation", "roc_auc_mean"}.issubset(summary.columns):
        best_row = summary.groupby("model")["roc_auc_mean"].mean().idxmax()
        rows = summary[summary["model"] == best_row]
        parts = "; ".join(f"{r['evaluation']}: ROC-AUC {r['roc_auc_mean']:.3f}, sensitivity {r['sensitivity_mean']:.3f}, "
                          f"specificity {r['specificity_mean']:.3f}" for _, r in rows.iterrows())
        callout(f"{best_row} has the highest mean ROC-AUC across both evaluation protocols. {parts}. "
                f"See Model Performance for the full comparison.", "positive", "Predictive performance")

    # ----- trend charts -----
    section("Important patterns", "Darker bars exceed the overall cancellation rate; the dotted line marks it.")
    left, right = st.columns(2)
    with left:
        render_rate_chart(df, "lead_band", "Cancellation rate by lead time", "Lead time")
    with right:
        render_rate_chart(df, "market_segment_type", "Cancellation rate by market segment", "Market segment")

    if "year_month" in df:
        monthly = df.groupby("year_month")["_canceled"].agg(Reservations="size", Rate="mean").reset_index()
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_bar(x=monthly["year_month"], y=monthly["Reservations"], name="Reservations (left axis)",
                    marker_color="#DCE4EE", hovertemplate="%{x}<br>Reservations: %{y:,}<extra></extra>",
                    secondary_y=False)
        fig.add_scatter(x=monthly["year_month"], y=monthly["Rate"] * 100, name="Cancellation rate (right axis)",
                        mode="lines+markers", line=dict(color=NAVY, width=2.5), marker=dict(size=6),
                        hovertemplate="%{x}<br>Cancellation rate: %{y:.1f}%<extra></extra>", secondary_y=True)
        fig.update_yaxes(title_text="Reservations", secondary_y=False, showgrid=False)
        fig.update_yaxes(title_text="Cancellation rate", ticksuffix="%", secondary_y=True, rangemode="tozero",
                         gridcolor="#E8ECF1")
        fig.update_xaxes(type="category", tickangle=-45)
        show_chart(style_fig(fig, "Reservation volume and cancellation rate by arrival month", 400))
        peak = monthly.loc[monthly["Rate"].idxmax()]
        trough = monthly.loc[monthly["Rate"].idxmin()]
        note(f"Arrival-month cancellation rates range from {pct(trough['Rate'])} ({trough['year_month']}) to "
             f"{pct(peak['Rate'])} ({peak['year_month']}). The dataset spans only {len(monthly)} calendar months, "
             f"so seasonality cannot be separated from year-to-year change.")


# ============================================================
# 8. PAGE: EXPLORATORY DATA ANALYSIS
# ============================================================
def page_eda(df: pd.DataFrame) -> None:
    page_header(
        "Exploratory Data Analysis",
        "Cancellation rates across property, customer, timing and seasonal dimensions. Use the filters to "
        "focus on a subset of reservations; every chart and reading below updates with the selection.",
    )

    f1, f2, f3 = st.columns(3)
    with f1:
        years = sorted(df["arrival_year"].unique().tolist())
        sel_years = st.multiselect("Arrival year", years, default=years)
    with f2:
        segs = sorted(df["market_segment_type"].unique().tolist())
        sel_segs = st.multiselect("Market segment", segs, default=segs)
    with f3:
        rooms = sorted(df["room_type_reserved"].unique().tolist())
        sel_rooms = st.multiselect("Room type", rooms, default=rooms)

    view = df[df["arrival_year"].isin(sel_years) & df["market_segment_type"].isin(sel_segs)
              & df["room_type_reserved"].isin(sel_rooms)]
    if view.empty:
        empty_state("No reservations match the current filters. Select at least one value in each filter.")
        return

    overall = float(view["_canceled"].mean())
    k1, k2, k3 = st.columns(3)
    with k1:
        kpi("Reservations in selection", f"{len(view):,}", f"{len(view) / len(df):.1%} of the dataset", "navy")
    with k2:
        kpi("Cancellation rate", pct(overall), f"{int(view['_canceled'].sum()):,} canceled", "red")
    with k3:
        kpi("Difference from full dataset", f"{(overall - df['_canceled'].mean()) * 100:+.1f} pts",
            "Selection rate minus overall rate")

    tabs = st.tabs(["Property", "Customer and segment", "Lead time and price", "Seasonality", "Correlations"])

    # ---- Property ----
    with tabs[0]:
        left, right = st.columns([1, 1.2])
        with left:
            counts = view["booking_status"].value_counts().reindex(["Not Canceled", "Canceled"]).dropna()
            fig = go.Figure(go.Bar(
                y=counts.index, x=counts.values, orientation="h",
                marker_color=[STATUS_COLORS[s] for s in counts.index],
                text=[f"{v:,} ({v / len(view):.1%})" for v in counts.values], textposition="outside",
                cliponaxis=False, hovertemplate="%{y}: %{x:,}<extra></extra>"))
            fig.update_xaxes(range=[0, counts.max() * 1.3])
            show_chart(style_fig(fig, "Cancellation distribution", 330, "Reservations", None, legend=False))
        with right:
            rooms_t = render_rate_chart(view, "room_type_reserved", "Cancellation rate by room type", "Room type", 330)
        g = gap(rooms_t, "room_type_reserved")
        if g:
            callout(f"Among room types with enough volume, cancellation ranges from {pct(g[3])} ({g[2]}) to {pct(g[1])} ({g[0]}). "
                    f"The spread is {(g[1] - g[3]) * 100:.1f} percentage points. Compare it with the spreads for lead time and market segment "
                    f"before prioritising room type, and check volume first, since small room types move the rate easily.",
                    title="Reading")
        left, right = st.columns(2)
        with left:
            meal_t = render_rate_chart(view, "type_of_meal_plan", "Cancellation rate by meal plan", "Meal plan")
        with right:
            park_t = render_rate_chart(view, "parking", "Cancellation rate by parking requirement", "Parking space")
        gm = gap(meal_t, "type_of_meal_plan")
        gp = gap(park_t, "parking")
        text = []
        if gm:
            text.append(f"Meal plans range from {pct(gm[3])} ({gm[2]}) to {pct(gm[1])} ({gm[0]}).")
        if gp:
            text.append(f"Parking is {gp[0].lower()} for the higher-rate group ({pct(gp[1])}) versus {pct(gp[3])} when it is {gp[2].lower()}. "
                        f"A parking request may signal firmer travel plans, but the data cannot confirm that mechanism.")
        if text:
            callout(" ".join(text), title="Reading")

    # ---- Customer & segment ----
    with tabs[1]:
        left, right = st.columns(2)
        with left:
            seg_t = render_rate_chart(view, "market_segment_type", "Cancellation rate by market segment", "Market segment")
        with right:
            guest_t = render_rate_chart(view, "guest_type", "Cancellation rate by repeated guest status", "Guest type")
        gs = gap(seg_t, "market_segment_type")
        gg = gap(guest_t, "guest_type")
        text = []
        if gs:
            text.append(f"Segment is a strong separator: {gs[0]} cancels at {pct(gs[1])} while {gs[2]} cancels at {pct(gs[3])}. "
                        f"Overall exposure therefore depends on both each segment's rate and its share of volume.")
        if gg and len(guest_t) == 2:
            text.append(f"{gg[0]}s cancel at {pct(gg[1])} versus {pct(gg[3])} for {gg[2].lower()}s; repeat stays are associated with lower cancellation, "
                        f"and the repeated-guest group is small ({int(guest_t.set_index('guest_type').loc['Repeated guest', 'Reservations']) if 'Repeated guest' in set(guest_t['guest_type']) else 'n/a'} reservations), "
                        f"so it contributes little to total cancellations.")
        if text:
            callout(" ".join(text), title="Reading")
        req_t = render_rate_chart(view, "no_of_special_requests", "Cancellation rate by number of special requests",
                                  "Special requests", 340)
        gr = gap(req_t, "no_of_special_requests")
        if gr:
            callout(f"Cancellation is {pct(gr[1])} at {gr[0]} special request(s) and {pct(gr[3])} at {gr[2]}. Guests who specify "
                    f"requests may be more committed, so the count could serve as an early engagement signal in monitoring. "
                    f"A request reflects booking behaviour; it is not a lever the hotel can assume will reduce cancellation.",
                    title="Reading")

    # ---- Lead time & price ----
    with tabs[2]:
        left, right = st.columns(2)
        with left:
            lead_t = render_rate_chart(view, "lead_band", "Cancellation rate by lead time", "Lead time")
        with right:
            fig = go.Figure()
            for status in ["Not Canceled", "Canceled"]:
                sub = view[view["booking_status"] == status]
                fig.add_histogram(x=sub["lead_time"], name=status, histnorm="percent", xbins=dict(size=15),
                                  marker_color=STATUS_COLORS[status], opacity=0.65,
                                  hovertemplate="Lead time %{x} days<br>%{y:.1f}% of group<extra></extra>")
            fig.update_layout(barmode="overlay")
            fig.update_yaxes(ticksuffix="%")
            show_chart(style_fig(fig, "Lead time distribution by booking status", 360, "Lead time (days)", "Share of group"))
        if len(lead_t) >= 2:
            first, last = lead_t.iloc[0], lead_t.iloc[-1]
            m1 = view.loc[view["_canceled"] == 1, "lead_time"].median()
            m0 = view.loc[view["_canceled"] == 0, "lead_time"].median()
            callout(f"The rate moves from {pct(first['Rate'])} ({first['lead_band']}) to {pct(last['Rate'])} ({last['lead_band']}). "
                    f"Canceled reservations have a median lead time of {m1:.0f} days against {m0:.0f} days for the rest. "
                    f"Longer horizons leave more time for plans to change, which makes lead time a candidate signal for "
                    f"prioritising which bookings to watch; this is an interpretation, not something the data prove.", title="Reading")

        left, right = st.columns(2)
        with left:
            fig = go.Figure()
            for status in ["Not Canceled", "Canceled"]:
                sub = view[view["booking_status"] == status]
                fig.add_box(y=sub["avg_price_per_room"], name=status, marker_color=STATUS_COLORS[status],
                            boxpoints=False, hovertemplate="%{y:.2f}<extra></extra>")
            show_chart(style_fig(fig, "Average room price by booking status", 380, None, "Average price per room", legend=False))
        with right:
            pivot = view.pivot_table(index="market_segment_type", columns="lead_band", values="_canceled",
                                     aggfunc="mean", observed=False)
            counts = view.pivot_table(index="market_segment_type", columns="lead_band", values="_canceled",
                                      aggfunc="size", observed=False)
            pivot = pivot.where(counts >= MIN_GROUP)
            fig = go.Figure(go.Heatmap(
                z=pivot.values, x=[str(c) for c in pivot.columns], y=pivot.index.tolist(),
                colorscale=[[0, "#FFFFFF"], [1, NAVY]], zmin=0, zmax=1, texttemplate="%{z:.0%}",
                hoverongaps=False, colorbar=dict(title="Rate", tickformat=".0%"),
                hovertemplate="%{y}, %{x}<br>Cancellation rate: %{z:.1%}<extra></extra>"))
            show_chart(style_fig(fig, "Cancellation rate: segment by lead time", 380, "Lead time", None, legend=False))
        p1 = view.loc[view["_canceled"] == 1, "avg_price_per_room"].median()
        p0 = view.loc[view["_canceled"] == 0, "avg_price_per_room"].median()
        callout(f"Median price is {p1:,.2f} for canceled and {p0:,.2f} for non-canceled reservations "
                f"({(p1 / p0 - 1) * 100:+.1f}% relative difference). In the heatmap, read across a row to see the lead-time effect "
                f"within a segment and down a column to see the segment effect within a lead-time band; if the pattern holds in "
                f"each row, lead time is not merely a proxy for channel. Cells with fewer than {MIN_GROUP} reservations are blank.", title="Reading")

    # ---- Seasonality ----
    with tabs[3]:
        monthly = view.groupby("year_month")["_canceled"].agg(Reservations="size", Rate="mean").reset_index()
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_bar(x=monthly["year_month"], y=monthly["Reservations"], name="Reservations (left axis)",
                    marker_color="#DCE4EE", secondary_y=False,
                    hovertemplate="%{x}<br>Reservations: %{y:,}<extra></extra>")
        fig.add_scatter(x=monthly["year_month"], y=monthly["Rate"] * 100, name="Cancellation rate (right axis)",
                        mode="lines+markers", line=dict(color=NAVY, width=2.5), secondary_y=True,
                        hovertemplate="%{x}<br>Cancellation rate: %{y:.1f}%<extra></extra>")
        fig.update_yaxes(title_text="Reservations", secondary_y=False, showgrid=False)
        fig.update_yaxes(title_text="Cancellation rate", ticksuffix="%", secondary_y=True, rangemode="tozero",
                         gridcolor="#E8ECF1")
        fig.update_xaxes(type="category", tickangle=-45)
        show_chart(style_fig(fig, "Monthly timeline of volume and cancellation rate", 400))

        pivot = view.pivot_table(index="arrival_year", columns="arrival_month", values="_canceled", aggfunc="mean")
        counts = view.pivot_table(index="arrival_year", columns="arrival_month", values="_canceled", aggfunc="size")
        pivot = pivot.reindex(columns=range(1, 13)).where(counts.reindex(columns=range(1, 13)) >= MIN_GROUP)
        fig = go.Figure(go.Heatmap(
            z=pivot.values, x=[calendar.month_abbr[m] for m in pivot.columns], y=[str(y) for y in pivot.index],
            colorscale=[[0, "#FFFFFF"], [1, NAVY]], zmin=0, zmax=max(0.6, float(np.nanmax(pivot.values)) if pivot.size and not np.all(np.isnan(pivot.values)) else 0.6),
            texttemplate="%{z:.0%}", hoverongaps=False, colorbar=dict(title="Rate", tickformat=".0%"),
            hovertemplate="%{y} %{x}<br>Cancellation rate: %{z:.1%}<extra></extra>"))
        show_chart(style_fig(fig, "Cancellation rate by arrival month and year", 260, None, None, legend=False))
        if len(monthly) >= 2:
            peak = monthly.loc[monthly["Rate"].idxmax()]
            low = monthly.loc[monthly["Rate"].idxmin()]
            callout(f"Monthly cancellation rates range from {pct(low['Rate'])} ({low['year_month']}) to {pct(peak['Rate'])} "
                    f"({peak['year_month']}). Months with no cell had no arrivals or fewer than {MIN_GROUP}. Coverage is "
                    f"incomplete in the first year and the whole period is under two years, so month-of-year effects are "
                    f"confounded with year-level change. Treat any seasonal reading as provisional and avoid forecasting "
                    f"a recurring seasonal cycle from this pattern alone.", "caution", "Reading with care")

    # ---- Correlations ----
    with tabs[4]:
        numeric = [c for c in ["no_of_adults", "no_of_children", "no_of_weekend_nights", "no_of_week_nights",
                               "required_car_parking_space", "lead_time", "arrival_month", "repeated_guest",
                               "no_of_previous_cancellations", "no_of_previous_bookings_not_canceled",
                               "avg_price_per_room", "no_of_special_requests"] if c in view.columns]
        corr_frame = view[numeric + ["_canceled"]].rename(columns={**{c: label_of(c) for c in numeric},
                                                                   "_canceled": "Canceled (1/0)"})
        corr_frame = corr_frame.loc[:, corr_frame.nunique() > 1]
        corr = corr_frame.corr()
        fig = go.Figure(go.Heatmap(
            z=corr.values, x=corr.columns, y=corr.columns, zmin=-1, zmax=1,
            colorscale=[[0, BLUE], [0.5, "#FFFFFF"], [1, RED]], texttemplate="%{z:.2f}", textfont=dict(size=10),
            colorbar=dict(title="r"), hovertemplate="%{y} / %{x}<br>Pearson r: %{z:.2f}<extra></extra>"))
        fig.update_yaxes(autorange="reversed")
        fig.update_xaxes(tickangle=-40)
        show_chart(style_fig(fig, "Pearson correlation matrix of numeric variables", 620, None, None, legend=False))
        target = corr["Canceled (1/0)"].drop("Canceled (1/0)")
        if not target.empty:
            strongest = target.abs().sort_values(ascending=False).index[:2]
            parts = ", ".join(f"{s} (r = {target[s]:+.2f})" for s in strongest)
            callout(f"The numeric variables most linearly related to cancellation are {parts}. Correlations capture only "
                    f"linear association; variables such as special requests and lead time also have non-linear patterns "
                    f"visible in the earlier tabs. Correlation does not imply causation.", title="Reading")


# ============================================================
# 9. PAGE: MODEL PERFORMANCE
# ============================================================
METRICS = [("accuracy", "Accuracy"), ("sensitivity", "Sensitivity (Recall)"),
           ("specificity", "Specificity"), ("roc_auc", "ROC-AUC")]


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
        "Model Performance Comparison",
        "Logistic Regression, Random Forest and XGBoost evaluated with repeated holdout and stratified "
        "10-fold cross-validation. All figures are read directly from the supplied evaluation files.",
    )
    required = {"model", "evaluation"} | {f"{m}_{s}" for m, _ in METRICS for s in ("mean", "std")}
    if summary is None or not required.issubset(summary.columns):
        empty_state("model_comparison_summary.csv was not found or is missing expected columns. "
                    "Place it in the same folder as app.py to enable this page.")
        return

    protocols = summary["evaluation"].dropna().unique().tolist()
    protocol = st.radio("Evaluation protocol", protocols, horizontal=True)
    perf = summary[summary["evaluation"] == protocol].reset_index(drop=True)
    detail = cv if "fold" in protocol.lower() or "cv" in protocol.lower() else holdout
    unit = "fold" if detail is cv else "repeat"

    best_idx = perf["roc_auc_mean"].idxmax()
    best = perf.loc[best_idx]
    wins = sum(1 for m, _ in METRICS if perf[f"{m}_mean"].idxmax() == best_idx)
    n_runs = int(detail.groupby("model").size().max()) if detail is not None and "model" in detail else None
    runs_text = f" Each model was evaluated over {n_runs} {unit}s." if n_runs else ""

    callout(f"<b>{best['model']}</b> ranks first on ROC-AUC ({best['roc_auc_mean']:.4f} ± {best['roc_auc_std']:.4f}) "
            f"and leads on {wins} of 4 metrics under {protocol}.{runs_text} Ranking is by mean ROC-AUC, a threshold-independent "
            f"measure of how well a model ranks canceled reservations above non-canceled ones.",
            "positive", "Best-performing model")
    deployed = meta.get("best_model_name")
    if deployed:
        if deployed == best["model"]:
            note(f"The deployed model in model_metadata.json ({deployed}) matches the top-ranked model in this evaluation.")
        else:
            callout(f"The deployed model in model_metadata.json is {deployed}, which differs from the top-ranked model "
                    f"in this evaluation ({best['model']}).", "caution")

    section("Performance scorecard", "Mean ± standard deviation across resamples. Shaded cells mark the best model on each metric.")
    st.markdown(scorecard_html(perf), unsafe_allow_html=True)
    note("Sensitivity is the share of canceled reservations correctly identified (positive class: Canceled). "
         "Specificity is the share of non-canceled reservations correctly identified.")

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
        show_chart(style_fig(fig, "Mean performance by metric (error bars: ±1 SD)", 400, None, "Score"))
    with right:
        fig = go.Figure()
        for _, r in perf.iterrows():
            fig.add_scatter(
                x=[r["specificity_mean"]], y=[r["sensitivity_mean"]], name=r["model"], mode="markers+text",
                text=[r["model"]], textposition="top center",
                marker=dict(size=16, color=MODEL_COLORS.get(r["model"], STEEL)),
                hovertemplate="<b>" + str(r["model"]) + "</b><br>Specificity: %{x:.4f}<br>Sensitivity: %{y:.4f}<extra></extra>")
        fig.update_xaxes(range=[0.85, 1.0], tickformat=".2f", showgrid=True, gridcolor="#E8ECF1")
        fig.update_yaxes(range=[0.55, 0.85], tickformat=".2f")
        show_chart(style_fig(fig, "Sensitivity versus specificity", 400, "Specificity", "Sensitivity", legend=False))

    gaps = (perf["specificity_mean"] - perf["sensitivity_mean"]).min()
    ranked = perf.sort_values("roc_auc_mean", ascending=False).reset_index(drop=True)
    margin = ranked.loc[0, "roc_auc_mean"] - ranked.loc[1, "roc_auc_mean"] if len(ranked) > 1 else 0
    max_sd = float(perf["roc_auc_std"].max())
    sd_text = ("a margin larger than the largest resample-to-resample standard deviation (" + f"{max_sd:.4f}" + ")"
               if margin > max_sd else "a margin within the range of resample-to-resample variation, so the ranking is less clear-cut")
    sens_text = (f"For every model, specificity exceeds sensitivity (smallest gap {gaps:.3f}): the models are better at recognising "
                 f"reservations that will be honoured than at catching every cancellation. "
                 if gaps > 0 else "Specificity does not exceed sensitivity for every model. ")
    callout(f"The top model leads the runner-up ({ranked.loc[1, 'model'] if len(ranked) > 1 else 'n/a'}) by {margin:.4f} ROC-AUC, "
            f"{sd_text}. {sens_text}For cancellation management, sensitivity should be weighed against the cost of false alarms.",
            title="Reading")

    section("Stability across resamples", "Distribution of each model's score across individual repeats or folds.")
    if detail is None or not {"model"}.issubset(detail.columns):
        empty_state("The detail file for this protocol was not found, so resample-level results cannot be shown.")
    else:
        metric_key = st.selectbox("Metric", [m for m, _ in METRICS], index=3, format_func=dict(METRICS).get)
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
            show_chart(style_fig(fig, f"{dict(METRICS)[metric_key]} across {unit}s", 380, None,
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
            show_chart(style_fig(fig, "Consistency across evaluation protocols", 380, None,
                                 dict(METRICS)[metric_key]))
        spread = detail.groupby("model")[metric_key].agg(["mean", "std", "min", "max"])
        callout("Models keep the same ROC-AUC ranking under both protocols, so the conclusion does not depend on one particular "
                "evaluation scheme. Compare the box spread with the gaps between models to judge how stable each result is." if all(
                    perf.sort_values("roc_auc_mean")["model"].tolist() ==
                    summary[summary["evaluation"] == p].sort_values("roc_auc_mean")["model"].tolist()
                    for p in protocols) else
                "The model ranking differs between protocols; interpret the comparison with additional caution.",
                title="Reading")
        with st.expander("View resample-level results"):
            show_table(detail.round(4), hide_index=True)
        with st.expander("Summary statistics of the selected metric"):
            show_table(spread.round(4).reset_index().rename(columns={"model": "Model"}), hide_index=True)


# ============================================================
# 10. PAGE: CANCELLATION DRIVERS
# ============================================================
def page_drivers(df: pd.DataFrame, meta: dict) -> None:
    page_header(
        "Cancellation Drivers",
        "What is associated with cancellation. Descriptive associations come from the dataset itself; model-based "
        "importance comes from the saved model. Neither establishes causality.",
    )
    tabs = st.tabs(["Descriptive associations", "Model-based importance"])

    candidates = [c for c in ["lead_time", "market_segment_type", "no_of_special_requests", "avg_price_per_room",
                              "repeated_guest", "arrival_year", "arrival_month", "no_of_previous_cancellations",
                              "no_of_previous_bookings_not_canceled", "room_type_reserved", "type_of_meal_plan",
                              "required_car_parking_space", "no_of_adults", "no_of_children",
                              "no_of_weekend_nights", "no_of_week_nights", "arrival_date"] if c in df.columns]

    with tabs[0]:
        section("Strength of association with cancellation",
                "Cramér's V measures how strongly a variable is related to the outcome (0 = none, 1 = perfect), "
                "and works for categorical and grouped numeric variables alike. Variables with many values are grouped into quintiles.")
        rows = []
        for feat in candidates:
            grouped = discretize(df[feat])
            v = cramers_v(grouped, df["_canceled"])
            tmp = df.assign(_g=grouped)
            tbl = rate_table(tmp, "_g", MIN_GROUP)
            g = gap(tbl, "_g")
            rows.append({"Variable": label_of(feat), "Association (Cramér's V)": v,
                         "Highest-rate group": f"{g[0]} ({pct(g[1])})" if g else "—",
                         "Lowest-rate group": f"{g[2]} ({pct(g[3])})" if g else "—"})
        assoc = pd.DataFrame(rows).dropna(subset=["Association (Cramér's V)"]).sort_values(
            "Association (Cramér's V)", ascending=False).reset_index(drop=True)
        plot = assoc.sort_values("Association (Cramér's V)")
        fig = go.Figure(go.Bar(
            x=plot["Association (Cramér's V)"], y=plot["Variable"], orientation="h",
            marker_color=[NAVY if i >= len(plot) - 3 else STEEL for i in range(len(plot))],
            text=[f"{v:.3f}" for v in plot["Association (Cramér's V)"]], textposition="outside", cliponaxis=False,
            hovertemplate="%{y}: V = %{x:.3f}<extra></extra>"))
        fig.update_xaxes(range=[0, plot["Association (Cramér's V)"].max() * 1.2])
        show_chart(style_fig(fig, "Association with cancellation, strongest three highlighted",
                             max(420, 26 * len(plot) + 90), "Cramér's V", None, legend=False))
        top3 = assoc["Variable"].head(3).tolist()
        callout(f"The strongest associations are with <b>{top3[0]}</b>, <b>{top3[1]}</b> and <b>{top3[2]}</b>. "
                f"Association strength shows how well a variable separates canceled from non-canceled reservations in this "
                f"dataset; it does not show that changing the variable would change the outcome. Several variables are "
                f"related to each other (for example, channel and lead time), so their individual associations overlap.",
                title="Reading")
        show_table(assoc.assign(**{"Association (Cramér's V)": assoc["Association (Cramér's V)"].round(3)}),
                   hide_index=True)
        note(f"Rate ranges use groups with at least {MIN_GROUP} reservations.")

        section("Examine one variable")
        c1, c2 = st.columns([2, 1])
        with c1:
            feat = st.selectbox("Variable", candidates, format_func=label_of,
                                index=candidates.index("lead_time") if "lead_time" in candidates else 0)
        series = df[feat]
        grouped = None
        if pd.api.types.is_numeric_dtype(series) and series.nunique() > 12:
            with c2:
                q = st.slider("Number of groups", 3, 10, 6)
            grouped = quantile_groups(series, q)
        if grouped is None:
            grouped = series.astype(str) if not pd.api.types.is_numeric_dtype(series) else series
        work = df.assign(_g=grouped)
        tbl = rate_table(work, "_g")
        if pd.api.types.is_numeric_dtype(series) and series.nunique() <= 12:
            tbl = tbl.sort_values("_g").reset_index(drop=True)
        chart_tbl = tbl[tbl["Reservations"] >= MIN_GROUP]
        if chart_tbl.empty:
            empty_state("No groups with enough reservations to chart this variable.")
        else:
            show_chart(rate_chart(chart_tbl, "_g", f"Cancellation rate by {label_of(feat).lower()}",
                                  label_of(feat), float(df["_canceled"].mean())))
            show_table(tbl.rename(columns={"_g": label_of(feat), "Rate": "Cancellation rate"}).assign(
                **{"Cancellation rate": lambda d: (d["Cancellation rate"] * 100).round(1).astype(str) + "%"}),
                hide_index=True)
            note("Cancellation rate = canceled reservations divided by all reservations in the group. Ranges such as 12–30 are (lower, upper].")

    with tabs[1]:
        section("Model-based feature importance",
                "How the saved model uses its inputs. This is a property of the fitted model, not evidence of causal effect.")
        if not MODEL_PATH.exists():
            callout("best_hotel_cancellation_model.joblib was not found next to app.py, so model-based importance cannot be shown. "
                    "No importance values are estimated or substituted.", "caution", "Model file unavailable")
            return
        try:
            model = load_model()
        except Exception as exc:
            callout(f"The saved model could not be loaded ({html.escape(type(exc).__name__)}). Check that the scikit-learn version in "
                    f"requirements.txt matches the version used to train it.", "alert", "Model could not be loaded")
            return
        result = extract_feature_importance(model)
        if result is None:
            callout("The saved model does not expose feature importance scores (no importance or coefficient attribute was found). "
                    "To avoid presenting unreliable values, none are shown. Use the descriptive associations instead.",
                    "caution", "Feature importance not available")
            return
        importance, method, aggregable = result
        st.markdown(f'<div class="note">Source: {html.escape(method)} ({html.escape(str(meta.get("best_model_name", "deployed model")))}). '
                    f'Scores are on the preprocessed feature scale.</div>', unsafe_allow_html=True)
        cat_feats = meta.get("raw_categorical_features", [])
        collapse = False
        if aggregable:
            collapse = st.toggle("Combine one-hot columns into their original variable", value=True)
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
        top_n = st.slider("Features to display", 5, max(5, min(25, len(shown))), min(12, len(shown))) if len(shown) > 5 else len(shown)
        top = shown.head(top_n).sort_values("Importance")
        fig = go.Figure(go.Bar(
            x=top["Importance"], y=top["Label"], orientation="h",
            marker_color=[NAVY if i >= len(top) - 3 else STEEL for i in range(len(top))],
            text=[f"{v:.3f}" for v in top["Importance"]], textposition="outside", cliponaxis=False,
            hovertemplate="%{y}: %{x:.4f}<extra></extra>"))
        fig.update_xaxes(range=[0, top["Importance"].max() * 1.2])
        show_chart(style_fig(fig, f"Top {top_n} model features", max(360, 28 * top_n + 90), "Importance score", None, legend=False))
        lead_names = shown["Label"].head(3).tolist()
        callout(f"The saved model relies most on <b>{', '.join(lead_names)}</b>. Importance describes how much the model uses a "
                f"feature to separate classes; it does not say whether the feature raises or lowers cancellation risk, and correlated "
                f"features can share or hide importance. Only the deployed model's artifact is available, so importance for the other "
                f"two models is not shown.", title="Reading")
        with st.expander("Compare with descriptive associations"):
            note("Variables ranked highly in both views (for example lead time) have stronger evidence of being informative "
                 "than variables that appear in only one.")


# ============================================================
# 11. PAGE: PREDICTION CENTER
# ============================================================
BINARY_YES_NO = {"required_car_parking_space", "repeated_guest"}
SLIDER_FEATURES = {"lead_time", "no_of_special_requests"}
FEATURE_HELP = {
    "lead_time": "Days between booking date and arrival date.",
    "avg_price_per_room": "Average price per room (currency as recorded in the dataset).",
    "no_of_special_requests": "Number of special requests recorded for the reservation.",
    "repeated_guest": "Whether the guest has stayed before.",
    "required_car_parking_space": "Whether a parking space was requested.",
    "no_of_previous_cancellations": "Earlier bookings this guest canceled.",
    "no_of_previous_bookings_not_canceled": "Earlier bookings this guest did not cancel.",
}
FORM_GROUPS = [
    ("Stay and guests", ["no_of_adults", "no_of_children", "no_of_weekend_nights", "no_of_week_nights",
                         "required_car_parking_space"]),
    ("Arrival timing", ["lead_time", "arrival_year", "arrival_month", "arrival_date"]),
    ("Guest history", ["repeated_guest", "no_of_previous_cancellations", "no_of_previous_bookings_not_canceled"]),
    ("Price and requests", ["avg_price_per_room", "no_of_special_requests"]),
    ("Booking channel and product", ["market_segment_type", "room_type_reserved", "type_of_meal_plan"]),
]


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
                            format_func=lambda m: calendar.month_name[m], key=key)
    if feature == "arrival_year":
        years = list(range(lo, hi + 1))
        return st.selectbox(label, years, index=years.index(int(round(default))), key=key)
    if feature in BINARY_YES_NO and lo == 0 and hi == 1:
        return st.selectbox(label, [0, 1], index=int(round(default)),
                            format_func=lambda v: "Yes" if v else "No", key=key, help=help_text)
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
    status = "Predicted: Canceled" if canceled else "Predicted: Not Canceled"
    st.markdown(
        f'<div class="pcard"><div class="p-label">Estimated cancellation probability</div>'
        f'<div class="p-value" style="color:{color}">{prob:.1%}</div>'
        f'<div class="p-status" style="color:{color}">{status}</div>'
        f'<div class="pbar"><div class="pbar-fill" style="width:{prob * 100:.1f}%;background:{color}"></div>'
        f'<div class="pbar-thr" style="left:{threshold * 100:.0f}%"></div></div>'
        f'<div class="pbar-scale"><span>0%</span><span>Classification threshold {threshold:.0%}</span><span>100%</span></div></div>',
        unsafe_allow_html=True,
    )


def history_context(df: pd.DataFrame, values: dict) -> pd.DataFrame:
    """Historical cancellation rates for groups matching the entered reservation."""
    rows = []

    def add(name: str, shown: str, mask: pd.Series) -> None:
        n = int(mask.sum())
        if n >= MIN_GROUP:
            rows.append({"Attribute": name, "This reservation": shown,
                         "Historical cancellation rate": pct(df.loc[mask, "_canceled"].mean()),
                         "Similar reservations": f"{n:,}"})

    if "market_segment_type" in values:
        add("Market segment", str(values["market_segment_type"]), df["market_segment_type"] == values["market_segment_type"])
    if "lead_time" in values:
        band = pd.cut([values["lead_time"]], bins=LEAD_BINS, labels=LEAD_LABELS)[0]
        add("Lead time band", str(band), df["lead_band"] == band)
    if "no_of_special_requests" in values:
        add("Special requests", str(values["no_of_special_requests"]), df["no_of_special_requests"] == values["no_of_special_requests"])
    if "repeated_guest" in values:
        add("Guest type", "Repeated guest" if values["repeated_guest"] else "New guest", df["repeated_guest"] == values["repeated_guest"])
    if "room_type_reserved" in values:
        add("Room type", str(values["room_type_reserved"]), df["room_type_reserved"] == values["room_type_reserved"])
    return pd.DataFrame(rows)


def page_prediction(df: pd.DataFrame, meta: dict) -> None:
    page_header(
        "Prediction Center",
        "Enter the characteristics of a reservation to estimate its probability of cancellation with the saved model. "
        "The output is a statistical estimate, not a certainty.",
    )
    if not MODEL_PATH.exists() or not meta:
        callout("The prediction model or its metadata could not be found. Place best_hotel_cancellation_model.joblib and "
                "model_metadata.json in the same folder as app.py.", "alert", "Prediction unavailable")
        return

    numeric_features = meta.get("raw_numeric_features", [])
    categorical_features = meta.get("raw_categorical_features", [])
    all_features = numeric_features + categorical_features
    grouped = {f for _, fs in FORM_GROUPS for f in fs}
    groups = [(name, [f for f in fs if f in all_features]) for name, fs in FORM_GROUPS]
    extra = [f for f in all_features if f not in grouped]
    if extra:
        groups.append(("Other inputs", extra))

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
            submitted = st.form_submit_button("Generate prediction")

    with right:
        if not submitted:
            empty_state("Complete the reservation details and select <b>Generate prediction</b>.<br>"
                        "The estimated probability, predicted status and supporting context will appear here.")
            return

        # Same input structure as the original app: numeric features first, then categorical.
        values = {f: collected[f] for f in all_features if f in collected}
        if {"arrival_year", "arrival_month", "arrival_date"}.issubset(values):
            days = calendar.monthrange(int(values["arrival_year"]), int(values["arrival_month"]))[1]
            if values["arrival_date"] > days:
                st.warning("The selected arrival day does not exist in that month. The model still computes a "
                           "result, but check the date.")
        try:
            model = load_model()
            model_input = make_model_features(pd.DataFrame([values]))
            proba = model.predict_proba(model_input)
            classes = list(getattr(model, "classes_", [0, 1]))
            idx = classes.index(1) if 1 in classes else (classes.index("Canceled") if "Canceled" in classes else 1)
            probability = float(proba[0, idx])
        except Exception as exc:
            callout("The model could not process this input. Check that the library versions in requirements.txt match "
                    "those used to train the model.", "alert", "Prediction failed")
            with st.expander("Technical details"):
                st.exception(exc)
            return

        threshold = 0.50
        probability_panel(probability, threshold)
        canceled = probability >= threshold
        close = abs(probability - threshold) <= 0.10
        explanation = (
            f"The model estimates a <b>{probability:.1%}</b> chance that this reservation is canceled, "
            f"{'at or above' if canceled else 'below'} the {threshold:.0%} threshold, so it is classified as "
            f"<b>{'likely to be canceled' if canceled else 'likely not to be canceled'}</b>."
        )
        if close:
            explanation += " The estimate is within 10 percentage points of the threshold, so the classification is less decisive."
        callout(explanation, "alert" if canceled else "positive", "Interpretation")

    section("Historical context", "Cancellation rates in the dataset for reservations that share individual attributes with this one. "
                                  "This is descriptive context, not an explanation of how the model reached its estimate.")
    context = history_context(df, values)
    if context.empty:
        empty_state("Not enough similar reservations in the dataset to provide context.")
    else:
        show_table(context, hide_index=True)
    note(f"Model used: {html.escape(str(meta.get('best_model_name', 'saved model')))}. Predictions assume the new reservation resembles "
         f"those in the training data (arrival years {int(meta.get('numeric_minmax', {}).get('arrival_year', {}).get('min', 0))}–"
         f"{int(meta.get('numeric_minmax', {}).get('arrival_year', {}).get('max', 0))}).")


# ============================================================
# 12. PAGE: DATASET EXPLORER
# ============================================================
def page_explorer(df: pd.DataFrame) -> None:
    page_header(
        "Dataset Explorer",
        "Search, filter and inspect the reservation records, variable definitions and descriptive statistics.",
    )
    display_cols = [c for c in df.columns if not c.startswith("_") and c not in {"lead_band", "year_month", "guest_type", "parking"}]
    raw = df[display_cols]

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kpi("Rows", f"{len(raw):,}", "Reservation records", "navy")
    with c2:
        kpi("Columns", f"{raw.shape[1]}", "Variables including the outcome", "navy")
    with c3:
        kpi("Missing cells", f"{int(raw.isna().sum().sum()):,}", "Across all columns", "green" if raw.isna().sum().sum() == 0 else "orange")
    with c4:
        kpi("Duplicate rows", f"{int(raw.duplicated().sum()):,}", "Fully identical records",
            "green" if raw.duplicated().sum() == 0 else "orange")

    tabs = st.tabs(["Browse and filter", "Column information", "Descriptive statistics"])

    with tabs[0]:
        f1, f2, f3 = st.columns(3)
        with f1:
            search = st.text_input("Search booking ID", placeholder="e.g. INN00123")
            statuses = st.multiselect("Booking status", ["Canceled", "Not Canceled"], default=["Canceled", "Not Canceled"])
        with f2:
            segs = sorted(df["market_segment_type"].unique().tolist())
            sel_segs = st.multiselect("Market segment", segs, default=segs)
            years = sorted(df["arrival_year"].unique().tolist())
            sel_years = st.multiselect("Arrival year", years, default=years)
        with f3:
            lo, hi = int(df["lead_time"].min()), int(df["lead_time"].max())
            lead_range = st.slider("Lead time (days)", lo, hi, (lo, hi))
            plo, phi = float(df["avg_price_per_room"].min()), float(df["avg_price_per_room"].max())
            price_range = st.slider("Average price per room", plo, phi, (plo, phi))

        mask = (df["booking_status"].isin(statuses) & df["market_segment_type"].isin(sel_segs)
                & df["arrival_year"].isin(sel_years)
                & df["lead_time"].between(*lead_range) & df["avg_price_per_room"].between(*price_range))
        if search and "booking_id" in df:
            mask &= df["booking_id"].astype(str).str.contains(search.strip(), case=False, na=False, regex=False)
        filtered = raw[mask]

        a, b = st.columns([3, 1])
        with a:
            if len(filtered):
                st.markdown(f"**{len(filtered):,}** matching reservations, cancellation rate "
                            f"**{pct(df.loc[mask, '_canceled'].mean())}**.")
            else:
                st.markdown("**0** matching reservations.")
        with b:
            rows = st.selectbox("Rows to preview", [50, 100, 250, 500], index=1)
        if filtered.empty:
            empty_state("No reservations match these filters. Widen the ranges or clear the search.")
        else:
            show_table(filtered.head(rows), hide_index=True, height=420)
            note(f"Showing the first {min(rows, len(filtered)):,} of {len(filtered):,} matching rows to keep the page responsive.")

    with tabs[1]:
        info = pd.DataFrame({
            "Variable": display_cols,
            "Description": [FEATURE_DESCRIPTIONS.get(c, "—") for c in display_cols],
            "Type": [str(raw[c].dtype) for c in display_cols],
            "Unique values": [int(raw[c].nunique()) for c in display_cols],
            "Missing": [int(raw[c].isna().sum()) for c in display_cols],
            "Range or most common": [
                f"{raw[c].min():g} to {raw[c].max():g}" if pd.api.types.is_numeric_dtype(raw[c])
                else (str(raw[c].mode().iat[0]) if raw[c].nunique() < len(raw) else "All distinct")
                for c in display_cols],
        })
        show_table(info, hide_index=True)

    with tabs[2]:
        numeric_cols = [c for c in display_cols if pd.api.types.is_numeric_dtype(raw[c])]
        st.markdown("**Numeric variables**")
        show_table(raw[numeric_cols].describe().T.round(2).reset_index().rename(columns={"index": "Variable"}),
                   hide_index=True)
        cat_cols = [c for c in display_cols if c not in numeric_cols and c != "booking_id"]
        if cat_cols:
            choice = st.selectbox("Categorical variable", cat_cols, format_func=label_of)
            counts = raw[choice].value_counts().rename_axis(label_of(choice)).reset_index(name="Reservations")
            counts["Share"] = (counts["Reservations"] / len(raw) * 100).round(1).astype(str) + "%"
            show_table(counts, hide_index=True)


# ============================================================
# 13. PAGE: METHODOLOGY
# ============================================================
def page_methodology(df: pd.DataFrame, meta: dict, summary, holdout, cv) -> None:
    page_header(
        "Methodology",
        "How the analysis was built, using only what is documented in the supplied project files. "
        "Details defined in the training notebook but absent from these files are flagged rather than assumed.",
    )

    section("Analytical workflow")
    steps = [
        ("Data", "Cleaned reservation dataset with a binary outcome: Canceled or Not Canceled."),
        ("Preprocessing", "Raw numeric and categorical inputs are passed to the saved pipeline's preprocessing step."),
        ("Feature engineering", "Total nights, total guests and a cyclic encoding of arrival month are derived."),
        ("Evaluation", "Repeated holdout and stratified 10-fold cross-validation for each model."),
        ("Selection", "Best model chosen from the evaluation results and saved for deployment."),
    ]
    cols = st.columns(len(steps))
    for i, (col, (title, text)) in enumerate(zip(cols, steps), start=1):
        with col:
            st.markdown(f'<div class="step"><div class="step-n">{i}</div><div class="step-t">{title}</div>'
                        f'<div class="step-d">{text}</div></div>', unsafe_allow_html=True)

    section("Dataset")
    years = sorted(df["arrival_year"].unique().tolist()) if "arrival_year" in df else []
    st.markdown(
        f"The dataset contains **{len(df):,} reservations** and **{df.shape[1] - sum(c.startswith('_') or c in {'lead_band', 'year_month', 'guest_type', 'parking'} for c in df.columns)} variables**. "
        f"The outcome variable is `booking_status` (positive class: **{meta.get('positive_class', 'Canceled')}**). "
        f"Arrivals span {', '.join(map(str, years))}, and the file contains "
        f"{int(df.drop(columns=[c for c in df.columns if c.startswith('_')]).isna().sum().sum()):,} missing values.")

    section("Data preprocessing and features")
    num = meta.get("raw_numeric_features", [])
    cat = meta.get("raw_categorical_features", [])
    st.markdown(f"**Raw numeric inputs ({len(num)}):** " + ", ".join(f"`{c}`" for c in num))
    st.markdown(f"**Raw categorical inputs ({len(cat)}):** " + ", ".join(f"`{c}`" for c in cat))
    st.markdown("**Derived features applied before the model** (implemented in `make_model_features`, unchanged from the original application):")
    st.markdown(
        "- `total_nights` = weekend nights + week nights\n"
        "- `total_guests` = adults + children\n"
        "- `arrival_month_sin` and `arrival_month_cos` = cyclic encoding of arrival month, `sin(2π(month−1)/12)` and `cos(2π(month−1)/12)`; the raw `arrival_month` is then dropped")
    note("The exact scaling and encoding performed inside the saved pipeline's preprocessing step are defined in the training notebook, which was not part of the supplied files.")
    if MODEL_PATH.exists():
        with st.expander("Saved pipeline structure"):
            try:
                model = load_model()
                if hasattr(model, "steps"):
                    show_table(pd.DataFrame([{"Step": n, "Component": type(s).__name__} for n, s in model.steps]),
                               hide_index=True)
                else:
                    st.write(type(model).__name__)
            except Exception as exc:
                st.write(f"The model could not be inspected ({type(exc).__name__}).")

    section("Model development and evaluation")
    st.markdown("Three classifiers are compared: **Logistic Regression**, **Random Forest** and **XGBoost**. "
                f"The model selected for deployment in the metadata is **{meta.get('best_model_name', 'not specified')}**. "
                "Hyperparameters and tuning procedures are defined in the training notebook and are not reproduced here.")
    parts = []
    if holdout is not None and "model" in holdout:
        parts.append(f"- **Repeated holdout:** {int(holdout.groupby('model').size().max())} repeated train-test evaluations per model.")
    if cv is not None and "model" in cv:
        parts.append(f"- **Stratified 10-fold cross-validation:** {int(cv.groupby('model').size().max())} folds per model, preserving class proportions in each fold.")
    if parts:
        st.markdown("\n".join(parts))
    note("The proportion of data held out in each repeat is not recorded in the supplied files.")

    section("Evaluation metrics")
    metric_rows = pd.DataFrame([
        {"Metric": "Accuracy", "Definition": "Correct predictions ÷ all predictions", "Reads as": "Overall hit rate; can mask class imbalance"},
        {"Metric": "Sensitivity (Recall)", "Definition": "True positives ÷ (true positives + false negatives)", "Reads as": "Share of actual cancellations the model catches"},
        {"Metric": "Specificity", "Definition": "True negatives ÷ (true negatives + false positives)", "Reads as": "Share of honoured reservations correctly cleared"},
        {"Metric": "ROC-AUC", "Definition": "Area under the ROC curve", "Reads as": "Probability that a random canceled booking is ranked above a random non-canceled one"},
    ])
    show_table(metric_rows, hide_index=True)

    section("Limitations")
    callout("This dashboard reports statistical associations and model estimates. Patterns do not prove causal effects. "
            "Evaluation uses resampling within the supplied data; performance on future bookings, other hotels or other periods "
            "may differ. The data cover less than two calendar years, which limits conclusions about seasonality.", "caution")


# ============================================================
# 14. APPLICATION SHELL
# ============================================================
def main() -> None:
    raw = load_data()
    meta = load_metadata()
    summary = load_csv(str(SUMMARY_PATH))
    holdout = load_csv(str(HOLDOUT_PATH))
    cv = load_csv(str(CV_PATH))

    with st.sidebar:
        st.markdown('<div class="brand"><div class="brand-name">StayWise</div>'
                    '<div class="brand-sub">Hotel cancellation analytics</div></div>', unsafe_allow_html=True)
        page = st.radio("Navigation", PAGES, label_visibility="collapsed")
        n_text = f"{len(raw):,} reservations" if raw is not None else "Dataset not loaded"
        st.markdown(
            f'<div class="side-note"><b>Dataset</b><br>{n_text}<br><br>'
            f'<b>Deployed model</b><br>{html.escape(str(meta.get("best_model_name", "Not available")))}<br><br>'
            f'Final project, Analisis Data Statistik</div>', unsafe_allow_html=True)

    if raw is None:
        callout("hotel_reservations_clean_dataset.csv was not found. Place it in the same folder as app.py and reload.",
                "alert", "Dataset not found")
        st.stop()
    if "booking_status" not in raw.columns:
        callout("The dataset has no <code>booking_status</code> column, which this dashboard requires.", "alert", "Invalid dataset")
        st.stop()

    df = prepare_data(raw)

    if page == "Executive Overview":
        page_overview(df, summary)
    elif page == "Exploratory Analysis":
        page_eda(df)
    elif page == "Model Performance":
        page_models(summary, holdout, cv, meta)
    elif page == "Cancellation Drivers":
        page_drivers(df, meta)
    elif page == "Prediction Center":
        page_prediction(df, meta)
    elif page == "Dataset Explorer":
        page_explorer(df)
    else:
        page_methodology(df, meta, summary, holdout, cv)

    st.markdown("<hr style='border:0;border-top:1px solid #D9E0E8;margin-top:3rem'>", unsafe_allow_html=True)
    st.caption("StayWise: Hotel Reservation Cancellation Analytics. Findings describe associations in the supplied data and do not establish causality.")


main()
