import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.base import clone
from sklearn.metrics import precision_recall_curve, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold

# ───────────────────────── Konfigurasi ─────────────────────────
APP_DIR = Path(__file__).parent
BEST_MODEL_PATH = APP_DIR / "best_hotel_cancellation_model.joblib"
ALL_MODELS_PATH = APP_DIR / "all_hotel_cancellation_models.joblib"
META_PATH = APP_DIR / "model_metadata.json"
DATA_PATH = APP_DIR / "hotel_reservations_clean_dataset.csv"

st.set_page_config(page_title="Hotel Cancellation Insight", page_icon="◆", layout="wide", initial_sidebar_state="collapsed")

PALETTES = {
    "Sunset": dict(brand="#FF6B35", brand2="#E63B7A", safe="#12B8A6", risk="#E11D48", amber="#FFC53D", sky="#4DA3FF", extra="#A78BFA",
                   hero="radial-gradient(520px 260px at 90% 0%,rgba(255,197,61,.28),transparent 60%),radial-gradient(560px 320px at 0% 100%,rgba(18,184,166,.28),transparent 60%),linear-gradient(120deg,#26073A 0%,#5E1A6B 45%,#B02A6B 80%,#F0603A 115%)",
                   shadow="rgba(94,26,107,.35)", ring="#FFC53D", ringin="#2E0A40", hl1="#FFC53D", hl2="#FF7A45", ew="#FFD79A", rgb="255,107,53"),
    "Ocean": dict(brand="#1677FF", brand2="#00B8D9", safe="#1FC58C", risk="#FF5C5C", amber="#FFC145", sky="#0EA5E9", extra="#A78BFA",
                  hero="radial-gradient(520px 260px at 90% 0%,rgba(0,184,217,.5),transparent 60%),radial-gradient(560px 320px at 0% 100%,rgba(255,92,92,.25),transparent 60%),linear-gradient(120deg,#021A33 0%,#0A3D75 55%,#0F78C8 100%)",
                  shadow="rgba(10,61,117,.35)", ring="#FFC145", ringin="#06264A", hl1="#7DE9F5", hl2="#FFC145", ew="#9BE7F2", rgb="22,119,255"),
    "Emerald": dict(brand="#B07D1B", brand2="#E9C46A", safe="#2A9D8F", risk="#E76F51", amber="#E9C46A", sky="#5B8FB9", extra="#C084FC",
                    hero="radial-gradient(520px 260px at 90% 0%,rgba(233,196,106,.42),transparent 60%),radial-gradient(560px 320px at 0% 100%,rgba(42,157,143,.35),transparent 60%),linear-gradient(120deg,#06201B 0%,#0D4A3C 55%,#1B7A5E 100%)",
                    shadow="rgba(13,74,60,.35)", ring="#E9C46A", ringin="#0A2F27", hl1="#F6D98A", hl2="#F4A261", ew="#F6D98A", rgb="176,125,27"),
    "Violet": dict(brand="#6D5BF7", brand2="#A15CFF", safe="#18B79A", risk="#FF5A7A", amber="#FFB547", sky="#38BDF8", extra="#A78BFA",
                   hero="radial-gradient(520px 260px at 90% 0%,rgba(255,90,122,.5),transparent 60%),radial-gradient(560px 320px at 0% 100%,rgba(24,183,154,.32),transparent 60%),linear-gradient(120deg,#14102B 0%,#291A68 55%,#4630C2 100%)",
                   shadow="rgba(41,26,104,.32)", ring="#FF5A7A", ringin="#1B1350", hl1="#FFB547", hl2="#FF5A7A", ew="#FFD79A", rgb="109,91,247"),
}
DEFAULT_PALETTE = "Sunset"
PAL = PALETTES[st.session_state.get("palette", DEFAULT_PALETTE)]
NAVY, TEAL, CORAL, GOLD, SKY = PAL["brand"], PAL["safe"], PAL["risk"], PAL["amber"], PAL["sky"]


def rgba_(hex_color, alpha):
    h = hex_color.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{alpha})"
STATUS_COLORS = {"Not_Canceled": TEAL, "Canceled": CORAL}
MODEL_COLORS = {"Logistic Regression": SKY, "Random Forest": TEAL, "XGBoost": GOLD}
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
METRICS = {"accuracy": "Accuracy", "sensitivity": "Sensitivity", "specificity": "Specificity", "roc_auc": "ROC AUC"}

LABELS = {
    "lead_time": "Lead time", "avg_price_per_room": "Average room price",
    "no_of_special_requests": "Special requests", "arrival_date": "Arrival date",
    "arrival_month_cos": "Seasonality (month cos)", "arrival_month_sin": "Seasonality (month sin)",
    "total_nights": "Total nights", "no_of_week_nights": "Weekday nights",
    "no_of_weekend_nights": "Weekend nights", "arrival_year": "Arrival year",
    "total_guests": "Total guests", "no_of_adults": "Number of adults", "no_of_children": "Number of children",
    "repeated_guest": "Repeat guest", "required_car_parking_space": "Needs parking",
    "no_of_previous_cancellations": "Cancellation history",
    "no_of_previous_bookings_not_canceled": "Successful booking history",
}


def pretty_feature(name: str) -> str:
    name = name.split("__", 1)[-1]
    if name in LABELS:
        return LABELS[name]
    for prefix in ("market_segment_type_", "room_type_reserved_", "type_of_meal_plan_"):
        if name.startswith(prefix):
            kind = {"market_segment_type_": "Segment", "room_type_reserved_": "Room",
                    "type_of_meal_plan_": "Meal"}[prefix]
            return f"{kind}: {name[len(prefix):]}"
    return name.replace("_", " ").title()


CSS = r"""
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,600;9..144,700&family=Manrope:wght@400;500;600;700;800&display=swap');
:root{--brand:__BRAND__;--brand2:__BRAND2__;--safe:__SAFE__;--risk:__RISK__;--amber:__AMBER__;--line:rgba(128,128,128,.22);--soft:rgba(128,128,128,.07);}
html,body,.stApp,[class*="css"],button,input,textarea,select{font-family:'Manrope',sans-serif;}
h1,h2,h3,h4{font-family:'Fraunces',serif!important;letter-spacing:-.015em;font-weight:600!important;}
h3{font-size:1.55rem!important;margin-top:1.4rem!important;}
header[data-testid="stHeader"]{background:transparent;}
#MainMenu,footer{visibility:hidden;}
section[data-testid="stSidebar"],[data-testid="stSidebarCollapsedControl"],[data-testid="collapsedControl"]{display:none;}
.block-container{max-width:1240px;padding-top:1.4rem;padding-bottom:3rem;animation:fadeUp .5s ease both;}
@keyframes fadeUp{from{opacity:0;transform:translateY(12px)}to{opacity:1;transform:none}}
hr{border-color:var(--line)!important;}
.mast{display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:.6rem;margin-bottom:.8rem;}
.brand{font-family:'Fraunces',serif;font-size:1.3rem;font-weight:600;display:flex;align-items:center;gap:.6rem;}
.brand .dot{width:14px;height:14px;border-radius:50%;background:linear-gradient(135deg,var(--brand),var(--risk));box-shadow:0 0 0 4px rgba(__RGB__,.20);}
.meta span{display:inline-block;font-size:.74rem;font-weight:700;padding:.3rem .75rem;border:1px solid var(--line);border-radius:999px;margin-left:.4rem;opacity:.85;}
.sec{margin:1rem 0 1.3rem;}
.eyebrow{font-size:.72rem;font-weight:800;letter-spacing:.18em;text-transform:uppercase;color:var(--brand);}
.ttl{font-family:'Fraunces',serif;font-size:2.5rem;line-height:1.08;font-weight:600;letter-spacing:-.02em;margin:.25rem 0 .4rem;}
.lede{opacity:.68;max-width:780px;font-size:1.02rem;line-height:1.55;}
.hero{display:flex;align-items:center;justify-content:space-between;gap:2rem;border-radius:28px;padding:2.9rem 3.1rem;color:#fff;margin:.4rem 0 1.6rem;position:relative;overflow:hidden;
background:__HERO__;
box-shadow:0 24px 60px __SHADOW__;}
.hero:before{content:"";position:absolute;inset:0;pointer-events:none;background-image:linear-gradient(rgba(255,255,255,.05) 1px,transparent 1px),linear-gradient(90deg,rgba(255,255,255,.05) 1px,transparent 1px);background-size:46px 46px;-webkit-mask-image:linear-gradient(120deg,#000,transparent 70%);mask-image:linear-gradient(120deg,#000,transparent 70%);}
.hero-l{position:relative;max-width:700px;}
.eyebrow-w{font-size:.72rem;font-weight:800;letter-spacing:.2em;text-transform:uppercase;color:__EW__;margin-bottom:.9rem;}
.hero .ht{font-family:'Fraunces',serif;color:#fff;font-size:3.2rem;line-height:1.06;font-weight:600;letter-spacing:-.025em;margin:0 0 1rem;}
.hl{background:linear-gradient(90deg,__HL1__,__HL2__);-webkit-background-clip:text;background-clip:text;color:transparent;font-style:italic;}
.hero p{color:rgba(255,255,255,.78);font-size:1.06rem;line-height:1.6;margin:0 0 1.3rem;max-width:620px;}
.hchips span{display:inline-block;font-size:.76rem;font-weight:700;padding:.34rem .85rem;border-radius:999px;background:rgba(255,255,255,.1);border:1px solid rgba(255,255,255,.2);margin:0 .4rem .4rem 0;color:#fff;}
.hero-r{position:relative;flex:none;}
.ring{width:196px;height:196px;border-radius:50%;display:grid;place-items:center;background:conic-gradient(__RING__ calc(var(--p)*1%),rgba(255,255,255,.14) 0);box-shadow:0 0 60px rgba(255,255,255,.12);}
.ringin{width:146px;height:146px;border-radius:50%;background:__RINGIN__;display:flex;flex-direction:column;align-items:center;justify-content:center;color:#fff;}
.ringin b{font-family:'Fraunces',serif;font-size:2.7rem;font-weight:600;line-height:1;}
.ringin span{font-size:.7rem;font-weight:700;letter-spacing:.16em;text-transform:uppercase;opacity:.7;margin-top:.3rem;}
@media (max-width:900px){.hero{flex-direction:column;align-items:flex-start;padding:2rem 1.5rem;}.hero .ht{font-size:2.2rem;}.hero-r{display:none;}.ttl{font-size:1.9rem;}}
.kpi{position:relative;border-radius:18px;padding:1.2rem 1.25rem 1.05rem;background:var(--soft);border:1px solid var(--line);height:100%;overflow:hidden;transition:transform .25s,box-shadow .25s,border-color .25s;}
.kpi:before{content:"";position:absolute;left:1.25rem;top:0;width:34px;height:3px;border-radius:0 0 3px 3px;background:var(--c);}
.kpi:hover{transform:translateY(-4px);box-shadow:0 14px 30px rgba(0,0,0,.12);border-color:var(--c);}
.kpi .l{font-size:.68rem;font-weight:800;letter-spacing:.13em;text-transform:uppercase;opacity:.6;margin-top:.2rem;}
.kpi .v{font-family:'Fraunces',serif;font-size:2.15rem;font-weight:600;line-height:1.1;margin:.3rem 0 .15rem;}
.kpi .s{font-size:.8rem;opacity:.6;}
.kpi svg{position:absolute;right:1rem;bottom:.95rem;}
.insight{min-height:205px;border-radius:18px;padding:1.25rem 1.3rem;background:var(--soft);border:1px solid var(--line);border-left:4px solid var(--c);height:100%;}
.insight .big{font-family:'Fraunces',serif;font-size:1.9rem;font-weight:600;color:color-mix(in srgb,var(--c) 72%,currentColor);line-height:1.1;margin-bottom:.4rem;}
.insight .t{font-weight:800;margin-bottom:.25rem;}
.insight .d{font-size:.88rem;opacity:.72;line-height:1.5;}
.callout{border-radius:14px;padding:.85rem 1.1rem;margin:.7rem 0 1.1rem;background:color-mix(in srgb,var(--amber) 11%,transparent);border:1px solid color-mix(in srgb,var(--amber) 38%,transparent);}
.callout .lbl{display:block;font-size:.64rem;font-weight:800;letter-spacing:.17em;text-transform:uppercase;color:var(--amber);margin-bottom:.15rem;}
.chip{display:inline-flex;align-items:center;margin:.22rem .35rem .22rem 0;padding:.38rem .85rem;border-radius:999px;font-size:.84rem;border:1px solid var(--line);background:var(--soft);}
.chip:before{content:"";width:8px;height:8px;border-radius:50%;background:var(--c);margin-right:.5rem;}
.chip b{color:color-mix(in srgb,var(--c) 72%,currentColor);margin-left:.45rem;}
.step{padding:1.1rem 1.05rem;border-radius:16px;border:1px solid var(--line);background:var(--soft);height:100%;}
.step .n{font-family:'Fraunces',serif;font-size:2rem;font-weight:600;line-height:1;background:linear-gradient(120deg,var(--brand),var(--risk));-webkit-background-clip:text;background-clip:text;color:transparent;}
.step .t{font-weight:800;margin-top:.45rem;}.step .d{font-size:.8rem;opacity:.65;}
.verdict{border-radius:18px;padding:1.05rem 1.3rem;border:1px solid color-mix(in srgb,var(--c) 45%,transparent);background:color-mix(in srgb,var(--c) 13%,transparent);border-left:6px solid var(--c);font-family:'Fraunces',serif;font-size:1.3rem;font-weight:600;}
.verdict small{display:block;font-family:'Manrope',sans-serif;font-weight:500;font-size:.85rem;opacity:.75;margin-top:.2rem;}
.modelcard{border-radius:18px;padding:1.15rem 1.25rem;border:1px solid var(--line);border-top:4px solid var(--c);background:var(--soft);height:100%;}
.modelcard .crown:empty{display:none;}
.modelcard h3{margin-top:.3rem!important;}
.modelcard .crown{float:right;font-size:.66rem;font-weight:800;letter-spacing:.14em;text-transform:uppercase;color:var(--c);border:1px solid var(--c);border-radius:999px;padding:.12rem .55rem;}
[data-testid="stTab"] p{font-weight:700;}
[data-testid="stTab"][aria-selected="true"] p{color:var(--brand)!important;}
[data-testid="stTab"] > div[data-rac]{background:var(--brand)!important;background-color:var(--brand)!important;}
.stButton>button,.stDownloadButton>button{border-radius:999px;font-weight:700;padding:.45rem 1.3rem;}
button[kind="primary"],button[data-testid="stBaseButton-primary"]{background:linear-gradient(120deg,var(--brand),var(--brand2))!important;border:none!important;color:#fff!important;}
[data-testid="stMetric"]{background:var(--soft);border:1px solid var(--line);border-radius:16px;padding:.85rem 1.05rem;}
[data-testid="stExpander"]{border-radius:14px;border:1px solid var(--line);}
[data-testid="stButtonGroup"] button{font-weight:700;border-radius:999px!important;border:1px solid var(--line)!important;margin-right:.3rem;padding:.35rem 1.1rem;}
[data-testid="stButtonGroup"] button[aria-checked="true"]{background:var(--brand)!important;color:#fff!important;border-color:var(--brand)!important;box-shadow:0 6px 16px rgba(__RGB__,.35);}
[data-testid="stButtonGroup"] button[aria-checked="true"] *{color:#fff!important;}
[data-testid="stAppDeployButton"],[data-testid="stToolbar"]{display:none!important;}
.foot{text-align:center;opacity:.5;font-size:.8rem;margin-top:2rem;}
"""
for _k, _v in {"__BRAND__": PAL["brand"], "__BRAND2__": PAL["brand2"], "__SAFE__": PAL["safe"], "__RISK__": PAL["risk"], "__AMBER__": PAL["amber"],
               "__RGB__": PAL["rgb"], "__HERO__": PAL["hero"], "__SHADOW__": PAL["shadow"], "__EW__": PAL["ew"], "__HL1__": PAL["hl1"],
               "__HL2__": PAL["hl2"], "__RING__": PAL["ring"], "__RINGIN__": PAL["ringin"]}.items():
    CSS = CSS.replace(_k, _v)
st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)


def spark(vals, color, w=62, h=26):
    v = np.array(vals, dtype=float)
    if len(v) < 2 or np.ptp(v) == 0:
        return ""
    x = np.linspace(2, w - 2, len(v))
    y = h - 3 - (v - v.min()) / np.ptp(v) * (h - 8)
    pts = " ".join(f"{p:.1f},{q:.1f}" for p, q in zip(x, y))
    return (f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}"><polyline points="{pts}" fill="none" stroke="{color}" '
            'stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/></svg>')


def kpi(label, value, sub, color, spark_vals=None):
    sp = spark(spark_vals, color) if spark_vals is not None else ""
    return (f'<div class="kpi" style="--c:{color}"><div class="l">{label}</div><div class="v">{value}</div>'
            f'<div class="s">{sub}</div>{sp}</div>')


def insight(emoji, big, title, desc, color):
    big_html = f'<div class="big">{big}</div>' if big else ""
    return (f'<div class="insight" style="--c:{color}">{big_html}<div class="t">{title}</div><div class="d">{desc}</div></div>')


def callout(text):
    st.markdown(f'<div class="callout"><span class="lbl">Takeaway</span>{text}</div>', unsafe_allow_html=True)


def section(eyebrow, title, lede=""):
    lede_html = f'<div class="lede">{lede}</div>' if lede else ""
    st.markdown(f'<div class="sec"><div class="eyebrow">{eyebrow}</div><div class="ttl">{title}</div>{lede_html}</div>',
                unsafe_allow_html=True)


def style_fig(fig, height=420):
    fig.update_layout(height=height, margin=dict(l=8, r=8, t=56, b=8), legend_title_text="",
                      font=dict(family="Manrope, sans-serif", size=13),
                      title=dict(font=dict(family="Fraunces, serif", size=18), x=0, xanchor="left"),
                      hoverlabel=dict(font_family="Manrope", bordercolor="rgba(0,0,0,0)"), barcornerradius=6)
    fig.update_xaxes(showgrid=False, zeroline=False, linecolor="rgba(128,128,128,.3)")
    fig.update_yaxes(gridcolor="rgba(128,128,128,.14)", zeroline=False)
    return fig


# ───────────────────────── Loader ─────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)
    df["canceled"] = (df["booking_status"] == "Canceled").astype(int)
    df["total_nights"] = df["no_of_weekend_nights"] + df["no_of_week_nights"]
    df["lead_bin"] = pd.cut(df["lead_time"], [-1, 7, 30, 90, 180, 1000],
                            labels=["≤ 7 days", "8–30 days", "31–90 days", "91–180 days", "> 180 days"])
    df["price_bin"] = pd.qcut(df["avg_price_per_room"], 5, duplicates="drop")
    df["price_bin"] = df["price_bin"].apply(lambda x: f"{x.left:.0f}–{x.right:.0f}").astype(str)
    df["period"] = df["arrival_year"].astype(str) + "-" + df["arrival_month"].astype(str).str.zfill(2)
    return df


@st.cache_data
def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


@st.cache_data
def load_csv(name):
    p = APP_DIR / name
    return pd.read_csv(p) if p.exists() else None


@st.cache_resource(show_spinner="Loading prediction model…")
def load_best_model():
    return joblib.load(BEST_MODEL_PATH)


@st.cache_resource(show_spinner="Loading all three models…")
def load_all_models():
    return joblib.load(ALL_MODELS_PATH)


def create_model_features(d):
    d = d.copy()
    d["total_nights"] = d["no_of_weekend_nights"] + d["no_of_week_nights"]
    d["total_guests"] = d["no_of_adults"] + d["no_of_children"]
    m = d["arrival_month"].astype(float)
    d["arrival_month_sin"] = np.sin(2 * np.pi * (m - 1) / 12)
    d["arrival_month_cos"] = np.cos(2 * np.pi * (m - 1) / 12)
    return d.drop(columns=["arrival_month"])


def rate(df, mask):
    sub = df[mask]
    return sub["canceled"].mean() * 100 if len(sub) else float("nan")


LEADS = ["≤ 7 days", "8–30 days", "31–90 days", "91–180 days", "> 180 days"]


def band(p):
    return "High" if p >= 0.5 else ("Medium" if p >= 0.3 else "Low")


@st.cache_data(show_spinner=False)
def compute_oof():
    """Out-of-fold predictions (5-fold CV) from the best model; cached so they are not recomputed."""
    cache = APP_DIR / "oof_probabilities.npy"
    if cache.exists():
        arr = np.load(cache)
        if len(arr) == len(df_all):
            return arr
    cols = meta["raw_numeric_features"] + meta["raw_categorical_features"]
    X = create_model_features(df_all[cols])
    y = df_all["canceled"].values
    base_model, oof = load_best_model(), np.zeros(len(y))
    for tr, va in StratifiedKFold(5, shuffle=True, random_state=42).split(X, y):
        mdl = clone(base_model).fit(X.iloc[tr], y[tr])
        oof[va] = mdl.predict_proba(X.iloc[va])[:, 1]
    try:
        np.save(cache, oof)
    except Exception:
        pass
    return oof


def oof_or_prompt():
    if (APP_DIR / "oof_probabilities.npy").exists() or st.session_state.get("oof_ready"):
        return compute_oof()
    st.info("This section uses **out-of-fold** predictions (5-fold CV) recomputed from your best model "
            "— so nothing leaks from the training data. One-time only, about 30 seconds to 1 minute.")
    if st.button("Compute now", type="primary"):
        with st.spinner("Retraining 5 folds for out-of-fold predictions…"):
            compute_oof()
        st.session_state["oof_ready"] = True
        st.rerun()
    return None


def reference_row():
    ref = dict(meta["numeric_defaults"])
    for c in meta["raw_categorical_features"]:
        ref[c] = df_all[c].mode()[0]
    return ref


missing = [p.name for p in (BEST_MODEL_PATH, META_PATH, DATA_PATH) if not p.exists()]
if missing:
    st.error("The following files are missing from the same folder as app.py: " + ", ".join(missing))
    st.stop()

df_all = load_data()
meta = load_json(META_PATH)
best_name = meta["best_model_name"]
summary = load_csv("model_comparison_summary.csv")
overall_rate = df_all["canceled"].mean() * 100

# ───────────────────────── Navigation ─────────────────────────
PAGES = ["Overview", "Explore", "Segments", "Models", "Simulator", "Batch", "Value", "Insights"]
auc = None
if summary is not None:
    row = summary[(summary["model"] == best_name) & (summary["evaluation"] == "Stratified 10-Fold CV")]
    if len(row):
        auc = float(row["roc_auc_mean"].iloc[0])
auc_txt = f" · AUC {auc:.3f}" if auc else ""
mc1, mc2 = st.columns([4.2, 1])
mc1.markdown(f'<div class="mast"><div class="brand"><span class="dot"></span>Hotel Cancellation Insight</div>'
             f'<div class="meta"><span>{len(df_all):,} reservations</span><span>2017–2018</span><span>{best_name}{auc_txt}</span></div></div>',
             unsafe_allow_html=True)
mc2.selectbox("Color theme", list(PALETTES), index=list(PALETTES).index(DEFAULT_PALETTE), key="palette",
              format_func=lambda x: f"Theme: {x}", label_visibility="collapsed")
_sel = st.segmented_control("Navigation", PAGES, default=PAGES[0], key="nav", label_visibility="collapsed")
if _sel is None:
    _sel = st.session_state.get("_last_nav", PAGES[0])
st.session_state["_last_nav"] = _sel
page = _sel

# ═════════════════════════ 1. BERANDA ═════════════════════════
if page == PAGES[0]:
    st.markdown(
        f"""<div class="hero"><div class="hero-l"><div class="eyebrow-w">Data story · Machine learning</div>
<div class="ht">Out of 100 rooms booked, how many are <span class="hl">actually filled?</span></div>
<p>About <b>{overall_rate:.0f} out of 100</b> reservations in this dataset end up canceled. Explore who cancels most often, when, and why, then try predicting the risk yourself.</p>
<div class="hchips"><span>{len(df_all):,} reservations</span><span>2017–2018</span><span>{best_name}{auc_txt}</span></div></div>
<div class="hero-r"><div class="ring" style="--p:{overall_rate:.1f}"><div class="ringin"><b>{overall_rate:.0f}%</b><span>canceled</span></div></div></div></div>""",
        unsafe_allow_html=True,
    )
    n, nc = len(df_all), int(df_all["canceled"].sum())
    c = st.columns(5)
    mt = df_all.groupby(["arrival_year", "arrival_month"])["canceled"].agg(["size", "mean"])
    cards = [
        ("Total reservations", f"{n:,}", "clean data rows", NAVY, mt["size"].tolist()),
        ("Canceled", f"{nc:,}", "status Canceled", CORAL, None),
        ("Fulfilled", f"{n - nc:,}", "status Not_Canceled", TEAL, None),
        ("Cancellation rate", f"{overall_rate:.1f}%", "monthly trend", GOLD, (mt["mean"] * 100).tolist()),
        ("Average lead time", f"{df_all['lead_time'].mean():.0f} days", f"median {df_all['lead_time'].median():.0f} days", SKY, None),
    ]
    for col, (l, v, s_, clr, sp) in zip(c, cards):
        col.markdown(kpi(l, v, s_, clr, sp), unsafe_allow_html=True)

    st.markdown("### Four most interesting findings")
    r_short = rate(df_all, df_all["lead_time"] <= 30)
    r_long = rate(df_all, df_all["lead_time"] > 180)
    r_req0 = rate(df_all, df_all["no_of_special_requests"] == 0)
    r_req1 = rate(df_all, df_all["no_of_special_requests"] >= 1)
    seg_rate = df_all.groupby("market_segment_type")["canceled"].mean().mul(100)
    r_rep = rate(df_all, df_all["repeated_guest"] == 1)
    r_new = rate(df_all, df_all["repeated_guest"] == 0)
    c = st.columns(4)
    c[0].markdown(insight("", f"{r_long:.0f}%", "Booked too far ahead",
                          f"Reservations with a lead time > 180 days are canceled {r_long:.0f}% of the time, vs {r_short:.0f}% when ≤ 30 days.", CORAL), unsafe_allow_html=True)
    c[1].markdown(insight("", f"{r_req0:.0f}% → {r_req1:.0f}%", "Special requests = commitment",
                          "Guests who include at least one special request cancel far less often.", TEAL), unsafe_allow_html=True)
    c[2].markdown(insight("", f"{seg_rate.idxmax()}", "Riskiest segment",
                          f"Cancellation rate {seg_rate.max():.0f}%; safest segment: {seg_rate.idxmin()} ({seg_rate.min():.0f}%).", GOLD), unsafe_allow_html=True)
    c[3].markdown(insight("", f"{r_rep:.1f}%", "Loyal guests almost never cancel",
                          f"Repeat guests cancel {r_rep:.1f}%, while new guests cancel {r_new:.0f}%.", SKY), unsafe_allow_html=True)

    st.markdown("### Spot a risky guest in 3 seconds")
    d0 = df_all
    sig = {
        "Lead time > 180 days": d0["lead_time"] > 180, "Lead time ≤ 7 days": d0["lead_time"] <= 7,
        "Online segment": d0["market_segment_type"] == "Online", "Corporate segment": d0["market_segment_type"] == "Corporate",
        "Offline segment": d0["market_segment_type"] == "Offline", "No special requests": d0["no_of_special_requests"] == 0,
        "≥ 2 special requests": d0["no_of_special_requests"] >= 2, "Repeat guest": d0["repeated_guest"] == 1,
        "Canceled before": d0["no_of_previous_cancellations"] > 0, "Needs parking": d0["required_car_parking_space"] == 1,
        "Traveling with children": d0["no_of_children"] > 0, "Stays ≥ 5 nights": d0["total_nights"] >= 5,
        "Room price > 150": d0["avg_price_per_room"] > 150, "No meal plan selected": d0["type_of_meal_plan"] == "Not Selected",
    }
    sr = sorted(((k, rate(d0, m_)) for k, m_ in sig.items()), key=lambda x: -x[1])
    red = "".join(f'<span class="chip" style="--c:{CORAL}">{k} <b>{v:.0f}%</b></span>' for k, v in sr[:5])
    green = "".join(f'<span class="chip" style="--c:{TEAL}">{k} <b>{v:.0f}%</b></span>' for k, v in sr[::-1][:5])
    cc = st.columns(2)
    cc[0].markdown(f"**Warning signals** (number = % canceled)<br>{red}", unsafe_allow_html=True)
    cc[1].markdown(f"**Safe signals**<br>{green}", unsafe_allow_html=True)
    st.markdown("&nbsp;")
    left, right = st.columns([1, 1.6])
    with left:
        counts = df_all["booking_status"].value_counts().reset_index()
        counts.columns = ["Status", "Count"]
        fig = px.pie(counts, names="Status", values="Count", hole=0.62, color="Status",
                     color_discrete_map=STATUS_COLORS, title="Reservation status composition")
        fig.update_traces(textinfo="percent", textfont_size=15)
        fig.add_annotation(text=f"<b>{overall_rate:.0f}%</b><br>canceled", showarrow=False, font=dict(size=22))
        st.plotly_chart(style_fig(fig, 380), width="stretch")
    with right:
        t = df_all.groupby(["arrival_year", "arrival_month"]).agg(res=("canceled", "size"), rate=("canceled", "mean")).reset_index()
        t["label"] = t["arrival_month"].apply(lambda m: MONTHS[m - 1]) + " " + t["arrival_year"].astype(str)
        fig = go.Figure()
        fig.add_bar(x=t["label"], y=t["res"], name="Reservations", marker_color=rgba_(NAVY, .40))
        fig.add_scatter(x=t["label"], y=t["rate"] * 100, name="Cancellation rate (%)", yaxis="y2",
                        mode="lines+markers", line=dict(color=CORAL, width=3))
        fig.update_layout(title="Booking pulse: volume vs cancellation rate",
                          yaxis2=dict(overlaying="y", side="right", showgrid=False, ticksuffix="%"),
                          legend=dict(orientation="h", y=-0.25))
        st.plotly_chart(style_fig(fig, 380), width="stretch")

    st.markdown("### Analysis journey")
    steps = [("Data", "Cleaning & binary target"), ("EDA", "Patterns & correlations"), ("3 Model", "LogReg · RF · XGBoost"),
             ("Evaluation",  "Holdout & 10-Fold CV"), ("Dashboard", "Prediction simulator")]
    for col, (i, (t, d)) in zip(st.columns(5), enumerate(steps, 1)):
        col.markdown(f'<div class="step"><div class="n">{i}</div><div class="t">{t}</div><div class="d">{d}</div></div>', unsafe_allow_html=True)
    st.info("Use the navigation bar above to explore. Want to try it right away? Open **Simulator**.")

# ═════════════════════════ 2. JELAJAH DATA ═════════════════════════
elif page == PAGES[1]:
    section("Explore", "Data Explorer", "Set the filters, then browse the tabs below. All charts are interactive: hover, zoom, or click the legend.")
    with st.expander("Data filters", expanded=False):
        f1, f2, f3 = st.columns(3)
        years = f1.multiselect("Arrival year", sorted(df_all["arrival_year"].unique()), default=sorted(df_all["arrival_year"].unique()))
        segs = f2.multiselect("Market segment", sorted(df_all["market_segment_type"].unique()), default=sorted(df_all["market_segment_type"].unique()))
        rooms = f3.multiselect("Room type", sorted(df_all["room_type_reserved"].unique()), default=sorted(df_all["room_type_reserved"].unique()))
    df = df_all[df_all["arrival_year"].isin(years) & df_all["market_segment_type"].isin(segs) & df_all["room_type_reserved"].isin(rooms)]
    if df.empty:
        st.warning("No data matches the filters. Loosen your filters.")
        st.stop()
    m = st.columns(3)
    m[0].metric("Selected reservations", f"{len(df):,}")
    m[1].metric("Cancellation rate", f"{df['canceled'].mean() * 100:.1f}%", f"{df['canceled'].mean() * 100 - overall_rate:+.1f} pt vs overall" if abs(df['canceled'].mean() * 100 - overall_rate) >= 0.05 else None, delta_color="inverse")
    m[2].metric("Average room price", f"{df['avg_price_per_room'].mean():.1f}")

    t1, t2, t3, t4, t7, t5, t6 = st.tabs(["Lead Time", "Price & Requests", "Seasonality", "Guest Profile", "Stay & History", "Correlation", "Data"])

    with t1:
        g = df.groupby("lead_bin", observed=True).agg(rate=("canceled", "mean"), n=("canceled", "size")).reset_index()
        g["rate"] *= 100
        fig = px.bar(g, x="lead_bin", y="rate", color="rate", text=g["rate"].round(1).astype(str) + "%",
                     color_continuous_scale=[TEAL, GOLD, CORAL], hover_data={"n": ":,"},
                     labels={"lead_bin": "Time from booking to arrival", "rate": "Cancellation rate (%)"},
                     title="The earlier it's booked, the higher the chance of cancellation")
        fig.update_layout(coloraxis_showscale=False)
        st.plotly_chart(style_fig(fig), width="stretch")
        callout(f"Reservations with the longest lead time have a cancellation rate of <b>{g['rate'].iloc[-1]:.0f}%</b>, "
                f"versus <b>{g['rate'].iloc[0]:.0f}%</b> for last-minute bookings (≤ 7 days).")
        fig = px.histogram(df, x="lead_time", color="booking_status", nbins=60, barmode="overlay", opacity=0.65,
                           color_discrete_map=STATUS_COLORS, title="Lead time distribution by status")
        st.plotly_chart(style_fig(fig, 340), width="stretch")

    with t2:
        a, b = st.columns(2)
        g = df.groupby("no_of_special_requests").agg(rate=("canceled", "mean"), n=("canceled", "size")).reset_index()
        g["rate"] *= 100
        fig = px.bar(g, x="no_of_special_requests", y="rate", text=g["rate"].round(1).astype(str) + "%", hover_data={"n": ":,"},
                     color="rate", color_continuous_scale=[TEAL, GOLD, CORAL],
                     labels={"no_of_special_requests": "Number of special requests", "rate": "Cancellation rate (%)"},
                     title="Special requests vs cancellation")
        fig.update_layout(coloraxis_showscale=False)
        a.plotly_chart(style_fig(fig), width="stretch")
        fig = px.box(df, x="booking_status", y="avg_price_per_room", color="booking_status", color_discrete_map=STATUS_COLORS,
                     title="Room price distribution by status", labels={"avg_price_per_room": "Average price", "booking_status": ""})
        fig.update_layout(showlegend=False)
        b.plotly_chart(style_fig(fig), width="stretch")
        fig = px.density_heatmap(df, x="lead_time", y="avg_price_per_room", z="canceled", histfunc="avg", nbinsx=25, nbinsy=25,
                                 color_continuous_scale=[TEAL, GOLD, CORAL], range_color=[0, 1],
                                 labels={"lead_time": "Lead time (days)", "avg_price_per_room": "Room price", "canceled": "Cancel rate"},
                                 title="Risk map: lead time × price combinations (red = cancellation-prone)")
        st.plotly_chart(style_fig(fig, 460), width="stretch")

    with t3:
        g = df.groupby("arrival_month").agg(rate=("canceled", "mean"), n=("canceled", "size")).reset_index()
        g["bulan"] = g["arrival_month"].apply(lambda x: MONTHS[x - 1])
        fig = go.Figure()
        fig.add_bar(x=g["bulan"], y=g["n"], name="Reservations", marker_color=rgba_(NAVY, .35))
        fig.add_scatter(x=g["bulan"], y=g["rate"] * 100, name="Cancellation rate (%)", yaxis="y2", mode="lines+markers",
                        line=dict(color=CORAL, width=3), marker=dict(size=9))
        fig.update_layout(title="Busy season isn't always safe season", yaxis2=dict(overlaying="y", side="right", showgrid=False, ticksuffix="%"),
                          legend=dict(orientation="h", y=-0.2))
        st.plotly_chart(style_fig(fig), width="stretch")
        hm = df.pivot_table(index="market_segment_type", columns="arrival_month", values="canceled", aggfunc="mean").mul(100)
        hm.columns = [MONTHS[c - 1] for c in hm.columns]
        fig = px.imshow(hm, text_auto=".0f", aspect="auto", color_continuous_scale=[TEAL, GOLD, CORAL],
                        title="Cancellation rate (%) — segment × month", labels=dict(color="%"))
        st.plotly_chart(style_fig(fig, 340), width="stretch")
        top = g.loc[g["rate"].idxmax()]
        callout(f"Month with the highest cancellation rate: <b>{top['bulan']}</b> ({top['rate'] * 100:.0f}%). Safest month: "
                f"<b>{g.loc[g['rate'].idxmin(), 'bulan']}</b> ({g['rate'].min() * 100:.0f}%).")

    with t4:
        cat = st.radio("Compare by", ["market_segment_type", "room_type_reserved", "type_of_meal_plan"],
                       format_func=lambda x: {"market_segment_type": "Market segment", "room_type_reserved": "Room type", "type_of_meal_plan": "Meal plan"}[x],
                       horizontal=True)
        g = df.groupby(cat).agg(rate=("canceled", "mean"), n=("canceled", "size")).reset_index().sort_values("rate")
        g["rate"] *= 100
        fig = px.bar(g, y=cat, x="rate", orientation="h", color="rate", color_continuous_scale=[TEAL, GOLD, CORAL],
                     text=g["rate"].round(1).astype(str) + "%", hover_data={"n": ":,"}, labels={"rate": "Cancellation rate (%)", cat: ""})
        fig.update_layout(coloraxis_showscale=False)
        st.plotly_chart(style_fig(fig, 380), width="stretch")
        sb = df.groupby(["market_segment_type", "room_type_reserved"]).agg(n=("canceled", "size"), rate=("canceled", "mean")).reset_index()
        sb["rate"] *= 100
        fig = px.sunburst(sb, path=["market_segment_type", "room_type_reserved"], values="n", color="rate",
                          color_continuous_scale=[TEAL, GOLD, CORAL], title="Profile map: size = number of reservations, color = cancellation rate (%)")
        st.plotly_chart(style_fig(fig, 520), width="stretch")

    with t7:
        a, b = st.columns(2)
        g = df.assign(m=np.minimum(df["total_nights"], 10)).groupby("m").agg(rate=("canceled", "mean"), n=("canceled", "size")).reset_index()
        g["rate"] *= 100
        fig = px.line(g, x="m", y="rate", markers=True, hover_data={"n": ":,"}, title="Length of stay vs cancellation",
                      labels={"m": "Total nights (10 = 10+)", "rate": "Cancellation rate (%)"})
        fig.update_traces(line=dict(color=CORAL, width=3), marker=dict(size=10))
        a.plotly_chart(style_fig(fig, 360), width="stretch")
        g = df.assign(h=np.minimum(df["no_of_previous_cancellations"], 3)).groupby("h").agg(rate=("canceled", "mean"), n=("canceled", "size")).reset_index()
        g["rate"] *= 100
        g["h"] = g["h"].map({0: "0", 1: "1", 2: "2", 3: "3+"})
        fig = px.bar(g, x="h", y="rate", text=g["rate"].round(0).astype(int).astype(str) + "%", hover_data={"n": ":,"}, title="Previous cancellation history",
                     labels={"h": "Previous cancellations", "rate": "Cancellation rate (%)"}, color="rate", color_continuous_scale=[TEAL, GOLD, CORAL])
        fig.update_layout(coloraxis_showscale=False)
        b.plotly_chart(style_fig(fig, 360), width="stretch")
        gg = df.assign(guests=np.minimum(df["no_of_adults"] + df["no_of_children"], 5).astype(str).replace("5", "5+"),
                       children=np.where(df["no_of_children"] > 0, "With children", "No children"))
        g = gg.groupby(["guests", "children"]).agg(rate=("canceled", "mean"), n=("canceled", "size")).reset_index()
        g["rate"] *= 100
        fig = px.bar(g, x="guests", y="rate", color="children", barmode="group", hover_data={"n": ":,"}, title="Party size",
                     labels={"guests": "Number of guests", "rate": "Cancellation rate (%)"}, color_discrete_sequence=[GOLD, SKY])
        st.plotly_chart(style_fig(fig, 360), width="stretch")
        wk = df.assign(jenis=np.where(df["no_of_weekend_nights"] > 0, "Weekend stay", "Weekdays only")).groupby("jenis")["canceled"].mean().mul(100)
        callout(f"Weekend stay: <b>{wk.get('Weekend stay', float('nan')):.0f}%</b> canceled;  "
                f"weekdays only: <b>{wk.get('Weekdays only', float('nan')):.0f}%</b>.")

    with t5:
        num = ["no_of_adults", "no_of_children", "no_of_weekend_nights", "no_of_week_nights", "required_car_parking_space", "lead_time",
               "arrival_year", "arrival_month", "repeated_guest", "no_of_previous_cancellations", "no_of_previous_bookings_not_canceled",
               "avg_price_per_room", "no_of_special_requests", "canceled"]
        corr = df[num].corr()["canceled"].drop("canceled").sort_values()
        cdf = pd.DataFrame({"Feature": [LABELS.get(i, i) for i in corr.index], "Correlation": corr.values})
        fig = px.bar(cdf, x="Correlation", y="Feature", orientation="h", color="Correlation", color_continuous_scale=[TEAL, "#E5E7EB", CORAL],
                     color_continuous_midpoint=0, title="Correlation of each feature with cancellation")
        fig.update_layout(coloraxis_showscale=False)
        st.plotly_chart(style_fig(fig, 480), width="stretch")
        fig = px.imshow(df[num].corr(), color_continuous_scale=[NAVY, "#F5F3FF", CORAL], zmin=-1, zmax=1, aspect="auto", title="Full correlation matrix")
        st.plotly_chart(style_fig(fig, 600), width="stretch")
        st.caption("Correlation indicates association, not causation.")

    with t6:
        q = st.text_input("Search Booking ID (e.g. INN00010)")
        view = df[df["booking_id"].str.contains(q, case=False)] if q else df
        st.dataframe(view.drop(columns=["lead_bin", "price_bin", "period", "canceled"]).head(1000), width="stretch", height=380)
        st.download_button("Download filtered data (CSV)", view.to_csv(index=False).encode("utf-8"), "hotel_filtered.csv", "text/csv")

# ═════════════════════════ 3. ARENA MODEL ═════════════════════════
elif page == PAGES[2]:
    section("Segments", "Risk Segmentation", "Who cancels most often? Combining guest profiles reveals patterns invisible from any single variable.")
    d = df_all.copy()
    d["Lead"] = d["lead_bin"].astype(str)
    d["Requests"] = np.where(d["no_of_special_requests"] > 0, "Has special requests", "No requests")
    d["Guest"] = np.where(d["repeated_guest"] == 1, "Repeat guest", "New guest")
    keys = ["Lead", "market_segment_type", "Requests", "Guest"]
    prof = d.groupby(keys).agg(n=("canceled", "size"), batal=("canceled", "sum")).reset_index()
    prof["rate"] = prof["batal"] / prof["n"] * 100
    prof["lift"] = prof["rate"] / overall_rate
    prof["share"] = prof["batal"] / d["canceled"].sum() * 100
    prof["Profile"] = prof["market_segment_type"] + " · " + prof["Lead"] + " · " + prof["Requests"] + " · " + prof["Guest"]
    minn = st.slider("Minimum reservations per profile (to avoid misleading numbers)", 50, 1000, 300, 50)
    pf = prof[prof["n"] >= minn]
    t1, t2, t3, t4 = st.tabs(["Risky & safe profiles", "Profile map", "Risk concentration", "Persona builder"])
    colcfg = {"rate": st.column_config.ProgressColumn("Cancel rate (%)", format="%.1f", min_value=0, max_value=100),
              "lift": st.column_config.NumberColumn("Lift", format="%.2fx", help="Profile rate ÷ average rate"),
              "n": st.column_config.NumberColumn("Reservations", format="%d"),
              "share": st.column_config.NumberColumn("% of all cancellations", format="%.1f%%")}
    with t1:
        a, b = st.columns(2)
        a.markdown("#### Most cancellation-prone")
        a.dataframe(pf.sort_values("rate", ascending=False).head(10)[["Profile", "n", "rate", "lift", "share"]], column_config=colcfg, hide_index=True, width="stretch")
        b.markdown("#### Safest")
        b.dataframe(pf.sort_values("rate").head(10)[["Profile", "n", "rate", "lift", "share"]], column_config=colcfg, hide_index=True, width="stretch")
        worst = pf.sort_values("rate", ascending=False).iloc[0]
        callout(f"Riskiest profile: <b>{worst['Profile']}</b> — <b>{worst['rate']:.0f}%</b> canceled ({worst['lift']:.1f}× average) across {int(worst['n']):,} reservations.")
    with t2:
        tm = d.groupby(["market_segment_type", "Lead", "Requests"]).agg(n=("canceled", "size"), rate=("canceled", "mean")).reset_index()
        tm["rate"] *= 100
        fig = px.treemap(tm, path=["market_segment_type", "Lead", "Requests"], values="n", color="rate", color_continuous_scale=[TEAL, GOLD, CORAL],
                         range_color=[0, 100], title="Area = number of reservations · color = cancel rate (%)")
        st.plotly_chart(style_fig(fig, 560), width="stretch")
    with t3:
        pr = prof.sort_values("rate", ascending=False).reset_index(drop=True)
        pr["cum_res"] = pr["n"].cumsum() / pr["n"].sum() * 100
        pr["cum_can"] = pr["batal"].cumsum() / pr["batal"].sum() * 100
        fig = go.Figure()
        fig.add_scatter(x=[0] + pr["cum_res"].tolist(), y=[0] + pr["cum_can"].tolist(), fill="tozeroy", name="Profiles sorted from riskiest",
                        line=dict(color=CORAL, width=3), fillcolor=rgba_(CORAL, .18))
        fig.add_scatter(x=[0, 100], y=[0, 100], name="No segmentation", line=dict(color="gray", dash="dash"))
        fig.update_layout(title="Gain curve: how concentrated are cancellations?", xaxis_title="% of reservations (from riskiest profiles)",
                          yaxis_title="% of cancellations captured", legend=dict(orientation="h", y=-0.25))
        st.plotly_chart(style_fig(fig, 440), width="stretch")
        k = int((pr["cum_res"] >= 25).idxmax())
        callout(f"By monitoring just the <b>25% of reservations</b> with the riskiest profiles, you reach <b>{pr.loc[k, 'cum_can']:.0f}%</b> of all cancellations — "
                "no complex model needed, just profile rules.")
    with t4:
        st.markdown("Pick guest characteristics and see their risk versus the average.")
        c1, c2, c3, c4 = st.columns(4)
        p_lead = c1.selectbox("Lead time", LEADS, index=2)
        p_seg = c2.selectbox("Segment", sorted(d["market_segment_type"].unique()), index=sorted(d["market_segment_type"].unique()).index("Online"))
        p_req = c3.selectbox("Requests", ["No requests", "Has special requests"])
        p_gst = c4.selectbox("Guest type", ["New guest", "Repeat guest"])
        sub = d[(d["Lead"] == p_lead) & (d["market_segment_type"] == p_seg) & (d["Requests"] == p_req) & (d["Guest"] == p_gst)]
        if len(sub) < 20:
            st.warning(f"Only {len(sub)} matching reservations — too few to draw conclusions.")
        else:
            r_ = sub["canceled"].mean() * 100
            k = st.columns(3)
            k[0].markdown(kpi("Persona cancel rate", f"{r_:.1f}%", f"{len(sub):,} reservations", CORAL if r_ > overall_rate else TEAL), unsafe_allow_html=True)
            k[1].markdown(kpi("Versus average", f"{r_ / overall_rate:.2f}×", f"average {overall_rate:.1f}%", GOLD), unsafe_allow_html=True)
            k[2].markdown(kpi("Average price", f"{sub['avg_price_per_room'].mean():.0f}", f"median lead time {sub['lead_time'].median():.0f} days", NAVY), unsafe_allow_html=True)

elif page == PAGES[3]:
    section("Models", "Model Arena", "Three algorithms, one dataset, one set of rules. Which one spots cancellations best?")
    if summary is None:
        st.warning("model_comparison_summary.csv is missing from the app folder.")
        st.stop()
    method = st.radio("Evaluation method", ["Stratified 10-Fold CV", "Repeated Holdout"], horizontal=True)
    s = summary[summary["evaluation"] == method].set_index("model")
    winner = s["roc_auc_mean"].idxmax()
    cols = st.columns(len(s))
    for col, (name, r) in zip(cols, s.iterrows()):
        clr = MODEL_COLORS.get(name, NAVY)
        crown = "Best" if name == winner else ""
        col.markdown(
            f'<div class="modelcard" style="--c:{clr}"><span class="crown">{crown}</span><h3 style="margin:0">{name}</h3>'
            f'<div style="font-size:2rem;font-weight:700;font-family:Playfair Display,serif">{r["roc_auc_mean"]:.3f}</div>'
            f'<div style="opacity:.7;font-size:.8rem">ROC AUC (± {r["roc_auc_std"]:.3f})</div><hr style="opacity:.2">'
            f'Accuracy <b>{r["accuracy_mean"]:.1%}</b><br>Sensitivity <b>{r["sensitivity_mean"]:.1%}</b><br>Specificity <b>{r["specificity_mean"]:.1%}</b></div>',
            unsafe_allow_html=True)
    st.markdown("&nbsp;")
    a, b = st.columns(2)
    with a:
        fig = go.Figure()
        keys = list(METRICS)
        for name, r in s.iterrows():
            vals = [r[f"{k}_mean"] for k in keys]
            fig.add_scatterpolar(r=vals + vals[:1], theta=[METRICS[k] for k in keys] + [METRICS[keys[0]]], name=name,
                                 fill="toself", opacity=0.55, line=dict(color=MODEL_COLORS.get(name)))
        fig.update_layout(title="Model strength profile", polar=dict(radialaxis=dict(range=[0.5, 1])))
        st.plotly_chart(style_fig(fig, 430), width="stretch")
    with b:
        long = []
        for name, r in s.iterrows():
            for k, lab in METRICS.items():
                long.append({"Model": name, "Metric": lab, "Score": r[f"{k}_mean"], "Std": r[f"{k}_std"]})
        fig = px.bar(pd.DataFrame(long), x="Metric", y="Score", color="Model", barmode="group", error_y="Std",
                     color_discrete_map=MODEL_COLORS, title="Mean score ± standard deviation")
        fig.update_yaxes(range=[0.5, 1])
        st.plotly_chart(style_fig(fig, 430), width="stretch")
    w = s.loc[winner]
    callout(f"<b>{winner}</b> leads with ROC AUC {w['roc_auc_mean']:.3f} and sensitivity {w['sensitivity_mean']:.0%}: "
            f"out of 100 truly canceled reservations, about {w['sensitivity_mean'] * 100:.0f} are detected.")

    st.markdown("### How stable is each model?")
    det = load_csv("10_fold_cv_detail.csv") if method == "Stratified 10-Fold CV" else load_csv("repeated_holdout_detail.csv")
    if det is not None:
        mk = st.selectbox("Metric", list(METRICS), format_func=METRICS.get)
        fig = px.violin(det, x="model", y=mk, color="model", box=True, points="all", color_discrete_map=MODEL_COLORS)
        fig.update_layout(showlegend=False, xaxis_title="")
        st.plotly_chart(style_fig(fig, 400), width="stretch")

    st.markdown("### Which features matter most?")
    fi = load_csv("feature_importance.csv")
    if fi is not None:
        topn = st.slider("Show top N features", 5, 20, 10)
        fi = fi.head(topn).copy()
        fi["Feature"] = fi["feature"].apply(pretty_feature)
        fig = px.bar(fi.iloc[::-1], x="importance", y="Feature", orientation="h", color="importance",
                     color_continuous_scale=[GOLD, CORAL], title=f"Feature importance — {best_name}")
        fig.update_layout(coloraxis_showscale=False)
        st.plotly_chart(style_fig(fig, 120 + 34 * topn), width="stretch")
        callout(f"Strongest feature: <b>{fi['Feature'].iloc[0]}</b> ({fi['importance'].iloc[0]:.0%} contribution). "
                "Importance reflects predictive contribution, not causation.")

    st.markdown("### ROC, Precision-Recall & Threshold Curves")
    oof = oof_or_prompt()
    if oof is not None:
        y_ = df_all["canceled"].values
        th = st.slider("Classification threshold", 0.10, 0.90, 0.50, 0.05)
        pred = oof >= th
        tp, fp = int((pred & (y_ == 1)).sum()), int((pred & (y_ == 0)).sum())
        fn, tn = int((~pred & (y_ == 1)).sum()), int((~pred & (y_ == 0)).sum())
        sens, spec, prec = tp / (tp + fn), tn / (tn + fp), tp / max(tp + fp, 1)
        k = st.columns(4)
        k[0].metric("Sensitivity", f"{sens:.1%}")
        k[1].metric("Specificity", f"{spec:.1%}")
        k[2].metric("Precision", f"{prec:.1%}")
        k[3].metric("Accuracy", f"{(tp + tn) / len(y_):.1%}")
        r1, r2 = st.tabs(["ROC & PR", "Confusion matrix & trade-off"])
        with r1:
            a, b = st.columns(2)
            fpr, tpr, _ = roc_curve(y_, oof)
            fig = go.Figure()
            fig.add_scatter(x=fpr, y=tpr, name=f"AUC = {roc_auc_score(y_, oof):.3f}", line=dict(color=TEAL, width=3), fill="tozeroy", fillcolor=rgba_(TEAL, .15))
            fig.add_scatter(x=[1 - spec], y=[sens], mode="markers", name="Selected threshold", marker=dict(size=14, color=CORAL, line=dict(width=2, color="white")))
            fig.add_scatter(x=[0, 1], y=[0, 1], line=dict(dash="dash", color="gray"), name="Random")
            fig.update_layout(title="ROC Curve (out-of-fold)", xaxis_title="False Positive Rate", yaxis_title="True Positive Rate", legend=dict(orientation="h", y=-0.25))
            a.plotly_chart(style_fig(fig, 400), width="stretch")
            pp, rr, _ = precision_recall_curve(y_, oof)
            fig = go.Figure()
            fig.add_scatter(x=rr, y=pp, line=dict(color=GOLD, width=3), name="PR")
            fig.add_scatter(x=[sens], y=[prec], mode="markers", marker=dict(size=14, color=CORAL, line=dict(width=2, color="white")), name="Selected threshold")
            fig.add_hline(y=y_.mean(), line_dash="dash", line_color="gray", annotation_text="baseline (prevalence)")
            fig.update_layout(title="Precision–Recall Curve", xaxis_title="Recall (Sensitivity)", yaxis_title="Precision", legend=dict(orientation="h", y=-0.25))
            b.plotly_chart(style_fig(fig, 400), width="stretch")
            q = pd.DataFrame({"p": oof, "y": y_})
            q["bin"] = pd.qcut(q["p"], 10, duplicates="drop")
            cal = q.groupby("bin", observed=True).agg(pred=("p", "mean"), actual=("y", "mean")).reset_index()
            fig = go.Figure()
            fig.add_scatter(x=cal["pred"], y=cal["actual"], mode="lines+markers", name="Model", line=dict(color=SKY, width=3), marker=dict(size=9))
            fig.add_scatter(x=[0, 1], y=[0, 1], line=dict(dash="dash", color="gray"), name="Ideal calibration")
            fig.update_layout(title="Calibration: does '70%' really mean 70%?", xaxis_title="Predicted probability (mean per decile)", yaxis_title="Actual cancellation proportion")
            st.plotly_chart(style_fig(fig, 380), width="stretch")
        with r2:
            a, b = st.columns([1, 1.3])
            cm = pd.DataFrame([[tn, fp], [fn, tp]], index=["Actual: Not canceled", "Actual: Canceled"], columns=["Predicted: Not canceled", "Predicted: Canceled"])
            fig = px.imshow(cm, text_auto=",d", color_continuous_scale=[[0, rgba_(TEAL, .15)], [1, TEAL]], title=f"Confusion matrix @ {th:.2f}")
            fig.update_layout(coloraxis_showscale=False)
            a.plotly_chart(style_fig(fig, 380), width="stretch")
            ts = np.linspace(0.05, 0.95, 91)
            rows = []
            for t_ in ts:
                pr_ = oof >= t_
                tp_ = (pr_ & (y_ == 1)).sum()
                rows.append((t_, tp_ / (y_ == 1).sum(), ((~pr_) & (y_ == 0)).sum() / (y_ == 0).sum(), tp_ / max(pr_.sum(), 1)))
            tr = pd.DataFrame(rows, columns=["threshold", "Sensitivity", "Specificity", "Precision"]).melt("threshold", var_name="Metric", value_name="Score")
            fig = px.line(tr, x="threshold", y="Score", color="Metric", title="Trade-off: as the threshold moves, so do the metrics",
                          color_discrete_sequence=[CORAL, TEAL, GOLD])
            fig.add_vline(x=th, line_dash="dot", line_color="gray")
            b.plotly_chart(style_fig(fig, 380), width="stretch")
            callout(f"At threshold {th:.2f}, the model flags <b>{tp + fp:,}</b> reservations as risky and captures <b>{tp:,}</b> of <b>{tp + fn:,}</b> actual cancellations. "
                    "A lower threshold = more cancellations captured, but more false alarms.")
        st.caption("Recomputed in the app with 5-fold CV on the best model; figures may differ slightly from the notebook's 10-fold results.")

    imgs = [("07_roc_curve_oof.png", "ROC Curve (out-of-fold)"), ("08_confusion_matrix_random_forest.png", "Confusion Matrix — Random Forest")]
    avail = [(APP_DIR / f, c) for f, c in imgs if (APP_DIR / f).exists()]
    if avail:
        with st.expander("Notebook gallery"):
            for col, (p, c) in zip(st.columns(len(avail)), avail):
                col.image(str(p), caption=c)
    with st.expander("How to read the metrics (plain language)"):
        st.markdown("""
- **Sensitivity** — of all reservations that *truly canceled*, the percentage the model flagged.
- **Specificity** — of all reservations that *did not cancel*, the percentage correctly recognized.
- **Accuracy** — the percentage of all predictions that are correct.
- **ROC AUC** — ability to separate the two classes; 0.5 = random guessing, 1.0 = perfect.
- **Threshold** 0.50 is used for all models to keep the comparison fair.""")

# ═════════════════════════ 4. SIMULATOR ═════════════════════════
elif page == PAGES[4]:
    section("Simulator", "Prediction Simulator", "Build a reservation scenario and see its estimated cancellation risk instantly.")

    PRESETS = {
        "Pick a quick scenario…": {},
        "Last-minute backpacker (online)": dict(lead=5, seg="Online", adults=1, kids=0, wend=1, wk=1, price=70.0, req=0, rep=False, parking=False, meal="Not Selected", room="Room_Type 1"),
        "Business trip (corporate)": dict(lead=14, seg="Corporate", adults=1, kids=0, wend=0, wk=2, price=85.0, req=1, rep=True, parking=True, meal="Meal Plan 1", room="Room_Type 1"),
        "Family holiday booked far ahead": dict(lead=220, seg="Online", adults=2, kids=2, wend=2, wk=4, price=130.0, req=0, rep=False, parking=False, meal="Meal Plan 2", room="Room_Type 4"),
        "Romantic staycation": dict(lead=45, seg="Offline", adults=2, kids=0, wend=2, wk=0, price=110.0, req=3, rep=False, parking=True, meal="Meal Plan 1", room="Room_Type 1"),
    }
    DEFAULTS = dict(lead=57, seg="Online", adults=2, kids=0, wend=1, wk=2, price=100.0, req=0, rep=False, parking=False,
                    meal="Meal Plan 1", room="Room_Type 1", prevc=0, prevok=0, year=2018, month=8, day=16)
    for k, v in DEFAULTS.items():
        st.session_state.setdefault(f"sim_{k}", v)

    def apply_preset():
        for k, v in PRESETS[st.session_state["sim_preset"]].items():
            st.session_state[f"sim_{k}"] = v

    st.selectbox("Quick start", list(PRESETS), key="sim_preset", on_change=apply_preset)
    left, right = st.columns([1.15, 1])
    cat = meta["category_options"]
    with left:
        t1, t2, t3, t4 = st.tabs(["Booking", "Arrival", "Guests", "History"])
        with t1:
            c1, c2 = st.columns(2)
            c1.selectbox("Market segment", cat["market_segment_type"], key="sim_seg")
            c2.selectbox("Room type", cat["room_type_reserved"], key="sim_room")
            c1.selectbox("Meal plan", cat["type_of_meal_plan"], key="sim_meal")
            c2.number_input("Average room price", 0.0, 600.0, step=5.0, key="sim_price")
            st.slider("Lead time (days between booking & arrival)", 0, 450, key="sim_lead")
            c1.slider("Special requests", 0, 5, key="sim_req")
            c2.checkbox("Needs a parking space", key="sim_parking")
        with t2:
            c1, c2, c3 = st.columns(3)
            c1.selectbox("Year", [2017, 2018], key="sim_year")
            c2.selectbox("Month", range(1, 13), format_func=lambda x: MONTHS[x - 1], key="sim_month")
            c3.number_input("Day", 1, 31, key="sim_day")
            c1.slider("Weekend nights", 0, 7, key="sim_wend")
            c2.slider("Weekday nights", 0, 17, key="sim_wk")
        with t3:
            c1, c2 = st.columns(2)
            c1.slider("Adults", 0, 4, key="sim_adults")
            c2.slider("Children", 0, 10, key="sim_kids")
        with t4:
            st.checkbox("Repeat guest (has stayed before)", key="sim_rep")
            c1, c2 = st.columns(2)
            c1.number_input("Previous cancellations", 0, 13, key="sim_prevc")
            c2.number_input("Previous successful bookings", 0, 58, key="sim_prevok")

    S = st.session_state
    base = {
        "no_of_adults": S.sim_adults, "no_of_children": S.sim_kids, "no_of_weekend_nights": S.sim_wend, "no_of_week_nights": S.sim_wk,
        "type_of_meal_plan": S.sim_meal, "required_car_parking_space": int(S.sim_parking), "room_type_reserved": S.sim_room,
        "lead_time": S.sim_lead, "arrival_year": S.sim_year, "arrival_month": S.sim_month, "arrival_date": S.sim_day,
        "market_segment_type": S.sim_seg, "repeated_guest": int(S.sim_rep), "no_of_previous_cancellations": S.sim_prevc,
        "no_of_previous_bookings_not_canceled": S.sim_prevok, "avg_price_per_room": float(S.sim_price), "no_of_special_requests": S.sim_req,
    }
    model = load_best_model()
    cols_order = meta["raw_numeric_features"] + meta["raw_categorical_features"]

    def predict(rows, mdl=model):
        d = pd.DataFrame(rows)[cols_order]
        return mdl.predict_proba(create_model_features(d))[:, 1]

    # Skenario what-if
    scen = {}
    if base["no_of_special_requests"] < 5:
        scen["Add 1 special request"] = {**base, "no_of_special_requests": base["no_of_special_requests"] + 1}
    if base["lead_time"] > 30:
        scen["Shorten lead time to 30 days"] = {**base, "lead_time": 30}
    if base["lead_time"] < 400:
        scen["Book earlier (+90 days)"] = {**base, "lead_time": base["lead_time"] + 90}
    if base["market_segment_type"] != "Corporate":
        scen["Corporate segment"] = {**base, "market_segment_type": "Corporate"}
    if base["market_segment_type"] != "Online":
        scen["Online segment"] = {**base, "market_segment_type": "Online"}
    if base["repeated_guest"] == 0:
        scen["Repeat guest"] = {**base, "repeated_guest": 1}
    scen["Room price +20%"] = {**base, "avg_price_per_room": base["avg_price_per_room"] * 1.2}
    scen["Room price −20%"] = {**base, "avg_price_per_room": base["avg_price_per_room"] * 0.8}
    probs = predict([base] + list(scen.values()))
    p, deltas = float(probs[0]), (probs[1:] - probs[0]) * 100

    with right:
        if p >= 0.5:
            clr, head, sub = CORAL, "HIGH risk — predicted CANCELED", "Action needed: reconfirm / deposit policy"
        elif p >= 0.3:
            clr, head, sub = GOLD, "MEDIUM risk", "Below the 0.50 threshold, but worth monitoring"
        else:
            clr, head, sub = TEAL, "LOW risk — predicted NOT CANCELED", "Reservation looks safe"
        fig = go.Figure(go.Indicator(mode="gauge+number", value=p * 100, number=dict(suffix="%", font=dict(size=46)),
                                     title=dict(text="Cancellation probability"),
                                     gauge=dict(axis=dict(range=[0, 100]), bar=dict(color=clr, thickness=0.3),
                                                steps=[dict(range=[0, 30], color=rgba_(TEAL, .25)), dict(range=[30, 50], color=rgba_(GOLD, .28)),
                                                       dict(range=[50, 100], color=rgba_(CORAL, .25))],
                                                threshold=dict(line=dict(color="gray", width=4), value=50))))
        st.plotly_chart(style_fig(fig, 300), width="stretch")
        st.markdown(f'<div class="verdict" style="--c:{clr}">{head}<small>{sub}</small></div>', unsafe_allow_html=True)

    st.markdown("### What if…? (what-if analysis)")
    wf = pd.DataFrame({"Scenario": list(scen), "Risk change (pts)": deltas}).sort_values("Risk change (pts)")
    wf["arah"] = np.where(wf["Risk change (pts)"] < 0, "Risk decreases", "Risk increases")
    fig = px.bar(wf, x="Risk change (pts)", y="Scenario", orientation="h", color="arah",
                 color_discrete_map={"Risk decreases": TEAL, "Risk increases": CORAL}, text=wf["Risk change (pts)"].map("{:+.1f}".format))
    fig.update_layout(yaxis_title="", xaxis_title="Change in cancellation probability (percentage points)")
    st.plotly_chart(style_fig(fig, 80 + 42 * len(wf)), width="stretch")
    best_s = wf.iloc[0]
    if best_s["Risk change (pts)"] < -0.5:
        callout(f"Most effective change according to the model: <b>{best_s['Scenario']}</b> ({best_s['Risk change (pts)']:+.1f} pt).")
    st.caption("This is a simulation based on data patterns, not a guarantee of cause and effect. Classification threshold 0.50.")

    st.markdown("### Why this number? (contribution per factor)")
    ref = reference_row()
    ref["arrival_year"], ref["arrival_month"], ref["arrival_date"] = 2018, 8, 16
    groups = {
        "Lead time": ["lead_time"], "Room price": ["avg_price_per_room"], "Special requests": ["no_of_special_requests"],
        "Market segment": ["market_segment_type"], "Room type": ["room_type_reserved"], "Meal plan": ["type_of_meal_plan"],
        "Parking": ["required_car_parking_space"], "Length of stay": ["no_of_weekend_nights", "no_of_week_nights"],
        "Guest composition": ["no_of_adults", "no_of_children"], "Arrival date": ["arrival_year", "arrival_month", "arrival_date"],
        "Guest history": ["repeated_guest", "no_of_previous_cancellations", "no_of_previous_bookings_not_canceled"],
    }
    ab_rows = [{**base, **{c: ref[c] for c in cs}} for cs in groups.values()]
    contrib = (p - predict(ab_rows)) * 100
    ex = pd.DataFrame({"Factor": list(groups), "Contribution": contrib}).sort_values("Contribution")
    ex["arah"] = np.where(ex["Contribution"] >= 0, "Raises risk", "Lowers risk")
    fig = px.bar(ex, x="Contribution", y="Factor", orientation="h", color="arah", text=ex["Contribution"].map("{:+.1f}".format),
                 color_discrete_map={"Raises risk": CORAL, "Lowers risk": TEAL},
                 labels={"Contribution": "Difference vs 'typical' guest (percentage points)", "Factor": ""})
    st.plotly_chart(style_fig(fig, 90 + 38 * len(ex)), width="stretch")
    up = ex.sort_values("Contribution", ascending=False).iloc[0]
    callout(f"Biggest risk driver: <b>{up['Factor']}</b> ({up['Contribution']:+.1f} pt). Each factor is compared to a 'typical' value (data median/mode) "
            "with other factors held fixed — a simple ablation approach, not SHAP.")

    if ALL_MODELS_PATH.exists() and st.toggle("Compare predictions of all three models"):
        allm = load_all_models()
        res = {n: float(predict([base], mm)[0]) * 100 for n, mm in allm.items()}
        fig = px.bar(x=list(res), y=list(res.values()), color=list(res), color_discrete_map=MODEL_COLORS,
                     text=[f"{v:.1f}%" for v in res.values()], labels={"x": "", "y": "Cancellation probability (%)"})
        fig.update_layout(showlegend=False, yaxis_range=[0, 100])
        st.plotly_chart(style_fig(fig, 320), width="stretch")

# ═════════════════════════ 6. PREDIKSI MASSAL ═════════════════════════
elif page == PAGES[5]:
    section("Batch", "Batch Prediction", "Upload a list of reservations, get a risk score for each, then download the results.")
    cols_order = meta["raw_numeric_features"] + meta["raw_categorical_features"]
    tmpl = df_all.sample(8, random_state=7)[["booking_id"] + cols_order]
    c1, c2 = st.columns([2, 1])
    up = c1.file_uploader("Upload reservations CSV", type="csv", help="Required columns must match the template (booking_id optional).")
    c2.download_button("Download CSV template", tmpl.to_csv(index=False).encode("utf-8"), "reservation_template.csv", "text/csv")
    use_demo = c2.button("Try with 500 sample records")
    data = None
    if up is not None:
        data = pd.read_csv(up)
    elif use_demo or st.session_state.get("batch_demo"):
        st.session_state["batch_demo"] = True
        data = df_all.sample(500, random_state=11)[["booking_id"] + cols_order].reset_index(drop=True)
    if data is not None:
        lack = [c for c in cols_order if c not in data.columns]
        if lack:
            st.error("Missing columns: " + ", ".join(lack))
            st.stop()
        X_in = data[cols_order].copy()
        for c in meta["raw_numeric_features"]:
            X_in[c] = pd.to_numeric(X_in[c], errors="coerce")
        probs = load_best_model().predict_proba(create_model_features(X_in))[:, 1]
        out = data.copy()
        out.insert(1 if "booking_id" in out.columns else 0, "cancel_prob", probs)
        out.insert(2 if "booking_id" in out.columns else 1, "risk", [band(x) for x in probs])
        out = out.sort_values("cancel_prob", ascending=False).reset_index(drop=True)
        k = st.columns(4)
        k[0].markdown(kpi("Reservations scored", f"{len(out):,}", "rows", NAVY), unsafe_allow_html=True)
        k[1].markdown(kpi("High risk", f"{(out['risk'] == 'High').sum():,}", "prob ≥ 50%", CORAL), unsafe_allow_html=True)
        k[2].markdown(kpi("Medium risk", f"{(out['risk'] == 'Medium').sum():,}", "30–50%", GOLD), unsafe_allow_html=True)
        k[3].markdown(kpi("Expected cancellations", f"{probs.sum():.0f}", f"average {probs.mean():.0%} per reservation", TEAL), unsafe_allow_html=True)
        st.markdown("&nbsp;")
        a, b = st.columns(2)
        fig = px.histogram(out, x="cancel_prob", nbins=30, color="risk", color_discrete_map={"High": CORAL, "Medium": GOLD, "Low": TEAL}, title="Risk score distribution")
        a.plotly_chart(style_fig(fig, 340), width="stretch")
        bc = out["risk"].value_counts().reset_index()
        bc.columns = ["Risk", "Count"]
        fig = px.pie(bc, names="Risk", values="Count", hole=0.55, color="Risk", color_discrete_map={"High": CORAL, "Medium": GOLD, "Low": TEAL}, title="Risk level composition")
        b.plotly_chart(style_fig(fig, 340), width="stretch")
        st.dataframe(out, column_config={"cancel_prob": st.column_config.ProgressColumn("Cancellation probability", format="%.2f", min_value=0, max_value=1)}, hide_index=True, width="stretch", height=380)
        st.download_button("Download predictions (CSV)", out.to_csv(index=False).encode("utf-8"), "prediction_results.csv", "text/csv", type="primary")

# ═════════════════════════ 7. NILAI BISNIS ═════════════════════════
elif page == PAGES[6]:
    section("Value", "Business Value", "How much would the hotel gain by acting (e.g. calling or requesting a deposit) on reservations flagged as risky?")
    oof = oof_or_prompt()
    if oof is None:
        st.stop()
    y_ = df_all["canceled"].values
    value = (df_all["avg_price_per_room"] * df_all["total_nights"].clip(lower=1)).values
    st.markdown("#### Your assumptions")
    c = st.columns(4)
    cost = c[0].number_input("Intervention cost / reservation", 0.0, 200.0, 5.0, 1.0, help="E.g. staff cost to call or send a reminder.")
    succ = c[1].slider("Intervention success rate", 0, 100, 30, 5, format="%d%%", help="Share of would-be cancelers who are successfully retained.") / 100
    marg = c[2].slider("Room revenue margin", 10, 100, 40, 5, format="%d%%") / 100
    th = c[3].slider("Action threshold", 0.05, 0.95, 0.50, 0.05)

    def net(t):
        f = oof >= t
        return succ * marg * value[f & (y_ == 1)].sum() - cost * f.sum()

    ts = np.linspace(0.05, 0.95, 91)
    nets = np.array([net(t) for t in ts])
    t_best = ts[nets.argmax()]
    f = oof >= th
    tp = int((f & (y_ == 1)).sum())
    gain = succ * marg * value[f & (y_ == 1)].sum()
    spend = cost * f.sum()
    k = st.columns(4)
    k[0].markdown(kpi("Reservations acted on", f"{f.sum():,}", f"{f.mean():.0%} of all", NAVY), unsafe_allow_html=True)
    k[1].markdown(kpi("Cancellations captured", f"{tp / y_.sum():.0%}", f"precision {tp / max(f.sum(), 1):.0%}", GOLD), unsafe_allow_html=True)
    k[2].markdown(kpi("Reservations saved", f"{tp * succ:,.0f}", "estimated", TEAL), unsafe_allow_html=True)
    k[3].markdown(kpi("Net profit", f"{gain - spend:,.0f}", "dataset price units", CORAL if gain - spend < 0 else TEAL), unsafe_allow_html=True)
    st.markdown("&nbsp;")
    a, b = st.columns([1, 1.4])
    wf = go.Figure(go.Waterfall(x=["Margin saved", "Intervention cost", "Net"], measure=["relative", "relative", "total"], y=[gain, -spend, 0],
                                increasing=dict(marker=dict(color=TEAL)), decreasing=dict(marker=dict(color=CORAL)), totals=dict(marker=dict(color=NAVY))))
    wf.update_layout(title="From action to profit")
    a.plotly_chart(style_fig(wf, 400), width="stretch")
    fig = go.Figure()
    fig.add_scatter(x=ts, y=nets, line=dict(color=GOLD, width=3), name="Net profit", fill="tozeroy", fillcolor=rgba_(GOLD, .15))
    fig.add_scatter(x=[t_best], y=[nets.max()], mode="markers+text", text=[f"optimum {t_best:.2f}"], textposition="top center",
                    marker=dict(size=14, color=TEAL, line=dict(width=2, color="white")), name="Optimal threshold")
    fig.add_scatter(x=[th], y=[net(th)], mode="markers", marker=dict(size=12, color=CORAL), name="Your choice")
    fig.update_layout(title="Which threshold is most profitable?", xaxis_title="Threshold", yaxis_title="Net profit", legend=dict(orientation="h", y=-0.25))
    b.plotly_chart(style_fig(fig, 400), width="stretch")
    all_net = net(0.0)
    callout(f"With your assumptions, the most profitable threshold is ≈ <b>{t_best:.2f}</b> (net profit <b>{nets.max():,.0f}</b>). "
            f"Acting on <i>all</i> reservations yields <b>{all_net:,.0f}</b> — the model helps choose who is worth contacting.")
    st.caption("Reservation value = average room price × number of nights. Results are a simulation based on the assumptions you set; "
               "intervention effectiveness should be tested through A/B experiments.")

# ═════════════════════════ 8. INSIGHT & AKSI ═════════════════════════
else:
    section("Insights", "Insights & Actions", "From numbers to decisions: action hypotheses hotel management can test.")
    acts = [
        ("", "Manage long-lead reservations", f"Lead time > 180 days has a cancellation rate of {rate(df_all, df_all['lead_time'] > 180):.0f}%. Consider deposits, non-refundable rates, or reconfirmation as arrival approaches.", CORAL),
        ("", "Encourage personalization", f"Guests with special requests cancel {rate(df_all, df_all['no_of_special_requests'] >= 1):.0f}% vs {rate(df_all, df_all['no_of_special_requests'] == 0):.0f}% without. Offer a preference form (floor, pillow, late check-in) at booking.", TEAL),
        ("", "Watch the online channel", f"Online segment cancels {rate(df_all, df_all['market_segment_type'] == 'Online'):.0f}%, Corporate only {rate(df_all, df_all['market_segment_type'] == 'Corporate'):.0f}%. Test different cancellation policies per channel.", GOLD),
        ("", "Nurture loyal guests", f"Repeat guests cancel {rate(df_all, df_all['repeated_guest'] == 1):.1f}%. A loyalty program can be the most stable source of occupancy.", SKY),
        ("", "Measured overbooking", "Use the model's probabilities to decide how many buffer rooms to hold each day, instead of a fixed number.", NAVY),
        ("", "Prioritize follow-up", "Reservations with probability ≥ 50% can get reminders or schedule-adjustment offers first.", PAL["extra"]),
    ]
    for i in range(0, len(acts), 3):
        for col, (e, t, d, c) in zip(st.columns(3), acts[i:i + 3]):
            col.markdown(insight(e, "", t, d, c), unsafe_allow_html=True)
        st.markdown("&nbsp;")
    st.markdown("### Important notes")
    st.markdown("""
- **Association ≠ causation.** Findings show patterns, not proof that changing one factor automatically reduces cancellations.
- **Limited data scope**: 2017–2018 and a single dataset source; performance may differ at other hotels or in other periods.
- **Baseline model.** No hyperparameter tuning was done; the 0.50 threshold can be adjusted to the cost of empty rooms vs. the cost of overbooking.
- **Sensitivity vs. specificity** should be balanced according to the hotel's operational goals.""")
    with st.expander("Data dictionary"):
        st.dataframe(pd.DataFrame([
            ("no_of_adults / no_of_children", "Number of adult / child guests"), ("no_of_weekend_nights / no_of_week_nights", "Weekend / weekday nights"),
            ("type_of_meal_plan", "Selected meal plan"), ("required_car_parking_space", "Requires parking (1 = yes)"),
            ("room_type_reserved", "Room type (anonymized)"), ("lead_time", "Days between booking and arrival"),
            ("arrival_year / month / date", "Arrival date"), ("market_segment_type", "Booking channel/segment"),
            ("repeated_guest", "Repeat guest (1 = yes)"), ("no_of_previous_cancellations", "Number of previous cancellations"),
            ("no_of_previous_bookings_not_canceled", "Number of previous successful bookings"), ("avg_price_per_room", "Average room price per night"),
            ("no_of_special_requests", "Number of special requests"), ("booking_status", "Target: Canceled / Not_Canceled")],
            columns=["Column", "Meaning"]), hide_index=True, width="stretch")
    with st.expander("About the data"):
        st.markdown("""Dataset **Hotel Reservations Classification** (Kaggle). One row = one reservation. Target: `booking_status`
(`Canceled` = 1, `Not_Canceled` = 0). Model: Logistic Regression, Random Forest, XGBoost, evaluated with Repeated Stratified Holdout (80:20 × 10) and Stratified 10-Fold CV.""")

st.markdown("---")
st.markdown('<div class="foot">Hotel Cancellation Insight · Statistical Data Analysis Final Project</div>', unsafe_allow_html=True)
