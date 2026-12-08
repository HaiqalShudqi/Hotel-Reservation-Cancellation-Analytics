import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ───────────────────────── Konfigurasi ─────────────────────────
APP_DIR = Path(__file__).parent
BEST_MODEL_PATH = APP_DIR / "best_hotel_cancellation_model.joblib"
ALL_MODELS_PATH = APP_DIR / "all_hotel_cancellation_models.joblib"
META_PATH = APP_DIR / "model_metadata.json"
DATA_PATH = APP_DIR / "hotel_reservations_clean_dataset.csv"

st.set_page_config(page_title="Hotel Cancellation Insight", page_icon="🏨", layout="wide")

NAVY, TEAL, CORAL, GOLD = "#0B2545", "#14B8A6", "#F43F5E", "#F5B841"
STATUS_COLORS = {"Not_Canceled": TEAL, "Canceled": CORAL}
MODEL_COLORS = {"Logistic Regression": "#8B5CF6", "Random Forest": TEAL, "XGBoost": GOLD}
MONTHS = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]
METRICS = {"accuracy": "Accuracy", "sensitivity": "Sensitivity", "specificity": "Specificity", "roc_auc": "ROC AUC"}

LABELS = {
    "lead_time": "Lead time", "avg_price_per_room": "Harga rata-rata kamar",
    "no_of_special_requests": "Permintaan khusus", "arrival_date": "Tanggal kedatangan",
    "arrival_month_cos": "Musim (cos bulan)", "arrival_month_sin": "Musim (sin bulan)",
    "total_nights": "Total malam", "no_of_week_nights": "Malam hari kerja",
    "no_of_weekend_nights": "Malam akhir pekan", "arrival_year": "Tahun kedatangan",
    "total_guests": "Total tamu", "no_of_adults": "Jumlah dewasa", "no_of_children": "Jumlah anak",
    "repeated_guest": "Tamu berulang", "required_car_parking_space": "Butuh parkir",
    "no_of_previous_cancellations": "Riwayat pembatalan",
    "no_of_previous_bookings_not_canceled": "Riwayat booking sukses",
}


def pretty_feature(name: str) -> str:
    name = name.split("__", 1)[-1]
    if name in LABELS:
        return LABELS[name]
    for prefix in ("market_segment_type_", "room_type_reserved_", "type_of_meal_plan_"):
        if name.startswith(prefix):
            kind = {"market_segment_type_": "Segmen", "room_type_reserved_": "Kamar",
                    "type_of_meal_plan_": "Meal"}[prefix]
            return f"{kind}: {name[len(prefix):]}"
    return name.replace("_", " ").title()


# ───────────────────────── Gaya (CSS) ─────────────────────────
st.markdown(
    f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@700;800&family=Inter:wght@400;500;600&display=swap');
html, body, [class*="css"] {{ font-family: 'Inter', sans-serif; }}
h1, h2, h3 {{ font-family: 'Playfair Display', serif !important; letter-spacing: -0.01em; }}
.block-container {{ padding-top: 1.6rem; max-width: 1250px; }}
.hero {{ background: linear-gradient(135deg, {NAVY} 0%, #134074 55%, #0E7C86 100%);
  border-radius: 24px; padding: 2.4rem 2.6rem; color: #fff; position: relative; overflow: hidden;
  box-shadow: 0 18px 40px rgba(11,37,69,.25); margin-bottom: 1.4rem; }}
.hero:after {{ content: "🏨"; position: absolute; right: 2rem; top: .6rem; font-size: 7.5rem; opacity: .14; }}
.hero h1 {{ color: #fff; font-size: 2.6rem; margin: 0 0 .4rem 0; line-height: 1.15; }}
.hero p {{ color: #D6E4F0; font-size: 1.05rem; max-width: 760px; margin: 0; }}
.pill {{ display: inline-block; padding: .22rem .8rem; border-radius: 999px; font-size: .78rem; font-weight: 600;
  background: rgba(245,184,65,.2); color: {GOLD}; border: 1px solid rgba(245,184,65,.5); margin-bottom: .8rem; }}
.kpi {{ border-radius: 18px; padding: 1.1rem 1.3rem; background: rgba(128,128,128,.08);
  border: 1px solid rgba(128,128,128,.18); border-top: 5px solid var(--c); height: 100%;
  transition: transform .2s, box-shadow .2s; }}
.kpi:hover {{ transform: translateY(-4px); box-shadow: 0 10px 24px rgba(0,0,0,.12); }}
.kpi .v {{ font-size: 2rem; font-weight: 700; font-family: 'Playfair Display', serif; line-height: 1.1; }}
.kpi .l {{ font-size: .82rem; opacity: .75; text-transform: uppercase; letter-spacing: .06em; }}
.kpi .s {{ font-size: .82rem; opacity: .7; margin-top: .25rem; }}
.insight {{ border-radius: 18px; padding: 1.2rem 1.3rem; background: rgba(128,128,128,.07);
  border: 1px solid rgba(128,128,128,.18); height: 100%; }}
.insight .emoji {{ font-size: 1.8rem; }}
.insight .big {{ font-size: 1.7rem; font-weight: 700; color: var(--c); font-family: 'Playfair Display', serif; }}
.insight .t {{ font-weight: 600; margin: .2rem 0; }}
.insight .d {{ font-size: .9rem; opacity: .8; }}
.callout {{ border-left: 5px solid {GOLD}; background: rgba(245,184,65,.12); border-radius: 0 14px 14px 0;
  padding: .9rem 1.2rem; margin: .6rem 0 1rem 0; }}
.step {{ text-align: center; padding: 1rem .6rem; border-radius: 16px; background: rgba(128,128,128,.07);
  border: 1px dashed rgba(128,128,128,.35); height: 100%; }}
.step .n {{ width: 34px; height: 34px; line-height: 34px; border-radius: 50%; margin: 0 auto .4rem;
  background: {TEAL}; color: #fff; font-weight: 700; }}
.step .t {{ font-weight: 600; font-size: .95rem; }} .step .d {{ font-size: .8rem; opacity: .75; }}
.verdict {{ border-radius: 18px; padding: 1rem 1.3rem; color: #fff; text-align: center; font-size: 1.15rem;
  font-weight: 700; background: var(--c); box-shadow: 0 10px 24px rgba(0,0,0,.15); }}
.verdict small {{ display: block; font-weight: 400; opacity: .92; font-size: .85rem; margin-top: .2rem; }}
.modelcard {{ border-radius: 18px; padding: 1.1rem 1.2rem; border: 2px solid var(--c);
  background: rgba(128,128,128,.06); height: 100%; }}
.modelcard .crown {{ float: right; font-size: 1.4rem; }}
section[data-testid="stSidebar"] > div {{ background: linear-gradient(180deg, {NAVY}, #0E3A5F); }}
section[data-testid="stSidebar"] * {{ color: #E8F1F8 !important; }}
div[data-testid="stTabs"] button {{ font-weight: 600; }}
</style>
""",
    unsafe_allow_html=True,
)


def kpi(label, value, sub, color):
    return (f'<div class="kpi" style="--c:{color}"><div class="l">{label}</div>'
            f'<div class="v">{value}</div><div class="s">{sub}</div></div>')


def insight(emoji, big, title, desc, color):
    return (f'<div class="insight" style="--c:{color}"><div class="emoji">{emoji}</div>'
            f'<div class="big">{big}</div><div class="t">{title}</div><div class="d">{desc}</div></div>')


def callout(text):
    st.markdown(f'<div class="callout">💡 {text}</div>', unsafe_allow_html=True)


def style_fig(fig, height=420):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=50, b=10), legend_title_text="",
                      font=dict(family="Inter"))
    return fig


# ───────────────────────── Loader ─────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)
    df["canceled"] = (df["booking_status"] == "Canceled").astype(int)
    df["total_nights"] = df["no_of_weekend_nights"] + df["no_of_week_nights"]
    df["lead_bin"] = pd.cut(df["lead_time"], [-1, 7, 30, 90, 180, 1000],
                            labels=["≤ 7 hari", "8–30 hari", "31–90 hari", "91–180 hari", "> 180 hari"])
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


@st.cache_resource(show_spinner="Memuat model prediksi…")
def load_best_model():
    return joblib.load(BEST_MODEL_PATH)


@st.cache_resource(show_spinner="Memuat ketiga model…")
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


missing = [p.name for p in (BEST_MODEL_PATH, META_PATH, DATA_PATH) if not p.exists()]
if missing:
    st.error("File berikut belum ada di folder yang sama dengan app.py: " + ", ".join(missing))
    st.stop()

df_all = load_data()
meta = load_json(META_PATH)
best_name = meta["best_model_name"]
summary = load_csv("model_comparison_summary.csv")
overall_rate = df_all["canceled"].mean() * 100

# ───────────────────────── Sidebar ─────────────────────────
st.sidebar.markdown("## 🏨 Hotel Insight")
st.sidebar.caption("Memahami & memprediksi pembatalan reservasi")
PAGES = ["🏠 Beranda", "🔍 Jelajah Data", "🏆 Arena Model", "🔮 Simulator Prediksi", "🧭 Insight & Aksi"]
page = st.sidebar.radio("Navigasi", PAGES, label_visibility="collapsed")
st.sidebar.markdown("---")
st.sidebar.markdown(f"**Model utama**  \n{best_name}")
if summary is not None:
    row = summary[(summary["model"] == best_name) & (summary["evaluation"] == "Stratified 10-Fold CV")]
    if len(row):
        st.sidebar.markdown(f"**ROC AUC (10-Fold CV)**  \n{row['roc_auc_mean'].iloc[0]:.3f}")
st.sidebar.markdown(f"**Data**  \n{len(df_all):,} reservasi · 2017–2018")
st.sidebar.caption("Final Project Analisis Data Statistik")

# ═════════════════════════ 1. BERANDA ═════════════════════════
if page == PAGES[0]:
    st.markdown(
        f"""<div class="hero"><span class="pill">DATA STORY · MACHINE LEARNING</span>
<h1>Dari 100 kamar yang dipesan, berapa yang benar-benar terisi?</h1>
<p>Sekitar <b>{overall_rate:.0f} dari 100</b> reservasi di dataset ini berakhir dibatalkan. Telusuri siapa yang
paling sering membatalkan, kapan, dan mengapa — lalu coba sendiri memprediksi risikonya.</p></div>""",
        unsafe_allow_html=True,
    )
    n, nc = len(df_all), int(df_all["canceled"].sum())
    c = st.columns(5)
    cards = [
        ("Total reservasi", f"{n:,}", "baris data bersih", NAVY),
        ("Dibatalkan", f"{nc:,}", "status Canceled", CORAL),
        ("Terlaksana", f"{n - nc:,}", "status Not_Canceled", TEAL),
        ("Cancellation rate", f"{overall_rate:.1f}%", "rata-rata keseluruhan", GOLD),
        ("Lead time rata-rata", f"{df_all['lead_time'].mean():.0f} hari", f"median {df_all['lead_time'].median():.0f} hari", "#8B5CF6"),
    ]
    for col, (l, v, s, clr) in zip(c, cards):
        col.markdown(kpi(l, v, s, clr), unsafe_allow_html=True)

    st.markdown("### 📖 Empat temuan yang paling menarik")
    r_short = rate(df_all, df_all["lead_time"] <= 30)
    r_long = rate(df_all, df_all["lead_time"] > 180)
    r_req0 = rate(df_all, df_all["no_of_special_requests"] == 0)
    r_req1 = rate(df_all, df_all["no_of_special_requests"] >= 1)
    seg_rate = df_all.groupby("market_segment_type")["canceled"].mean().mul(100)
    r_rep = rate(df_all, df_all["repeated_guest"] == 1)
    r_new = rate(df_all, df_all["repeated_guest"] == 0)
    c = st.columns(4)
    c[0].markdown(insight("⏳", f"{r_long:.0f}%", "Pesan terlalu jauh hari",
                          f"Reservasi dengan lead time > 180 hari dibatalkan {r_long:.0f}%, vs {r_short:.0f}% bila ≤ 30 hari.", CORAL), unsafe_allow_html=True)
    c[1].markdown(insight("📝", f"{r_req0:.0f}% → {r_req1:.0f}%", "Permintaan khusus = komitmen",
                          "Tamu yang menyertakan minimal satu permintaan khusus jauh lebih jarang membatalkan.", TEAL), unsafe_allow_html=True)
    c[2].markdown(insight("🌐", f"{seg_rate.idxmax()}", "Segmen paling berisiko",
                          f"Cancellation rate {seg_rate.max():.0f}%; segmen paling aman: {seg_rate.idxmin()} ({seg_rate.min():.0f}%).", GOLD), unsafe_allow_html=True)
    c[3].markdown(insight("🔁", f"{r_rep:.1f}%", "Tamu setia hampir tak pernah batal",
                          f"Tamu berulang membatalkan {r_rep:.1f}%, sedangkan tamu baru {r_new:.0f}%.", "#8B5CF6"), unsafe_allow_html=True)

    st.markdown("&nbsp;")
    left, right = st.columns([1, 1.6])
    with left:
        counts = df_all["booking_status"].value_counts().reset_index()
        counts.columns = ["Status", "Jumlah"]
        fig = px.pie(counts, names="Status", values="Jumlah", hole=0.62, color="Status",
                     color_discrete_map=STATUS_COLORS, title="Komposisi status reservasi")
        fig.update_traces(textinfo="percent", textfont_size=15)
        fig.add_annotation(text=f"<b>{overall_rate:.0f}%</b><br>batal", showarrow=False, font=dict(size=22))
        st.plotly_chart(style_fig(fig, 380), width="stretch")
    with right:
        t = df_all.groupby(["arrival_year", "arrival_month"]).agg(res=("canceled", "size"), rate=("canceled", "mean")).reset_index()
        t["label"] = t["arrival_month"].apply(lambda m: MONTHS[m - 1]) + " " + t["arrival_year"].astype(str)
        fig = go.Figure()
        fig.add_bar(x=t["label"], y=t["res"], name="Jumlah reservasi", marker_color="rgba(19,64,116,.45)")
        fig.add_scatter(x=t["label"], y=t["rate"] * 100, name="Cancellation rate (%)", yaxis="y2",
                        mode="lines+markers", line=dict(color=CORAL, width=3))
        fig.update_layout(title="Denyut reservasi: volume vs tingkat pembatalan",
                          yaxis2=dict(overlaying="y", side="right", showgrid=False, ticksuffix="%"),
                          legend=dict(orientation="h", y=-0.25))
        st.plotly_chart(style_fig(fig, 380), width="stretch")

    st.markdown("### 🛤️ Perjalanan analisis")
    steps = [("Data", "Cleaning & target biner"), ("EDA", "Pola & korelasi"), ("3 Model", "LogReg · RF · XGBoost"),
             ("Evaluasi", "Holdout & 10-Fold CV"), ("Dashboard", "Simulator prediksi")]
    for col, (i, (t, d)) in zip(st.columns(5), enumerate(steps, 1)):
        col.markdown(f'<div class="step"><div class="n">{i}</div><div class="t">{t}</div><div class="d">{d}</div></div>', unsafe_allow_html=True)
    st.info("👈 Gunakan menu di samping untuk menjelajah. Mau langsung coba? Buka **🔮 Simulator Prediksi**.")

# ═════════════════════════ 2. JELAJAH DATA ═════════════════════════
elif page == PAGES[1]:
    st.markdown("# 🔍 Jelajah Data")
    st.caption("Atur filter, lalu telusuri tab di bawah. Semua grafik interaktif — arahkan kursor atau klik legenda.")
    with st.expander("🎛️ Filter data", expanded=False):
        f1, f2, f3 = st.columns(3)
        years = f1.multiselect("Tahun kedatangan", sorted(df_all["arrival_year"].unique()), default=sorted(df_all["arrival_year"].unique()))
        segs = f2.multiselect("Segmen pasar", sorted(df_all["market_segment_type"].unique()), default=sorted(df_all["market_segment_type"].unique()))
        rooms = f3.multiselect("Tipe kamar", sorted(df_all["room_type_reserved"].unique()), default=sorted(df_all["room_type_reserved"].unique()))
    df = df_all[df_all["arrival_year"].isin(years) & df_all["market_segment_type"].isin(segs) & df_all["room_type_reserved"].isin(rooms)]
    if df.empty:
        st.warning("Tidak ada data yang cocok dengan filter. Longgarkan filter Anda.")
        st.stop()
    m = st.columns(3)
    m[0].metric("Reservasi terpilih", f"{len(df):,}")
    m[1].metric("Cancellation rate", f"{df['canceled'].mean() * 100:.1f}%", f"{df['canceled'].mean() * 100 - overall_rate:+.1f} pt vs keseluruhan", delta_color="inverse")
    m[2].metric("Harga rata-rata kamar", f"{df['avg_price_per_room'].mean():.1f}")

    t1, t2, t3, t4, t5, t6 = st.tabs(["⏳ Lead Time", "💰 Harga & Permintaan", "🗓️ Musim", "👥 Profil Tamu", "🔗 Korelasi", "🗃️ Data"])

    with t1:
        g = df.groupby("lead_bin", observed=True).agg(rate=("canceled", "mean"), n=("canceled", "size")).reset_index()
        g["rate"] *= 100
        fig = px.bar(g, x="lead_bin", y="rate", color="rate", text=g["rate"].round(1).astype(str) + "%",
                     color_continuous_scale=[TEAL, GOLD, CORAL], hover_data={"n": ":,"},
                     labels={"lead_bin": "Jarak pemesanan ke kedatangan", "rate": "Cancellation rate (%)"},
                     title="Semakin jauh dipesan, semakin besar peluang batal")
        fig.update_layout(coloraxis_showscale=False)
        st.plotly_chart(style_fig(fig), width="stretch")
        callout(f"Reservasi dengan lead time terjauh memiliki cancellation rate <b>{g['rate'].iloc[-1]:.0f}%</b>, "
                f"dibanding <b>{g['rate'].iloc[0]:.0f}%</b> pada pemesanan mendadak (≤ 7 hari).")
        fig = px.histogram(df, x="lead_time", color="booking_status", nbins=60, barmode="overlay", opacity=0.65,
                           color_discrete_map=STATUS_COLORS, title="Sebaran lead time per status")
        st.plotly_chart(style_fig(fig, 340), width="stretch")

    with t2:
        a, b = st.columns(2)
        g = df.groupby("no_of_special_requests").agg(rate=("canceled", "mean"), n=("canceled", "size")).reset_index()
        g["rate"] *= 100
        fig = px.bar(g, x="no_of_special_requests", y="rate", text=g["rate"].round(1).astype(str) + "%", hover_data={"n": ":,"},
                     color="rate", color_continuous_scale=[TEAL, GOLD, CORAL],
                     labels={"no_of_special_requests": "Jumlah permintaan khusus", "rate": "Cancellation rate (%)"},
                     title="Permintaan khusus vs pembatalan")
        fig.update_layout(coloraxis_showscale=False)
        a.plotly_chart(style_fig(fig), width="stretch")
        fig = px.box(df, x="booking_status", y="avg_price_per_room", color="booking_status", color_discrete_map=STATUS_COLORS,
                     title="Sebaran harga kamar per status", labels={"avg_price_per_room": "Harga rata-rata", "booking_status": ""})
        fig.update_layout(showlegend=False)
        b.plotly_chart(style_fig(fig), width="stretch")
        fig = px.density_heatmap(df, x="lead_time", y="avg_price_per_room", z="canceled", histfunc="avg", nbinsx=25, nbinsy=25,
                                 color_continuous_scale=[TEAL, GOLD, CORAL], range_color=[0, 1],
                                 labels={"lead_time": "Lead time (hari)", "avg_price_per_room": "Harga kamar", "canceled": "Rate batal"},
                                 title="Peta risiko: kombinasi lead time × harga (merah = rawan batal)")
        st.plotly_chart(style_fig(fig, 460), width="stretch")

    with t3:
        g = df.groupby("arrival_month").agg(rate=("canceled", "mean"), n=("canceled", "size")).reset_index()
        g["bulan"] = g["arrival_month"].apply(lambda x: MONTHS[x - 1])
        fig = go.Figure()
        fig.add_bar(x=g["bulan"], y=g["n"], name="Reservasi", marker_color="rgba(19,64,116,.4)")
        fig.add_scatter(x=g["bulan"], y=g["rate"] * 100, name="Cancellation rate (%)", yaxis="y2", mode="lines+markers",
                        line=dict(color=CORAL, width=3), marker=dict(size=9))
        fig.update_layout(title="Musim ramai tidak selalu musim aman", yaxis2=dict(overlaying="y", side="right", showgrid=False, ticksuffix="%"),
                          legend=dict(orientation="h", y=-0.2))
        st.plotly_chart(style_fig(fig), width="stretch")
        hm = df.pivot_table(index="market_segment_type", columns="arrival_month", values="canceled", aggfunc="mean").mul(100)
        hm.columns = [MONTHS[c - 1] for c in hm.columns]
        fig = px.imshow(hm, text_auto=".0f", aspect="auto", color_continuous_scale=[TEAL, GOLD, CORAL],
                        title="Cancellation rate (%) — segmen × bulan", labels=dict(color="%"))
        st.plotly_chart(style_fig(fig, 340), width="stretch")
        top = g.loc[g["rate"].idxmax()]
        callout(f"Bulan dengan cancellation rate tertinggi: <b>{top['bulan']}</b> ({top['rate'] * 100:.0f}%). Bulan teraman: "
                f"<b>{g.loc[g['rate'].idxmin(), 'bulan']}</b> ({g['rate'].min() * 100:.0f}%).")

    with t4:
        cat = st.radio("Bandingkan berdasarkan", ["market_segment_type", "room_type_reserved", "type_of_meal_plan"],
                       format_func=lambda x: {"market_segment_type": "Segmen pasar", "room_type_reserved": "Tipe kamar", "type_of_meal_plan": "Paket makan"}[x],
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
                          color_continuous_scale=[TEAL, GOLD, CORAL], title="Peta profil: ukuran = jumlah reservasi, warna = rate batal (%)")
        st.plotly_chart(style_fig(fig, 520), width="stretch")

    with t5:
        num = ["no_of_adults", "no_of_children", "no_of_weekend_nights", "no_of_week_nights", "required_car_parking_space", "lead_time",
               "arrival_year", "arrival_month", "repeated_guest", "no_of_previous_cancellations", "no_of_previous_bookings_not_canceled",
               "avg_price_per_room", "no_of_special_requests", "canceled"]
        corr = df[num].corr()["canceled"].drop("canceled").sort_values()
        cdf = pd.DataFrame({"fitur": [LABELS.get(i, i) for i in corr.index], "korelasi": corr.values})
        fig = px.bar(cdf, x="korelasi", y="fitur", orientation="h", color="korelasi", color_continuous_scale=[TEAL, "#E5E7EB", CORAL],
                     color_continuous_midpoint=0, title="Korelasi tiap fitur dengan pembatalan")
        fig.update_layout(coloraxis_showscale=False)
        st.plotly_chart(style_fig(fig, 480), width="stretch")
        fig = px.imshow(df[num].corr(), color_continuous_scale="RdBu_r", zmin=-1, zmax=1, aspect="auto", title="Matriks korelasi lengkap")
        st.plotly_chart(style_fig(fig, 600), width="stretch")
        st.caption("Korelasi menunjukkan keterkaitan, bukan sebab-akibat.")

    with t6:
        q = st.text_input("Cari Booking ID (mis. INN00010)")
        view = df[df["booking_id"].str.contains(q, case=False)] if q else df
        st.dataframe(view.drop(columns=["lead_bin", "price_bin", "period", "canceled"]).head(1000), width="stretch", height=380)
        st.download_button("⬇️ Unduh data terfilter (CSV)", view.to_csv(index=False).encode("utf-8"), "hotel_filtered.csv", "text/csv")

# ═════════════════════════ 3. ARENA MODEL ═════════════════════════
elif page == PAGES[2]:
    st.markdown("# 🏆 Arena Model")
    st.caption("Tiga algoritma, satu data, satu aturan main. Siapa yang paling jeli mendeteksi pembatalan?")
    if summary is None:
        st.warning("File model_comparison_summary.csv belum ada di folder aplikasi.")
        st.stop()
    method = st.radio("Metode evaluasi", ["Stratified 10-Fold CV", "Repeated Holdout"], horizontal=True)
    s = summary[summary["evaluation"] == method].set_index("model")
    winner = s["roc_auc_mean"].idxmax()
    cols = st.columns(len(s))
    for col, (name, r) in zip(cols, s.iterrows()):
        clr = MODEL_COLORS.get(name, NAVY)
        crown = "👑" if name == winner else ""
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
        fig.update_layout(title="Profil kekuatan model", polar=dict(radialaxis=dict(range=[0.5, 1])))
        st.plotly_chart(style_fig(fig, 430), width="stretch")
    with b:
        long = []
        for name, r in s.iterrows():
            for k, lab in METRICS.items():
                long.append({"Model": name, "Metrik": lab, "Skor": r[f"{k}_mean"], "Std": r[f"{k}_std"]})
        fig = px.bar(pd.DataFrame(long), x="Metrik", y="Skor", color="Model", barmode="group", error_y="Std",
                     color_discrete_map=MODEL_COLORS, title="Skor rata-rata ± standar deviasi")
        fig.update_yaxes(range=[0.5, 1])
        st.plotly_chart(style_fig(fig, 430), width="stretch")
    w = s.loc[winner]
    callout(f"<b>{winner}</b> unggul dengan ROC AUC {w['roc_auc_mean']:.3f} dan sensitivity {w['sensitivity_mean']:.0%}: "
            f"dari 100 reservasi yang benar-benar batal, sekitar {w['sensitivity_mean'] * 100:.0f} berhasil terdeteksi.")

    st.markdown("### 🎻 Seberapa stabil tiap model?")
    det = load_csv("10_fold_cv_detail.csv") if method == "Stratified 10-Fold CV" else load_csv("repeated_holdout_detail.csv")
    if det is not None:
        mk = st.selectbox("Metrik", list(METRICS), format_func=METRICS.get)
        fig = px.violin(det, x="model", y=mk, color="model", box=True, points="all", color_discrete_map=MODEL_COLORS)
        fig.update_layout(showlegend=False, xaxis_title="")
        st.plotly_chart(style_fig(fig, 400), width="stretch")

    st.markdown("### 🧬 Fitur apa yang paling menentukan?")
    fi = load_csv("feature_importance.csv")
    if fi is not None:
        topn = st.slider("Tampilkan N fitur teratas", 5, 20, 10)
        fi = fi.head(topn).copy()
        fi["fitur"] = fi["feature"].apply(pretty_feature)
        fig = px.bar(fi.iloc[::-1], x="importance", y="fitur", orientation="h", color="importance",
                     color_continuous_scale=[GOLD, CORAL], title=f"Feature importance — {best_name}")
        fig.update_layout(coloraxis_showscale=False)
        st.plotly_chart(style_fig(fig, 120 + 34 * topn), width="stretch")
        callout(f"Fitur terkuat adalah <b>{fi['fitur'].iloc[0]}</b> ({fi['importance'].iloc[0]:.0%} kontribusi). "
                "Importance menunjukkan kontribusi prediktif model, bukan sebab-akibat.")

    imgs = [("07_roc_curve_oof.png", "ROC Curve (out-of-fold)"), ("08_confusion_matrix_random_forest.png", "Confusion Matrix — Random Forest")]
    avail = [(APP_DIR / f, c) for f, c in imgs if (APP_DIR / f).exists()]
    if avail:
        with st.expander("🖼️ Galeri dari notebook"):
            for col, (p, c) in zip(st.columns(len(avail)), avail):
                col.image(str(p), caption=c)
    with st.expander("📚 Cara membaca metrik (bahasa sederhana)"):
        st.markdown("""
- **Sensitivity** — dari semua reservasi yang *benar-benar batal*, berapa persen yang berhasil ditandai model.
- **Specificity** — dari semua reservasi yang *tidak batal*, berapa persen yang dikenali dengan benar.
- **Accuracy** — persentase seluruh tebakan yang benar.
- **ROC AUC** — kemampuan membedakan dua kelas; 0,5 = tebakan acak, 1,0 = sempurna.
- **Threshold** 0,50 digunakan untuk semua model agar adil.""")

# ═════════════════════════ 4. SIMULATOR ═════════════════════════
elif page == PAGES[3]:
    st.markdown("# 🔮 Simulator Prediksi")
    st.caption("Susun skenario reservasi, dan lihat estimasi risiko pembatalannya secara langsung.")

    PRESETS = {
        "Pilih skenario cepat…": {},
        "🧳 Backpacker dadakan (online)": dict(lead=5, seg="Online", adults=1, kids=0, wend=1, wk=1, price=70.0, req=0, rep=False, parking=False, meal="Not Selected", room="Room_Type 1"),
        "💼 Perjalanan dinas (corporate)": dict(lead=14, seg="Corporate", adults=1, kids=0, wend=0, wk=2, price=85.0, req=1, rep=True, parking=True, meal="Meal Plan 1", room="Room_Type 1"),
        "👨‍👩‍👧 Liburan keluarga jauh hari": dict(lead=220, seg="Online", adults=2, kids=2, wend=2, wk=4, price=130.0, req=0, rep=False, parking=False, meal="Meal Plan 2", room="Room_Type 4"),
        "💍 Staycation romantis": dict(lead=45, seg="Offline", adults=2, kids=0, wend=2, wk=0, price=110.0, req=3, rep=False, parking=True, meal="Meal Plan 1", room="Room_Type 1"),
    }
    DEFAULTS = dict(lead=57, seg="Online", adults=2, kids=0, wend=1, wk=2, price=100.0, req=0, rep=False, parking=False,
                    meal="Meal Plan 1", room="Room_Type 1", prevc=0, prevok=0, year=2018, month=8, day=16)
    for k, v in DEFAULTS.items():
        st.session_state.setdefault(f"sim_{k}", v)

    def apply_preset():
        for k, v in PRESETS[st.session_state["sim_preset"]].items():
            st.session_state[f"sim_{k}"] = v

    st.selectbox("⚡ Mulai cepat", list(PRESETS), key="sim_preset", on_change=apply_preset)
    left, right = st.columns([1.15, 1])
    cat = meta["category_options"]
    with left:
        t1, t2, t3, t4 = st.tabs(["🛏️ Reservasi", "📅 Kedatangan", "👥 Tamu", "📜 Riwayat"])
        with t1:
            c1, c2 = st.columns(2)
            c1.selectbox("Segmen pasar", cat["market_segment_type"], key="sim_seg")
            c2.selectbox("Tipe kamar", cat["room_type_reserved"], key="sim_room")
            c1.selectbox("Paket makan", cat["type_of_meal_plan"], key="sim_meal")
            c2.number_input("Harga rata-rata kamar", 0.0, 600.0, step=5.0, key="sim_price")
            st.slider("Lead time (hari antara pemesanan & kedatangan)", 0, 450, key="sim_lead")
            c1.slider("Permintaan khusus", 0, 5, key="sim_req")
            c2.checkbox("Butuh tempat parkir", key="sim_parking")
        with t2:
            c1, c2, c3 = st.columns(3)
            c1.selectbox("Tahun", [2017, 2018], key="sim_year")
            c2.selectbox("Bulan", range(1, 13), format_func=lambda x: MONTHS[x - 1], key="sim_month")
            c3.number_input("Tanggal", 1, 31, key="sim_day")
            c1.slider("Malam akhir pekan", 0, 7, key="sim_wend")
            c2.slider("Malam hari kerja", 0, 17, key="sim_wk")
        with t3:
            c1, c2 = st.columns(2)
            c1.slider("Dewasa", 0, 4, key="sim_adults")
            c2.slider("Anak-anak", 0, 10, key="sim_kids")
        with t4:
            st.checkbox("Tamu berulang (pernah menginap)", key="sim_rep")
            c1, c2 = st.columns(2)
            c1.number_input("Pembatalan sebelumnya", 0, 13, key="sim_prevc")
            c2.number_input("Booking sukses sebelumnya", 0, 58, key="sim_prevok")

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
        scen["Tambah 1 permintaan khusus"] = {**base, "no_of_special_requests": base["no_of_special_requests"] + 1}
    if base["lead_time"] > 30:
        scen["Persingkat lead time ke 30 hari"] = {**base, "lead_time": 30}
    if base["lead_time"] < 400:
        scen["Pesan lebih awal (+90 hari)"] = {**base, "lead_time": base["lead_time"] + 90}
    if base["market_segment_type"] != "Corporate":
        scen["Segmen Corporate"] = {**base, "market_segment_type": "Corporate"}
    if base["market_segment_type"] != "Online":
        scen["Segmen Online"] = {**base, "market_segment_type": "Online"}
    if base["repeated_guest"] == 0:
        scen["Tamu berulang"] = {**base, "repeated_guest": 1}
    scen["Harga kamar +20%"] = {**base, "avg_price_per_room": base["avg_price_per_room"] * 1.2}
    scen["Harga kamar −20%"] = {**base, "avg_price_per_room": base["avg_price_per_room"] * 0.8}
    probs = predict([base] + list(scen.values()))
    p, deltas = float(probs[0]), (probs[1:] - probs[0]) * 100

    with right:
        if p >= 0.5:
            clr, head, sub = CORAL, "Risiko TINGGI — diprediksi BATAL", "Perlu tindakan: konfirmasi ulang / kebijakan deposit"
        elif p >= 0.3:
            clr, head, sub = GOLD, "Risiko SEDANG", "Di bawah threshold 0,50, tetapi layak dipantau"
        else:
            clr, head, sub = TEAL, "Risiko RENDAH — diprediksi TIDAK BATAL", "Reservasi tampak aman"
        fig = go.Figure(go.Indicator(mode="gauge+number", value=p * 100, number=dict(suffix="%", font=dict(size=46)),
                                     title=dict(text="Probabilitas pembatalan"),
                                     gauge=dict(axis=dict(range=[0, 100]), bar=dict(color=clr, thickness=0.3),
                                                steps=[dict(range=[0, 30], color="rgba(20,184,166,.25)"), dict(range=[30, 50], color="rgba(245,184,65,.28)"),
                                                       dict(range=[50, 100], color="rgba(244,63,94,.25)")],
                                                threshold=dict(line=dict(color="gray", width=4), value=50))))
        st.plotly_chart(style_fig(fig, 300), width="stretch")
        st.markdown(f'<div class="verdict" style="--c:{clr}">{head}<small>{sub}</small></div>', unsafe_allow_html=True)

    st.markdown("### 🧪 Bagaimana jika…? (analisis what-if)")
    wf = pd.DataFrame({"Skenario": list(scen), "Perubahan risiko (pt)": deltas}).sort_values("Perubahan risiko (pt)")
    wf["arah"] = np.where(wf["Perubahan risiko (pt)"] < 0, "Risiko turun", "Risiko naik")
    fig = px.bar(wf, x="Perubahan risiko (pt)", y="Skenario", orientation="h", color="arah",
                 color_discrete_map={"Risiko turun": TEAL, "Risiko naik": CORAL}, text=wf["Perubahan risiko (pt)"].map("{:+.1f}".format))
    fig.update_layout(yaxis_title="", xaxis_title="Perubahan probabilitas batal (poin persentase)")
    st.plotly_chart(style_fig(fig, 80 + 42 * len(wf)), width="stretch")
    best_s = wf.iloc[0]
    if best_s["Perubahan risiko (pt)"] < -0.5:
        callout(f"Perubahan paling efektif menurut model: <b>{best_s['Skenario']}</b> ({best_s['Perubahan risiko (pt)']:+.1f} pt).")
    st.caption("Ini simulasi berbasis pola data, bukan jaminan sebab-akibat. Threshold klasifikasi 0,50.")

    if ALL_MODELS_PATH.exists() and st.toggle("Bandingkan prediksi ketiga model"):
        allm = load_all_models()
        res = {n: float(predict([base], mm)[0]) * 100 for n, mm in allm.items()}
        fig = px.bar(x=list(res), y=list(res.values()), color=list(res), color_discrete_map=MODEL_COLORS,
                     text=[f"{v:.1f}%" for v in res.values()], labels={"x": "", "y": "Probabilitas batal (%)"})
        fig.update_layout(showlegend=False, yaxis_range=[0, 100])
        st.plotly_chart(style_fig(fig, 320), width="stretch")

# ═════════════════════════ 5. INSIGHT & AKSI ═════════════════════════
else:
    st.markdown("# 🧭 Insight & Aksi")
    st.caption("Dari angka ke keputusan: hipotesis tindakan yang dapat diuji manajemen hotel.")
    acts = [
        ("⏳", "Kelola reservasi jarak jauh", f"Lead time > 180 hari memiliki rate batal {rate(df_all, df_all['lead_time'] > 180):.0f}%. Pertimbangkan deposit, tarif non-refundable, atau konfirmasi ulang saat mendekati hari-H.", CORAL),
        ("📝", "Dorong personalisasi", f"Tamu dengan permintaan khusus batal {rate(df_all, df_all['no_of_special_requests'] >= 1):.0f}% vs {rate(df_all, df_all['no_of_special_requests'] == 0):.0f}% tanpa permintaan. Tawarkan form preferensi (lantai, bantal, late check-in) saat booking.", TEAL),
        ("🌐", "Cermati kanal online", f"Segmen Online batal {rate(df_all, df_all['market_segment_type'] == 'Online'):.0f}%, Corporate hanya {rate(df_all, df_all['market_segment_type'] == 'Corporate'):.0f}%. Uji kebijakan pembatalan berbeda per kanal.", GOLD),
        ("🔁", "Rawat tamu setia", f"Tamu berulang batal {rate(df_all, df_all['repeated_guest'] == 1):.1f}%. Program loyalitas dapat menjadi sumber okupansi paling stabil.", "#8B5CF6"),
        ("📈", "Overbooking terukur", "Gunakan probabilitas dari model untuk menentukan jumlah kamar cadangan per hari, bukan angka tetap.", NAVY),
        ("📞", "Prioritaskan follow-up", "Reservasi dengan probabilitas ≥ 50% bisa diberi pengingat atau tawaran penyesuaian jadwal lebih dulu.", "#0E7C86"),
    ]
    for i in range(0, len(acts), 3):
        for col, (e, t, d, c) in zip(st.columns(3), acts[i:i + 3]):
            col.markdown(insight(e, "", t, d, c), unsafe_allow_html=True)
        st.markdown("&nbsp;")
    st.markdown("### ⚠️ Catatan penting")
    st.markdown("""
- **Asosiasi ≠ sebab-akibat.** Temuan menunjukkan pola, bukan bukti bahwa mengubah satu faktor otomatis menurunkan pembatalan.
- **Cakupan data terbatas** pada periode 2017–2018 dan satu sumber dataset; performa belum tentu sama di hotel atau periode lain.
- **Model baseline.** Belum dilakukan hyperparameter tuning; threshold 0,50 dapat disesuaikan dengan biaya kamar kosong vs. biaya overbooking.
- **Sensitivity vs. specificity** perlu diseimbangkan sesuai tujuan operasional hotel.""")
    with st.expander("📖 Tentang data"):
        st.markdown("""Dataset **Hotel Reservations Classification** (Kaggle). Satu baris = satu reservasi. Target: `booking_status`
(`Canceled` = 1, `Not_Canceled` = 0). Model: Logistic Regression, Random Forest, XGBoost, dievaluasi dengan Repeated Stratified Holdout (80:20 × 10) dan Stratified 10-Fold CV.""")

st.markdown("---")
st.caption("🏨 Hotel Cancellation Insight · Final Project Analisis Data Statistik")
