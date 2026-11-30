import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================
BASE = Path(__file__).parent
MODEL_PATH = BASE / "best_hotel_cancellation_model.joblib"
METADATA_PATH = BASE / "model_metadata.json"
DATA_PATH = BASE / "hotel_reservations_clean_dataset.csv"
SUMMARY_PATH = BASE / "model_comparison_summary.csv"
HOLDOUT_PATH = BASE / "repeated_holdout_detail.csv"
CV_PATH = BASE / "10_fold_cv_detail.csv"
IMPORTANCE_PATH = BASE / "feature_importance.csv"

st.set_page_config(
    page_title="Hotel Reservation Analytics",
    page_icon="🏨",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# 2. CUSTOM THEME
# ============================================================
NAVY = "#10243A"
TEAL = "#19A7A0"
BLUE = "#4C8DDA"
MUTED = "#68798B"
BORDER = "#E4EAF0"

st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');
    html, body, [class*="css"] {{font-family:'DM Sans',sans-serif;}}
    .stApp {{background:#F4F7FB;color:#1B2D3D;}}
    [data-testid="stSidebar"] {{background:linear-gradient(180deg,{NAVY},#0B1A29);}}
    [data-testid="stSidebar"] * {{color:#F4F8FC !important;}}
    [data-testid="stSidebar"] hr {{border-color:rgba(255,255,255,.18);}}
    [data-testid="stSidebar"] [data-testid="stRadio"] label {{
        padding:8px 10px;margin-bottom:5px;border-radius:9px;
        background:rgba(255,255,255,.045);
    }}
    .block-container {{max-width:1450px;padding-top:1.5rem;padding-bottom:3rem;}}
    h1,h2,h3 {{color:{NAVY};letter-spacing:-.02em;}}
    div[data-testid="stMetric"] {{
        background:white;border:1px solid {BORDER};border-radius:14px;
        padding:15px 18px;box-shadow:0 5px 18px rgba(16,36,58,.04);
    }}
    div[data-testid="stMetricLabel"] {{color:{MUTED};font-weight:600;}}
    div[data-testid="stMetricValue"] {{color:{NAVY};font-weight:800;}}
    div[data-testid="stPlotlyChart"] {{
        background:white;border:1px solid {BORDER};border-radius:14px;
        padding:7px;box-shadow:0 5px 18px rgba(16,36,58,.03);
    }}
    .hero {{
        background:linear-gradient(115deg,{NAVY} 0%,#173653 62%,#176B70 100%);
        border-radius:18px;padding:26px 29px;color:white;margin-bottom:23px;
        box-shadow:0 12px 28px rgba(16,36,58,.12);
    }}
    .hero h1 {{color:white !important;font-size:2rem;margin:0 0 8px 0;}}
    .hero p {{color:#D9E7F1;margin:0;}}
    .eyebrow {{color:#83E1D8;font-size:.75rem;font-weight:800;letter-spacing:.13em;}}
    .kicker {{color:{TEAL};font-size:.74rem;font-weight:800;letter-spacing:.12em;}}
    .section-title {{color:{NAVY};font-size:1.42rem;font-weight:800;margin:3px 0 4px;}}
    .section-subtitle {{color:{MUTED};font-size:.9rem;margin-bottom:15px;}}
    .explain {{
        background:white;border:1px solid {BORDER};border-left:4px solid {TEAL};
        border-radius:12px;padding:14px 17px;margin:9px 0 17px;
        color:#31465A;line-height:1.6;
    }}
    .explain strong {{color:{NAVY};}}
    .footer {{color:{MUTED};font-size:.77rem;border-top:1px solid {BORDER};
        padding-top:15px;margin-top:28px;}}
    </style>
    """,
    unsafe_allow_html=True,
)

# ============================================================
# 3. LOADERS AND HELPER FUNCTIONS
# ============================================================
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metadata():
    with open(METADATA_PATH, encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH) if DATA_PATH.exists() else None


@st.cache_data
def load_optional_csv(path_text):
    path = Path(path_text)
    return pd.read_csv(path) if path.exists() else None


def make_features(frame):
    """Feature engineering harus sama dengan notebook training."""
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


def find_col(frame, candidates):
    if frame is None:
        return None
    cols = {str(c).lower(): c for c in frame.columns}
    return next((cols[x.lower()] for x in candidates if x.lower() in cols), None)


def heading(kicker, title, subtitle):
    st.markdown(
        f'<div class="kicker">{kicker}</div><div class="section-title">{title}</div>'
        f'<div class="section-subtitle">{subtitle}</div>',
        unsafe_allow_html=True,
    )


def interpretation(message):
    st.markdown(f'<div class="explain">{message}</div>', unsafe_allow_html=True)


def chart_style(fig, height=380):
    fig.update_layout(
        template="plotly_white", height=height,
        margin=dict(l=20, r=20, t=55, b=25),
        font=dict(family="DM Sans", color="#24384A", size=12),
        title=dict(font=dict(size=15, color=NAVY), x=.02),
        legend=dict(orientation="h", yanchor="bottom", y=1.02,
                    xanchor="right", x=1, title_text=""),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="white",
    )
    fig.update_xaxes(showgrid=False, linecolor=BORDER, tickfont=dict(color=MUTED))
    fig.update_yaxes(gridcolor="#EDF1F5", zeroline=False, tickfont=dict(color=MUTED))
    return fig


def get_status_masks(frame):
    col = find_col(frame, ["booking_status"])
    if col is None:
        return None, None, None
    value = frame[col].astype(str).str.strip().str.lower()
    canceled = value.isin(["canceled", "cancelled", "1", "yes"])
    not_canceled = value.isin(["not_canceled", "not canceled", "not cancelled", "0", "no"])
    return col, canceled, not_canceled


# ============================================================
# 4. CHECK AND LOAD REQUIRED FILES
# ============================================================
missing = [p.name for p in [MODEL_PATH, METADATA_PATH] if not p.exists()]
if missing:
    st.error("File penting belum ditemukan: " + ", ".join(missing))
    st.info("Simpan file model dan metadata dari output Kaggle di folder yang sama dengan app.py.")
    st.stop()

try:
    model = load_model()
    metadata = load_metadata()
    df = load_data()
except Exception as exc:
    st.error(f"Gagal memuat model, metadata, atau dataset: {exc}")
    st.stop()

summary_df = load_optional_csv(str(SUMMARY_PATH))
holdout_df = load_optional_csv(str(HOLDOUT_PATH))
cv_df = load_optional_csv(str(CV_PATH))
importance_df = load_optional_csv(str(IMPORTANCE_PATH))

# ============================================================
# 5. SIDEBAR NAVIGATION AND FILTERS
# ============================================================
with st.sidebar:
    st.markdown(
        """
        <div style="padding:8px 2px 17px">
          <div style="font-size:2rem">🏨</div>
          <div style="font-size:1.15rem;font-weight:800">STAY<span style="color:#83E1D8">INSIGHT</span></div>
          <div style="font-size:.7rem;color:#B8C8D8;letter-spacing:.13em">HOTEL ANALYTICS</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("---")
    page = st.radio(
        "NAVIGASI DASHBOARD",
        ["Executive Overview", "Exploratory Analysis", "Model Performance", "Prediction Center"],
    )
    st.markdown("---")
    filtered = df.copy() if df is not None else None

    if df is not None:
        st.markdown("**FILTER DATA**")
        for col_name, label in [
            ("market_segment_type", "Market segment"),
            ("room_type_reserved", "Room type"),
            ("booking_status", "Booking status"),
        ]:
            col = find_col(df, [col_name])
            if col:
                options = sorted(df[col].dropna().astype(str).unique().tolist())
                chosen = st.multiselect(label, options, default=options)
                filtered = filtered[filtered[col].astype(str).isin(chosen)]

    st.markdown("---")
    st.caption("MODEL YANG DIGUNAKAN")
    st.markdown(f"**{metadata.get('best_model_name', 'Model terpilih')}**")
    st.markdown(
        '<div style="font-size:.68rem;color:#B8C8D8;margin-top:22px">'
        'FINAL PROJECT · ANALISIS DATA STATISTIK</div>',
        unsafe_allow_html=True,
    )

# ============================================================
# 6. DASHBOARD HEADER
# ============================================================
st.markdown(
    """
    <div class="hero">
      <div class="eyebrow">HOTEL BUSINESS INTELLIGENCE</div>
      <h1>Hotel Reservation Analytics</h1>
      <p>Analisis pembatalan reservasi, evaluasi model klasifikasi, dan estimasi status booking.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ============================================================
# 7. EXECUTIVE OVERVIEW
# ============================================================
if page == "Executive Overview":
    heading("01 / BUSINESS SUMMARY", "Executive Overview",
            "Ringkasan kondisi reservasi berdasarkan filter yang dipilih.")
    if filtered is None or filtered.empty:
        st.warning("Tidak ada data yang sesuai dengan filter.")
    else:
        status_col, canceled_mask, not_canceled_mask = get_status_masks(filtered)
        if status_col is None:
            st.error("Kolom booking_status tidak ditemukan.")
        else:
            total = len(filtered)
            canceled = int(canceled_mask.sum())
            not_canceled = int(not_canceled_mask.sum())
            rate = canceled / total if total else 0
            a, b, c, d = st.columns(4)
            a.metric("Total Reservations", f"{total:,}")
            b.metric("Canceled", f"{canceled:,}")
            c.metric("Not Canceled", f"{not_canceled:,}")
            d.metric("Cancellation Rate", f"{rate:.1%}")

            interpretation(
                f"<strong>Interpretasi utama:</strong> Dari <strong>{total:,}</strong> reservasi "
                f"pada data terfilter, <strong>{canceled:,}</strong> berstatus canceled "
                f"({rate:.1%}), sedangkan <strong>{not_canceled:,}</strong> berstatus not canceled "
                f"({(not_canceled / total if total else 0):.1%}). Ini menggambarkan proporsi pada "
                "dataset yang ditampilkan, bukan bukti bahwa faktor tertentu menyebabkan pembatalan."
            )

            left, right = st.columns(2)
            with left:
                counts = pd.DataFrame({
                    "Booking Status": ["Canceled", "Not Canceled"],
                    "Reservations": [canceled, not_canceled],
                })
                fig = px.pie(
                    counts, names="Booking Status", values="Reservations", hole=.58,
                    color="Booking Status",
                    color_discrete_map={"Canceled": BLUE, "Not Canceled": TEAL},
                    title="Booking Status Composition",
                )
                fig.update_traces(textposition="inside", textinfo="percent+label")
                st.plotly_chart(chart_style(fig), use_container_width=True)

            with right:
                segment = find_col(filtered, ["market_segment_type"])
                if segment:
                    tab = pd.crosstab(filtered[segment], filtered[status_col])
                    long = tab.reset_index().melt(
                        id_vars=segment, var_name="Booking Status", value_name="Reservations"
                    )
                    fig = px.bar(
                        long, x=segment, y="Reservations", color="Booking Status",
                        barmode="group", title="Booking Status by Market Segment",
                        color_discrete_sequence=[BLUE, TEAL],
                    )
                    st.plotly_chart(chart_style(fig), use_container_width=True)

                    rates = filtered.assign(_canceled=canceled_mask).groupby(segment)["_canceled"].mean()
                    if not rates.empty:
                        top = rates.idxmax()
                        interpretation(
                            f"<strong>Interpretasi segmen:</strong> Segmen dengan cancellation rate "
                            f"tertinggi pada data terfilter adalah <strong>{top}</strong> "
                            f"({rates.max():.1%}). Periksa jumlah reservasi tiap segmen sebelum "
                            "menarik kesimpulan; perbedaan persentase tidak membuktikan sebab-akibat."
                        )
                else:
                    st.info("Kolom market_segment_type tidak tersedia.")

            with st.expander("Lihat cuplikan data"):
                st.dataframe(filtered.head(15), use_container_width=True, hide_index=True)

# ============================================================
# 8. EXPLORATORY DATA ANALYSIS
# ============================================================
elif page == "Exploratory Analysis":
    heading("02 / DATA EXPLORATION", "Exploratory Data Analysis",
            "Pilih variabel untuk membaca distribusi, ringkasan statistik, dan asosiasi antarvariabel.")
    if filtered is None or filtered.empty:
        st.warning("Dataset tidak tersedia atau filter menghasilkan data kosong.")
    else:
        numeric = filtered.select_dtypes(include=np.number).columns.tolist()
        categorical = filtered.select_dtypes(exclude=np.number).columns.tolist()
        status_col, canceled_mask, _ = get_status_masks(filtered)
        categorical = [x for x in categorical if x != status_col]

        if numeric:
            selected = st.selectbox(
                "Pilih variabel numerik", numeric,
                index=numeric.index("lead_time") if "lead_time" in numeric else 0,
            )
            values = pd.to_numeric(filtered[selected], errors="coerce").dropna()
            m1, m2, m3 = st.columns(3)
            m1.metric("Mean", f"{values.mean():,.2f}" if len(values) else "N/A")
            m2.metric("Median", f"{values.median():,.2f}" if len(values) else "N/A")
            m3.metric("Standard Deviation", f"{values.std():,.2f}" if len(values) else "N/A")

            left, right = st.columns(2)
            with left:
                fig = px.histogram(
                    filtered, x=selected, color=status_col if status_col else None,
                    marginal="box", barmode="overlay", opacity=.78,
                    title=f"Distribution of {selected}",
                    color_discrete_sequence=[BLUE, TEAL],
                )
                st.plotly_chart(chart_style(fig), use_container_width=True)
            with right:
                if status_col:
                    fig = px.box(
                        filtered, x=status_col, y=selected, color=status_col,
                        title=f"{selected} by Booking Status",
                        color_discrete_sequence=[BLUE, TEAL],
                    )
                    st.plotly_chart(chart_style(fig), use_container_width=True)

            if len(values):
                skew = values.skew()
                shape = (
                    "cenderung menceng ke kanan" if skew > .5 else
                    "cenderung menceng ke kiri" if skew < -.5 else
                    "relatif tidak terlalu menceng"
                )
                interpretation(
                    f"<strong>Interpretasi {selected}:</strong> Rata-rata sebesar "
                    f"<strong>{values.mean():,.2f}</strong>, median <strong>{values.median():,.2f}</strong>, "
                    f"dan standar deviasi <strong>{values.std():,.2f}</strong>. Berdasarkan skewness, "
                    f"distribusinya {shape}. Bandingkan histogram dan boxplot untuk memahami sebaran "
                    "serta kemungkinan nilai ekstrem."
                )

        if categorical and status_col:
            st.markdown("---")
            selected_cat = st.selectbox(
                "Pilih variabel kategorik untuk analisis cancellation rate",
                categorical,
                index=categorical.index("market_segment_type")
                if "market_segment_type" in categorical else 0,
            )
            rate_table = (
                filtered.assign(_canceled=canceled_mask)
                .groupby(selected_cat, dropna=False)
                .agg(reservations=("_canceled", "size"), cancellation_rate=("_canceled", "mean"))
                .reset_index()
                .sort_values("cancellation_rate", ascending=False)
            )
            fig = px.bar(
                rate_table, x=selected_cat, y="cancellation_rate",
                text=rate_table["cancellation_rate"].map(lambda x: f"{x:.1%}"),
                title=f"Cancellation Rate by {selected_cat}",
                color="cancellation_rate", color_continuous_scale=["#BFEAE5", TEAL, NAVY],
            )
            fig.update_yaxes(tickformat=".0%")
            st.plotly_chart(chart_style(fig), use_container_width=True)
            if not rate_table.empty:
                top = rate_table.iloc[0]
                interpretation(
                    f"<strong>Interpretasi kategori:</strong> Kategori <strong>{top[selected_cat]}</strong> "
                    f"memiliki cancellation rate tertinggi, yaitu <strong>{top['cancellation_rate']:.1%}</strong>, "
                    f"dari {int(top['reservations']):,} reservasi. Persentase perlu dibaca bersama jumlah "
                    "observasi karena kelompok kecil dapat menghasilkan estimasi yang kurang stabil."
                )

        if len(numeric) >= 2:
            st.markdown("---")
            corr = filtered[numeric].corr(numeric_only=True)
            fig = px.imshow(
                corr, text_auto=".2f", aspect="auto", zmin=-1, zmax=1,
                color_continuous_scale="RdBu_r", title="Correlation Matrix",
            )
            st.plotly_chart(chart_style(fig, 510), use_container_width=True)
            pairs = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool)).stack()
            if not pairs.empty:
                pair = pairs.abs().idxmax()
                r = float(pairs.loc[pair])
                interpretation(
                    f"<strong>Interpretasi korelasi:</strong> Pasangan dengan korelasi absolut terbesar "
                    f"adalah <strong>{pair[0]}</strong> dan <strong>{pair[1]}</strong> "
                    f"(r = {r:.2f}). Korelasi positif menunjukkan kedua variabel cenderung bergerak "
                    "searah, sedangkan korelasi negatif menunjukkan arah berlawanan. Korelasi bukan kausalitas."
                )

        with st.expander("Tabel statistik deskriptif"):
            st.dataframe(filtered.describe(include="all").T, use_container_width=True)

# ============================================================
# 9. MODEL PERFORMANCE
# ============================================================
elif page == "Model Performance":
    heading("03 / MODEL EVALUATION", "Model Performance",
            "Membaca kinerja dan kestabilan model dari hasil eksperimen di notebook Kaggle.")
    st.markdown(f"**Model untuk prediksi:** `{metadata.get('best_model_name', 'Tidak tercantum')}`")
    interpretation(
        "<strong>Panduan interpretasi metrik:</strong> Accuracy adalah proporsi seluruh prediksi yang "
        "benar. Sensitivity mengukur kemampuan mendeteksi kelas canceled. Specificity mengukur kemampuan "
        "mengenali kelas not canceled. ROC-AUC mengukur kemampuan membedakan kedua kelas pada berbagai "
        "threshold. Untuk kasus pembatalan, sensitivity dan specificity perlu dipertimbangkan bersama."
    )

    if summary_df is not None:
        st.markdown("**Ringkasan perbandingan model**")
        st.dataframe(summary_df, use_container_width=True, hide_index=True)
        model_col = find_col(summary_df, ["model", "model_name", "classifier"])
        metrics = [c for c in summary_df.columns if c.lower() in
                   ["accuracy", "sensitivity", "specificity", "roc_auc", "auc"]]
        if model_col and metrics:
            metric = st.selectbox("Pilih metrik perbandingan", metrics)
            fig = px.bar(
                summary_df, x=model_col, y=metric, color=model_col, text_auto=".3f",
                title=f"Perbandingan Model — {metric.replace('_', ' ').title()}",
                color_discrete_sequence=[BLUE, TEAL, "#8A78C7"],
            )
            st.plotly_chart(chart_style(fig), use_container_width=True)
            numeric_metric = pd.to_numeric(summary_df[metric], errors="coerce")
            if numeric_metric.notna().any():
                idx = numeric_metric.idxmax()
                interpretation(
                    f"<strong>Interpretasi {metric}:</strong> Nilai tertinggi pada metrik yang dipilih "
                    f"dimiliki oleh <strong>{summary_df.loc[idx, model_col]}</strong> "
                    f"({numeric_metric.loc[idx]:.3f}). Pemilihan model akhir tetap perlu melihat metrik "
                    "lain dan hasil validasi, bukan hanya satu angka."
                )
    else:
        st.warning("File model_comparison_summary.csv tidak ditemukan.")

    for label, table in [
        ("Repeated Holdout", holdout_df),
        ("Stratified 10-Fold CV", cv_df),
    ]:
        if table is not None:
            with st.expander(f"Detail hasil {label}"):
                st.dataframe(table, use_container_width=True, hide_index=True)
                model_col = find_col(table, ["model", "model_name", "classifier"])
                metrics = [c for c in table.columns if c.lower() in
                           ["accuracy", "sensitivity", "specificity", "roc_auc", "auc"]]
                if model_col and metrics:
                    metric = st.selectbox(f"Metrik {label}", metrics, key=f"metric_{label}")
                    fig = px.box(
                        table, x=model_col, y=metric, color=model_col, points="all",
                        title=f"{label}: Sebaran {metric}",
                        color_discrete_sequence=[BLUE, TEAL, "#8A78C7"],
                    )
                    st.plotly_chart(chart_style(fig), use_container_width=True)
                    interpretation(
                        f"<strong>Interpretasi {label}:</strong> Boxplot menunjukkan sebaran nilai "
                        f"{metric} pada pengulangan/fold. Sebaran lebih sempit mengindikasikan hasil "
                        "yang lebih konsisten pada eksperimen ini. Median dan nilai ekstrem juga perlu diperiksa."
                    )

    if importance_df is not None:
        st.markdown("---")
        st.markdown("**Feature importance**")
        st.dataframe(importance_df, use_container_width=True, hide_index=True)
        feature_col = find_col(importance_df, ["feature", "feature_name", "variable"])
        value_col = find_col(importance_df, ["importance", "feature_importance", "importance_mean"])
        if feature_col and value_col:
            imp = importance_df.copy()
            imp[value_col] = pd.to_numeric(imp[value_col], errors="coerce")
            imp = imp.dropna(subset=[value_col]).sort_values(value_col).tail(15)
            fig = px.bar(
                imp, x=value_col, y=feature_col, orientation="h",
                title="Top 15 Feature Importance", color=value_col,
                color_continuous_scale=["#BFEAE5", TEAL, NAVY],
            )
            st.plotly_chart(chart_style(fig, 500), use_container_width=True)
            interpretation(
                "<strong>Interpretasi feature importance:</strong> Nilai yang lebih besar menunjukkan "
                "fitur lebih banyak berkontribusi terhadap keputusan model menurut metode importance "
                "yang digunakan. Nilai ini tidak menunjukkan arah pengaruh dan tidak membuktikan sebab-akibat."
            )

# ============================================================
# 10. PREDICTION CENTER
# ============================================================
elif page == "Prediction Center":
    heading("04 / INTERACTIVE PREDICTION", "Reservation Prediction Center",
            "Masukkan karakteristik reservasi untuk memperoleh estimasi probabilitas pembatalan.")
    interpretation(
        "<strong>Cara membaca hasil:</strong> Model menghasilkan probabilitas untuk kelas canceled. "
        "Aplikasi menggunakan threshold 0,50: probabilitas minimal 50% diklasifikasikan canceled, "
        "sedangkan nilai di bawahnya diklasifikasikan not canceled. Ini adalah estimasi model, bukan kepastian."
    )

    values = {}
    numeric_features = metadata.get("raw_numeric_features", [])
    categorical_features = metadata.get("raw_categorical_features", [])

    with st.form("reservation_prediction_form"):
        st.markdown("**Reservation details**")
        left, right = st.columns(2)
        for i, feature in enumerate(numeric_features):
            container = left if i % 2 == 0 else right
            default = metadata.get("numeric_defaults", {}).get(feature, 0.0)
            limits = metadata.get("numeric_minmax", {}).get(feature, {"min": 0, "max": 100})
            low, high = float(limits["min"]), float(limits["max"])
            if high <= low:
                high = low + 1
            with container:
                label = feature.replace("_", " ").title()
                if feature in metadata.get("integer_features", []):
                    lo, hi = int(np.floor(low)), int(np.ceil(high))
                    val = min(max(int(round(default)), lo), hi)
                    values[feature] = st.number_input(
                        label, min_value=lo, max_value=hi, value=val, step=1
                    )
                else:
                    val = min(max(float(default), low), high)
                    values[feature] = st.number_input(
                        label, min_value=low, max_value=high, value=val, step=0.5
                    )

        if categorical_features:
            st.markdown("**Reservation categories**")
            cols = st.columns(2)
            for i, feature in enumerate(categorical_features):
                options = metadata.get("category_options", {}).get(feature, ["Unknown"])
                with cols[i % 2]:
                    values[feature] = st.selectbox(feature.replace("_", " ").title(), options)

        submitted = st.form_submit_button(
            "Run Cancellation Prediction", type="primary", use_container_width=True
        )

    if submitted:
        try:
            row = pd.DataFrame([values])
            model_input = make_features(row)
            probability = float(model.predict_proba(model_input)[0, 1])
            prediction = int(probability >= 0.50)

            st.markdown("---")
            st.markdown("**Prediction result**")
            c1, c2 = st.columns(2)
            c1.metric("Cancellation Probability", f"{probability:.1%}")
            c2.metric("Predicted Booking Status",
                      "CANCELED" if prediction else "NOT CANCELED")
            st.progress(probability)

            if prediction:
                st.warning("Model mengklasifikasikan reservasi ini sebagai CANCELED pada threshold 0,50.")
            else:
                st.success("Model mengklasifikasikan reservasi ini sebagai NOT CANCELED pada threshold 0,50.")

            interpretation(
                f"<strong>Interpretasi prediksi:</strong> Probabilitas kelas canceled adalah "
                f"<strong>{probability:.1%}</strong>. Dengan threshold 0,50, model menghasilkan "
                f"kelas <strong>{'canceled' if prediction else 'not canceled'}</strong>. "
                "Probabilitas merupakan skor model berdasarkan pola pada data pelatihan, bukan jaminan "
                "bahwa pelanggan benar-benar akan membatalkan reservasi."
            )
        except Exception as exc:
            st.error(f"Prediksi gagal dijalankan: {exc}")

# ============================================================
# 11. FOOTER
# ============================================================
st.markdown(
    """
    <div class="footer">
      <strong>Hotel Reservation Analytics</strong> · Final Project Analisis Data Statistik<br>
      Interpretasi pada dashboard bersifat deskriptif dan prediktif. Hasil analisis tidak otomatis
      membuktikan hubungan sebab-akibat.
    </div>
    """,
    unsafe_allow_html=True,
)
