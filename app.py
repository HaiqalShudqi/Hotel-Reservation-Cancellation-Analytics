import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

APP_DIR = Path(__file__).parent
MODEL_PATH = APP_DIR / "best_hotel_cancellation_model.joblib"
METADATA_PATH = APP_DIR / "model_metadata.json"
DATA_PATH = APP_DIR / "hotel_reservations_clean_dataset.csv"

st.set_page_config(page_title="Hotel Reservation Analytics", page_icon="🏨", layout="wide")

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

@st.cache_data
def load_metadata():
    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        return json.load(f)

@st.cache_data
def load_data():
    if DATA_PATH.exists():
        return pd.read_csv(DATA_PATH)
    return None

def create_model_features(dataframe):
    data = dataframe.copy()
    if {"no_of_weekend_nights", "no_of_week_nights"}.issubset(data.columns):
        data["total_nights"] = (pd.to_numeric(data["no_of_weekend_nights"], errors="coerce") + pd.to_numeric(data["no_of_week_nights"], errors="coerce"))
    if {"no_of_adults", "no_of_children"}.issubset(data.columns):
        data["total_guests"] = (pd.to_numeric(data["no_of_adults"], errors="coerce") + pd.to_numeric(data["no_of_children"], errors="coerce"))
    if "arrival_month" in data.columns:
        month = pd.to_numeric(data["arrival_month"], errors="coerce")
        data["arrival_month_sin"] = np.sin(2 * np.pi * (month - 1) / 12)
        data["arrival_month_cos"] = np.cos(2 * np.pi * (month - 1) / 12)
        data = data.drop(columns=["arrival_month"])
    return data

st.title("🏨 Hotel Reservation Analytics Dashboard")
st.caption("Analisis pembatalan reservasi dan prediksi booking status menggunakan machine learning.")

missing = [f for f in [MODEL_PATH, METADATA_PATH] if not f.exists()]
if missing:
    st.error("File model/metadata belum ditemukan. Jalankan notebook training di Kaggle dan salin seluruh artefak deployment ke folder aplikasi.")
    st.stop()

model = load_model()
metadata = load_metadata()
df = load_data()

if df is None:
    st.warning("Dataset CSV tidak ditemukan. Tab prediksi tetap dapat digunakan, tetapi dashboard EDA memerlukan hotel_reservations_clean_dataset.csv.")

page = st.sidebar.radio("Navigasi Dashboard", ["Overview", "Exploratory Data Analysis", "Model Performance", "Prediction"])
st.sidebar.markdown("---")
st.sidebar.caption(f"Model terpilih: {metadata['best_model_name']}")

if page == "Overview":
    st.subheader("Overview")
    if df is not None:
        total = len(df)
        canceled = int((df["booking_status"].astype(str).str.lower() == "canceled").sum())
        not_canceled = total - canceled
        rate = canceled / total if total else 0
        c1,c2,c3,c4 = st.columns(4)
        c1.metric("Total Reservations", f"{total:,}")
        c2.metric("Canceled", f"{canceled:,}")
        c3.metric("Not Canceled", f"{not_canceled:,}")
        c4.metric("Cancellation Rate", f"{rate:.1%}")
        left,right = st.columns(2)
        with left:
            counts = df["booking_status"].value_counts().rename_axis("Booking Status").reset_index(name="Count")
            st.plotly_chart(px.pie(counts, names="Booking Status", values="Count", hole=.45, title="Booking Status Composition"), use_container_width=True)
        with right:
            if "market_segment_type" in df.columns:
                seg = pd.crosstab(df["market_segment_type"], df["booking_status"]).reset_index().melt(id_vars="market_segment_type", var_name="Booking Status", value_name="Reservations")
                st.plotly_chart(px.bar(seg, x="market_segment_type", y="Reservations", color="Booking Status", barmode="group", title="Booking Status by Market Segment"), use_container_width=True)
        st.markdown("**Preview dataset**")
        st.dataframe(df.head(20), use_container_width=True)
    else:
        st.info("Tambahkan file clean dataset CSV untuk menampilkan ringkasan data.")

elif page == "Exploratory Data Analysis":
    st.subheader("Exploratory Data Analysis")
    if df is None:
        st.info("File hotel_reservations_clean_dataset.csv belum tersedia.")
    else:
        numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
        categorical_cols = [c for c in df.select_dtypes(exclude=np.number).columns if c not in ["booking_status"]]
        a,b = st.columns(2)
        with a:
            if numeric_cols:
                selected_num = st.selectbox("Pilih variabel numerik", numeric_cols, index=numeric_cols.index("lead_time") if "lead_time" in numeric_cols else 0)
                st.plotly_chart(px.histogram(df, x=selected_num, color="booking_status" if "booking_status" in df else None, marginal="box", title=f"Distribution of {selected_num}"), use_container_width=True)
        with b:
            if categorical_cols:
                selected_cat = st.selectbox("Pilih variabel kategorik", categorical_cols, index=categorical_cols.index("market_segment_type") if "market_segment_type" in categorical_cols else 0)
                cat_summary = pd.crosstab(df[selected_cat], df["booking_status"]).reset_index().melt(id_vars=selected_cat, var_name="Booking Status", value_name="Count")
                st.plotly_chart(px.bar(cat_summary, x=selected_cat, y="Count", color="Booking Status", barmode="group", title=f"{selected_cat} vs Booking Status"), use_container_width=True)
        if numeric_cols:
            st.markdown("**Correlation matrix (numeric variables)**")
            corr = df[numeric_cols].corr(numeric_only=True)
            st.plotly_chart(px.imshow(corr, text_auto=".2f", aspect="auto", title="Feature Correlation"), use_container_width=True)
        st.markdown("**Summary statistics**")
        st.dataframe(df.describe(include="all").T, use_container_width=True)

elif page == "Model Performance":
    st.subheader("Model Performance")
    st.write("Ringkasan performa model yang diperoleh saat eksperimen di notebook Kaggle.")
    summary_path = APP_DIR / "model_comparison_summary.csv"
    holdout_path = APP_DIR / "repeated_holdout_detail.csv"
    cv_path = APP_DIR / "10_fold_cv_detail.csv"
    if summary_path.exists():
        perf = pd.read_csv(summary_path)
        st.dataframe(perf, use_container_width=True)
    else:
        st.warning("File model_comparison_summary.csv belum disertakan. Tab ini akan tetap menampilkan keterangan model terpilih.")
    if holdout_path.exists():
        h = pd.read_csv(holdout_path)
        metric = st.selectbox("Metrik Repeated Holdout", ["accuracy", "sensitivity", "specificity", "roc_auc"])
        st.plotly_chart(px.box(h, x="model", y=metric, color="model", points="all", title=f"Repeated Holdout: {metric}"), use_container_width=True)
    if cv_path.exists():
        cv = pd.read_csv(cv_path)
        metric_cv = st.selectbox("Metrik 10-Fold CV", ["accuracy", "sensitivity", "specificity", "roc_auc"], key="cv_metric")
        st.plotly_chart(px.box(cv, x="model", y=metric_cv, color="model", points="all", title=f"10-Fold CV: {metric_cv}"), use_container_width=True)
    st.info(f"Model yang digunakan pada halaman prediksi: {metadata['best_model_name']}")

elif page == "Prediction":
    st.subheader("Predict Booking Status")
    st.write("Masukkan karakteristik reservasi untuk memperoleh estimasi probabilitas pembatalan.")
    input_values = {}
    numeric_cols = metadata["raw_numeric_features"]
    categorical_cols = metadata["raw_categorical_features"]
    with st.form("reservation_form"):
        left,right = st.columns(2)
        for i,feature in enumerate(numeric_cols):
            container = left if i % 2 == 0 else right
            default = metadata["numeric_defaults"].get(feature, 0.0)
            limits = metadata["numeric_minmax"].get(feature, {"min": 0.0, "max": 100.0})
            low,high = float(limits["min"]),float(limits["max"])
            if high <= low: high = low + 1
            with container:
                if feature in metadata["integer_features"]:
                    lo,hi = int(np.floor(low)),int(np.ceil(high))
                    val = min(max(int(round(default)),lo),hi)
                    input_values[feature] = st.number_input(feature.replace("_"," ").title(), min_value=lo, max_value=hi, value=val, step=1)
                else:
                    val = min(max(float(default),low),high)
                    input_values[feature] = st.number_input(feature.replace("_"," ").title(), min_value=low, max_value=high, value=val, step=0.5)
        for feature in categorical_cols:
            opts = metadata["category_options"].get(feature,["Unknown"])
            input_values[feature] = st.selectbox(feature.replace("_"," ").title(),opts)
        submitted = st.form_submit_button("Predict Booking Status", type="primary")
    if submitted:
        row = pd.DataFrame([input_values])
        model_input = create_model_features(row)
        prob = float(model.predict_proba(model_input)[0,1])
        pred = int(prob >= 0.50)
        l,r = st.columns(2)
        l.metric("Cancellation Probability",f"{prob:.1%}")
        r.metric("Model Prediction", "CANCELED" if pred else "NOT CANCELED")
        st.progress(prob)
        if pred:
            st.warning("Model memperkirakan reservasi berpotensi dibatalkan.")
        else:
            st.success("Model memperkirakan reservasi berpotensi tidak dibatalkan.")
        st.caption("Threshold 0,50. Prediksi adalah estimasi model, bukan kepastian atau hubungan sebab-akibat.")

st.markdown("---")
st.caption("Final Project Analisis Data Statistik | Hotel Reservation Cancellation Prediction")
