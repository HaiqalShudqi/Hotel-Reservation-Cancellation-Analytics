import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ============================================================
# HOTEL RESERVATION CANCELLATION ANALYTICS
# Files required in the same folder as app.py:
# - hotel_reservations_clean_dataset.csv
# - model_metadata.json
# - best_hotel_cancellation_model.joblib
# - model_comparison_summary.csv
# - repeated_holdout_detail.csv
# - 10_fold_cv_detail.csv
# ============================================================

APP_DIR = Path(__file__).parent
DATA_PATH = APP_DIR / "hotel_reservations_clean_dataset.csv"
MODEL_PATH = APP_DIR / "best_hotel_cancellation_model.joblib"
METADATA_PATH = APP_DIR / "model_metadata.json"
SUMMARY_PATH = APP_DIR / "model_comparison_summary.csv"
HOLDOUT_PATH = APP_DIR / "repeated_holdout_detail.csv"
CV_PATH = APP_DIR / "10_fold_cv_detail.csv"

st.set_page_config(
    page_title="StayWise | Hotel Analytics",
    page_icon="🏨",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -------------------- DESIGN SYSTEM --------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] {font-family:'DM Sans',sans-serif;}
.stApp {background:#F5F7FA;color:#172B4D;}
[data-testid="stHeader"] {background:rgba(245,247,250,0.92);}
.block-container {padding-top:1.6rem;padding-bottom:2.5rem;max-width:1500px;}
section[data-testid="stSidebar"] {background:#102A43;}
section[data-testid="stSidebar"] * {color:#F3F7FA !important;}
section[data-testid="stSidebar"] [data-testid="stRadio"] label {padding:7px 9px;border-radius:8px;}
h1,h2,h3 {font-family:'Manrope',sans-serif;color:#102A43;}
.hero {background:linear-gradient(115deg,#102A43 0%,#174A5B 65%,#167D79 100%);
       padding:27px 30px;border-radius:18px;color:white;margin-bottom:22px;}
.hero h1 {color:white;font-size:29px;margin:0 0 7px 0;font-weight:800;}
.hero p {color:#D9E7EF;margin:0;font-size:14px;}
.eyebrow {color:#91D5C8;font-size:11px;font-weight:700;letter-spacing:1.7px;text-transform:uppercase;margin-bottom:8px;}
.kpi {background:white;border:1px solid #E6ECF2;border-radius:15px;padding:17px 19px;min-height:112px;
      box-shadow:0 3px 14px rgba(16,42,67,.045);}
.kpi-label {font-size:12px;color:#627D98;font-weight:600;margin-bottom:9px;}
.kpi-value {font-family:'Manrope',sans-serif;font-size:25px;font-weight:800;color:#102A43;line-height:1.15;}
.kpi-note {font-size:11px;color:#829AB1;margin-top:7px;}
.section-head {font-family:'Manrope',sans-serif;font-weight:800;color:#102A43;font-size:19px;margin:22px 0 10px;}
.subtle {color:#627D98;font-size:13px;}
.insight {background:#EAF5F3;border-left:4px solid #16877D;padding:13px 16px;border-radius:9px;color:#244B50;font-size:13px;margin:8px 0 14px;}
.warning {background:#FFF6E5;border-left:4px solid #D99A2B;padding:12px 15px;border-radius:9px;color:#76521A;font-size:13px;}
div[data-testid="stMetric"] {background:white;border:1px solid #E6ECF2;padding:14px 16px;border-radius:13px;}
.stTabs [data-baseweb="tab-list"] {gap:8px;}
.stTabs [data-baseweb="tab"] {background:#EAF0F5;border-radius:8px;padding:8px 15px;}
.stTabs [aria-selected="true"] {background:#D9EFEB;}
div[data-testid="stForm"] {background:white;padding:18px;border:1px solid #E6ECF2;border-radius:14px;}
</style>
""", unsafe_allow_html=True)

# -------------------- DATA LOADING --------------------
@st.cache_data
def load_data():
    if DATA_PATH.exists():
        return pd.read_csv(DATA_PATH)
    return None

@st.cache_data
def load_metadata():
    if METADATA_PATH.exists():
        with open(METADATA_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}

@st.cache_data
def load_summary():
    return pd.read_csv(SUMMARY_PATH) if SUMMARY_PATH.exists() else None

@st.cache_data
def load_detail(path_string):
    path = Path(path_string)
    return pd.read_csv(path) if path.exists() else None

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

df = load_data()
metadata = load_metadata()
summary = load_summary()
holdout = load_detail(str(HOLDOUT_PATH))
cv_detail = load_detail(str(CV_PATH))

# -------------------- HELPERS --------------------
def pct(value):
    return f"{value:.1%}"

def make_model_features(frame):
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

def card(label, value, note=""):
    st.markdown(
        f'<div class="kpi"><div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div><div class="kpi-note">{note}</div></div>',
        unsafe_allow_html=True,
    )

def hero(title, subtitle, section="HOTEL RESERVATION INTELLIGENCE"):
    st.markdown(
        f'<div class="hero"><div class="eyebrow">{section}</div>'
        f'<h1>{title}</h1><p>{subtitle}</p></div>',
        unsafe_allow_html=True,
    )

def style_plot(fig, height=360):
    fig.update_layout(
        height=height, paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)", font=dict(family="DM Sans", color="#486581"),
        margin=dict(l=15, r=15, t=55, b=15),
        legend_title_text="", title_font=dict(size=16, color="#102A43"),
        xaxis=dict(showgrid=False, zeroline=False),
        yaxis=dict(gridcolor="#EAF0F5", zeroline=False),
    )
    return fig

def format_model_name(name):
    return str(name).replace("_", " ")

def extract_feature_importance(model):
    """Return transformed feature names and importance values when supported."""
    try:
        steps = getattr(model, "named_steps", {})
        classifier = steps.get("classifier")
        preprocessor = steps.get("preprocessor")
        if classifier is None:
            return None
        if hasattr(classifier, "feature_importances_"):
            values = classifier.feature_importances_
        elif hasattr(classifier, "coef_"):
            values = np.abs(np.asarray(classifier.coef_)).ravel()
        else:
            return None
        names = (preprocessor.get_feature_names_out()
                 if preprocessor is not None and hasattr(preprocessor, "get_feature_names_out")
                 else np.array([f"Feature {i+1}" for i in range(len(values))]))
        if len(names) != len(values):
            names = np.array([f"Feature {i+1}" for i in range(len(values))])
        result = pd.DataFrame({"Feature": names, "Importance": values})
        result["Feature"] = result["Feature"].astype(str).str.replace(r"^(num|cat)__", "", regex=True)
        return result.sort_values("Importance", ascending=False)
    except Exception:
        return None

# -------------------- SIDEBAR --------------------
with st.sidebar:
    st.markdown("## 🏨 StayWise")
    st.caption("HOTEL ANALYTICS PLATFORM")
    st.markdown("---")
    page = st.radio(
        "NAVIGATION",
        ["Executive Overview", "Exploratory Analysis", "Model Performance",
         "Cancellation Drivers", "Prediction Center", "Dataset Explorer", "Methodology"],
        label_visibility="visible",
    )
    st.markdown("---")
    st.markdown("**PROJECT STATUS**")
    st.caption("Classification: Booking Cancellation")
    st.caption("Models: Logistic Regression · Random Forest · XGBoost")
    if metadata:
        st.caption(f"Selected model: {metadata.get('best_model_name', 'Not available')}")
    st.markdown("---")
    st.caption("Final Project · Analisis Data Statistik")

if df is None:
    st.error("Dataset tidak ditemukan. Letakkan hotel_reservations_clean_dataset.csv di folder yang sama dengan app.py.")
    st.stop()

# Normalized target for dashboard analysis
target_col = "booking_status"
if target_col not in df.columns:
    st.error("Kolom booking_status tidak ditemukan pada dataset.")
    st.stop()

df = df.copy()
df[target_col] = df[target_col].astype(str).str.replace("_", " ", regex=False)
df["_status_norm"] = df[target_col].str.lower().str.strip()
df["_canceled"] = df["_status_norm"].eq("canceled").astype(int)

total_bookings = len(df)
canceled_count = int(df["_canceled"].sum())
not_canceled_count = total_bookings - canceled_count
cancel_rate = canceled_count / total_bookings if total_bookings else 0

# -------------------- PAGE 1: OVERVIEW --------------------
if page == "Executive Overview":
    hero("Understand bookings. Anticipate cancellations.",
         "A consolidated view of reservation patterns, cancellation exposure, and machine-learning performance.")
    c1, c2, c3, c4 = st.columns(4)
    with c1: card("TOTAL RESERVATIONS", f"{total_bookings:,}", "Records in the supplied dataset")
    with c2: card("CANCELED BOOKINGS", f"{canceled_count:,}", "Bookings labeled as canceled")
    with c3: card("ACTIVE BOOKINGS", f"{not_canceled_count:,}", "Bookings labeled as not canceled")
    with c4: card("CANCELLATION RATE", pct(cancel_rate), "Share of all recorded reservations")

    st.markdown('<div class="section-head">Booking portfolio at a glance</div>', unsafe_allow_html=True)
    left, right = st.columns([1, 1.35])
    with left:
        status = pd.DataFrame({"Booking Status": ["Canceled", "Not Canceled"],
                               "Reservations": [canceled_count, not_canceled_count]})
        fig = px.pie(status, names="Booking Status", values="Reservations", hole=.68,
                     color="Booking Status",
                     color_discrete_map={"Canceled":"#D97757","Not Canceled":"#16877D"})
        fig.update_traces(textposition="outside", textinfo="label+percent")
        fig.add_annotation(text=f"<b>{pct(cancel_rate)}</b><br><span style='font-size:11px'>canceled</span>",
                           showarrow=False, font=dict(size=20, color="#102A43"))
        st.plotly_chart(style_plot(fig, 340), use_container_width=True)
    with right:
        if "market_segment_type" in df.columns:
            seg = (df.groupby(["market_segment_type", "_canceled"])
                     .size().reset_index(name="Reservations"))
            seg["Booking Status"] = seg["_canceled"].map({1:"Canceled",0:"Not Canceled"})
            fig = px.bar(seg, x="market_segment_type", y="Reservations",
                         color="Booking Status", barmode="group",
                         color_discrete_map={"Canceled":"#D97757","Not Canceled":"#16877D"},
                         title="Reservations by market segment")
            st.plotly_chart(style_plot(fig, 340), use_container_width=True)

    st.markdown('<div class="section-head">Signals worth exploring</div>', unsafe_allow_html=True)
    insights = []
    if "lead_time" in df.columns:
        med_cancel = df.loc[df["_canceled"] == 1, "lead_time"].median()
        med_non = df.loc[df["_canceled"] == 0, "lead_time"].median()
        insights.append(f"Median lead time: <b>{med_cancel:.0f} days</b> for canceled bookings versus <b>{med_non:.0f} days</b> for not-canceled bookings.")
    if "no_of_special_requests" in df.columns:
        rate_by_req = df.groupby("no_of_special_requests")["_canceled"].mean()
        if len(rate_by_req) > 1:
            insights.append(f"Cancellation rates vary across the number of special requests; the observed range is <b>{pct(rate_by_req.min())}–{pct(rate_by_req.max())}</b>.")
    if "avg_price_per_room" in df.columns:
        p1 = df.loc[df["_canceled"] == 1, "avg_price_per_room"].median()
        p0 = df.loc[df["_canceled"] == 0, "avg_price_per_room"].median()
        insights.append(f"Median room price is <b>{p1:,.2f}</b> for canceled and <b>{p0:,.2f}</b> for not-canceled bookings.")
    for insight in insights:
        st.markdown(f'<div class="insight">• {insight}</div>', unsafe_allow_html=True)
    st.caption("These are descriptive patterns in the supplied dataset. They do not establish causality.")

# -------------------- PAGE 2: EDA --------------------
elif page == "Exploratory Analysis":
    hero("Explore the booking landscape",
         "Filter the reservation data and inspect how numerical and categorical attributes relate to booking status.",
         "DATA EXPLORATION")
    f1, f2, f3 = st.columns(3)
    with f1:
        segment_options = ["All"] + sorted(df["market_segment_type"].dropna().astype(str).unique().tolist()) if "market_segment_type" in df else ["All"]
        selected_segment = st.selectbox("Market segment", segment_options)
    with f2:
        status_options = ["All", "Canceled", "Not Canceled"]
        selected_status = st.selectbox("Booking status", status_options)
    with f3:
        if "arrival_year" in df:
            year_options = ["All"] + sorted(df["arrival_year"].dropna().unique().tolist())
            selected_year = st.selectbox("Arrival year", year_options)
        else:
            selected_year = "All"

    view = df.copy()
    if selected_segment != "All" and "market_segment_type" in view:
        view = view[view["market_segment_type"].astype(str) == selected_segment]
    if selected_status != "All":
        view = view[view[target_col] == selected_status]
    if selected_year != "All" and "arrival_year" in view:
        view = view[view["arrival_year"] == selected_year]

    a,b,c = st.columns(3)
    with a: st.metric("Filtered reservations", f"{len(view):,}")
    with b: st.metric("Cancellation rate", pct(view["_canceled"].mean()) if len(view) else "—")
    with c: st.metric("Segments in view", view["market_segment_type"].nunique() if "market_segment_type" in view else "—")

    st.markdown('<div class="section-head">Distribution analysis</div>', unsafe_allow_html=True)
    numeric_cols = [c for c in view.select_dtypes(include=np.number).columns
                    if c not in ["booking_status_binary", "_canceled"]]
    categorical_cols = [c for c in view.select_dtypes(exclude=np.number).columns
                        if c not in ["booking_id", "booking_status", "_status_norm"]]
    left, right = st.columns(2)
    with left:
        if numeric_cols:
            num_choice = st.selectbox("Numerical variable", numeric_cols,
                                      index=numeric_cols.index("lead_time") if "lead_time" in numeric_cols else 0)
            fig = px.histogram(view, x=num_choice, color=target_col, marginal="box",
                               barmode="overlay", opacity=.75,
                               color_discrete_map={"Canceled":"#D97757","Not Canceled":"#16877D"},
                               title=f"Distribution of {num_choice.replace('_',' ').title()}")
            st.plotly_chart(style_plot(fig, 390), use_container_width=True)
    with right:
        if categorical_cols:
            cat_choice = st.selectbox("Categorical variable", categorical_cols,
                                      index=categorical_cols.index("market_segment_type") if "market_segment_type" in categorical_cols else 0)
            tab = (view.groupby([cat_choice, target_col]).size().reset_index(name="Reservations"))
            fig = px.bar(tab, x=cat_choice, y="Reservations", color=target_col, barmode="group",
                         color_discrete_map={"Canceled":"#D97757","Not Canceled":"#16877D"},
                         title=f"{cat_choice.replace('_',' ').title()} by booking status")
            st.plotly_chart(style_plot(fig, 390), use_container_width=True)

    st.markdown('<div class="section-head">Correlation structure</div>', unsafe_allow_html=True)
    corr_cols = [c for c in numeric_cols if view[c].nunique(dropna=True) > 1]
    if len(corr_cols) >= 2:
        corr = view[corr_cols].corr(numeric_only=True)
        fig = px.imshow(corr, text_auto=".2f", aspect="auto", color_continuous_scale="Teal",
                        zmin=-1, zmax=1, title="Pearson correlation matrix")
        st.plotly_chart(style_plot(fig, 520), use_container_width=True)
    st.caption("Correlation indicates linear association, not causation.")

# -------------------- PAGE 3: MODEL PERFORMANCE --------------------
elif page == "Model Performance":
    hero("Benchmark the classification models",
         "Compare Logistic Regression, Random Forest, and XGBoost using repeated holdout and stratified 10-fold cross-validation.",
         "MODEL EVALUATION")
    if summary is None:
        st.warning("model_comparison_summary.csv tidak ditemukan. Tambahkan file hasil evaluasi dari Kaggle.")
    else:
        eval_options = summary["evaluation"].dropna().unique().tolist()
        chosen_eval = st.radio("Evaluation protocol", eval_options, horizontal=True)
        perf = summary[summary["evaluation"] == chosen_eval].copy()
        metric_labels = {
            "accuracy_mean":"Accuracy", "sensitivity_mean":"Sensitivity (Recall)",
            "specificity_mean":"Specificity", "roc_auc_mean":"ROC-AUC"
        }
        metric = st.selectbox("Metric to compare", list(metric_labels.keys()),
                              format_func=lambda x: metric_labels[x],
                              index=3)
        std_col = metric.replace("_mean", "_std")
        perf = perf.sort_values(metric, ascending=False)
        fig = px.bar(perf, x="model", y=metric, error_y=std_col, text=perf[metric].map(lambda x:f"{x:.3f}"),
                     color="model", title=f"{metric_labels[metric]} by model",
                     color_discrete_map={"Logistic Regression":"#829AB1","Random Forest":"#16877D","XGBoost":"#D99A2B"})
        fig.update_traces(textposition="outside")
        fig.update_yaxes(range=[max(0, perf[metric].min() - .08), min(1.08, perf[metric].max() + .08)])
        st.plotly_chart(style_plot(fig, 390), use_container_width=True)

        display = perf[["model","accuracy_mean","sensitivity_mean","specificity_mean","roc_auc_mean"]].copy()
        display.columns = ["Model","Accuracy","Sensitivity","Specificity","ROC-AUC"]
        for col in display.columns[1:]:
            display[col] = display[col].map(lambda x:f"{x:.4f}")
        st.markdown('<div class="section-head">Performance scorecard</div>', unsafe_allow_html=True)
        st.dataframe(display, use_container_width=True, hide_index=True)

        rf = perf[perf["model"] == "Random Forest"]
        if len(rf):
            row = rf.iloc[0]
            st.markdown(
                f'<div class="insight"><b>Observed result:</b> Random Forest has the highest '
                f'{metric_labels[metric]} in this evaluation ({row[metric]:.4f}). '
                f'This describes the supplied evaluation results; it is not a guarantee of future performance.</div>',
                unsafe_allow_html=True)

    tab1, tab2 = st.tabs(["Repeated Holdout detail", "10-Fold CV detail"])
    for tab, detail, group_name in [(tab1, holdout, "repeat"), (tab2, cv_detail, "fold")]:
        with tab:
            if detail is not None:
                chosen = st.selectbox(f"Metric ({group_name})",
                                      ["accuracy","sensitivity","specificity","roc_auc"],
                                      index=3, key=f"metric_{group_name}")
                fig = px.box(detail, x="model", y=chosen, color="model", points="all",
                             title=f"{chosen.replace('_',' ').title()} distribution across {group_name}s",
                             color_discrete_map={"Logistic Regression":"#829AB1","Random Forest":"#16877D","XGBoost":"#D99A2B"})
                st.plotly_chart(style_plot(fig, 380), use_container_width=True)
            else:
                st.info(f"File detail {group_name} belum tersedia.")

    st.markdown('<div class="warning">Interpretation note: sensitivity measures the ability to identify canceled bookings, while specificity measures the ability to identify bookings that are not canceled. Consider both metrics alongside ROC-AUC rather than relying on accuracy alone.</div>', unsafe_allow_html=True)

# -------------------- PAGE 4: CANCELLATION DRIVERS --------------------
elif page == "Cancellation Drivers":
    hero("What patterns are associated with cancellations?",
         "Inspect descriptive cancellation rates across reservation attributes. These patterns are exploratory, not causal.",
         "DRIVER EXPLORATION")
    candidate_features = [c for c in [
        "lead_time","avg_price_per_room","no_of_special_requests",
        "market_segment_type","type_of_meal_plan","room_type_reserved",
        "no_of_previous_cancellations","no_of_previous_bookings_not_canceled",
        "repeated_guest","no_of_weekend_nights","no_of_week_nights"
    ] if c in df.columns]
    selected = st.selectbox("Choose a reservation attribute", candidate_features,
                            index=candidate_features.index("lead_time") if "lead_time" in candidate_features else 0)
    work = df[[selected, "_canceled"]].dropna().copy()
    if pd.api.types.is_numeric_dtype(work[selected]) and work[selected].nunique() > 12:
        bins = st.slider("Number of groups", 4, 15, 8)
        work["Attribute group"] = pd.qcut(work[selected], q=bins, duplicates="drop").astype(str)
        group_col = "Attribute group"
    else:
        work["Attribute group"] = work[selected].astype(str)
        group_col = "Attribute group"
    rates = work.groupby(group_col, observed=False).agg(
        Reservations=("_canceled","size"), Cancellation_Rate=("_canceled","mean")
    ).reset_index()
    rates["Cancellation Rate"] = rates["Cancellation_Rate"] * 100
    fig = px.bar(rates, x=group_col, y="Cancellation Rate", text=rates["Cancellation Rate"].map(lambda x:f"{x:.1f}%"),
                 title=f"Cancellation rate by {selected.replace('_',' ').title()}",
                 color="Cancellation Rate", color_continuous_scale="Teal")
    fig.update_traces(textposition="outside")
    st.plotly_chart(style_plot(fig, 420), use_container_width=True)
    st.dataframe(rates.rename(columns={group_col:"Attribute group",
                                       "Cancellation_Rate":"Cancellation rate (proportion)"}),
                 use_container_width=True, hide_index=True)
    st.caption("Cancellation rate is calculated as canceled reservations divided by all reservations in each group. Association does not imply causation.")

    st.markdown('<div class="section-head">Best model feature importance</div>', unsafe_allow_html=True)
    st.caption("Importance scores describe how the selected model uses transformed input features. They are not causal effects.")
    if MODEL_PATH.exists():
        try:
            fitted_model = load_model()
            importance = extract_feature_importance(fitted_model)
            if importance is not None and not importance.empty:
                top_n = st.slider("Number of features to display", 5, min(25, len(importance)), min(12, len(importance)))
                top = importance.head(top_n).sort_values("Importance", ascending=True)
                fig = px.bar(top, x="Importance", y="Feature", orientation="h",
                             title=f"Top {top_n} model features",
                             color="Importance", color_continuous_scale="Teal")
                st.plotly_chart(style_plot(fig, max(350, top_n * 28)), use_container_width=True)
            else:
                st.info("Feature importance tidak tersedia untuk model tersimpan ini.")
        except Exception:
            st.info("Feature importance belum dapat dimuat. Pastikan versi scikit-learn sesuai dengan versi saat model dilatih.")

# -------------------- PAGE 5: PREDICTION --------------------
elif page == "Prediction Center":
    hero("Assess an individual reservation",
         "Enter booking details to estimate the probability of cancellation using the selected trained model.",
         "PREDICTIVE ANALYTICS")
    if not MODEL_PATH.exists() or not metadata:
        st.error("Model atau metadata tidak ditemukan. Pastikan best_hotel_cancellation_model.joblib dan model_metadata.json tersedia.")
        st.stop()
    st.markdown(f'<div class="insight">Deployment model: <b>{metadata.get("best_model_name","Not available")}</b>. '
                f'The output is a model estimate, not a certainty.</div>', unsafe_allow_html=True)
    numeric_features = metadata.get("raw_numeric_features", [])
    categorical_features = metadata.get("raw_categorical_features", [])
    defaults = metadata.get("numeric_defaults", {})
    ranges = metadata.get("numeric_minmax", {})
    integer_features = metadata.get("integer_features", [])
    categories = metadata.get("category_options", {})
    values = {}

    with st.form("prediction_form"):
        st.markdown("#### Guest and stay details")
        cols = st.columns(2)
        for i, feature in enumerate(numeric_features):
            limits = ranges.get(feature, {"min":0, "max":100})
            low, high = float(limits.get("min",0)), float(limits.get("max",100))
            default = defaults.get(feature, low)
            if high <= low:
                high = low + 1
            with cols[i % 2]:
                label = feature.replace("_"," ").title()
                if feature in integer_features:
                    lo, hi = int(np.floor(low)), int(np.ceil(high))
                    val = int(np.clip(round(default), lo, hi))
                    values[feature] = st.number_input(label, min_value=lo, max_value=hi, value=val, step=1)
                else:
                    val = float(np.clip(default, low, high))
                    values[feature] = st.number_input(label, min_value=low, max_value=high,
                                                      value=val, step=0.5, format="%.2f")
        st.markdown("#### Booking preferences")
        cat_cols = st.columns(3)
        for i, feature in enumerate(categorical_features):
            opts = categories.get(feature, ["Unknown"])
            with cat_cols[i % 3]:
                values[feature] = st.selectbox(feature.replace("_"," ").title(), opts)
        submitted = st.form_submit_button("Generate cancellation prediction", type="primary", use_container_width=True)

    if submitted:
        try:
            model = load_model()
            input_frame = pd.DataFrame([values])
            model_input = make_model_features(input_frame)
            probability = float(model.predict_proba(model_input)[0, 1])
            prediction = int(probability >= 0.50)
            left, right = st.columns([1,1])
            with left:
                st.metric("Estimated cancellation probability", pct(probability))
                st.progress(min(max(probability,0),1))
            with right:
                st.metric("Predicted booking status", "CANCELED" if prediction else "NOT CANCELED")
                st.caption("Classification threshold: 0.50")
            if prediction:
                st.warning("The model classifies this reservation as likely to be canceled.")
            else:
                st.success("The model classifies this reservation as likely not to be canceled.")
            st.caption("This prediction is an estimate from the trained model and should not be interpreted as a guarantee.")
        except Exception as exc:
            st.error("Model gagal dimuat atau memproses input. Periksa versi library pada requirements.txt dan kesesuaian model dengan preprocessing.")
            st.exception(exc)

# -------------------- PAGE 6: DATASET EXPLORER --------------------
elif page == "Dataset Explorer":
    hero("Inspect the underlying reservation data",
         "Review records, variable types, missing values, and summary statistics.",
         "DATA QUALITY & TRANSPARENCY")
    a,b,c = st.columns(3)
    with a: st.metric("Rows", f"{len(df):,}")
    with b: st.metric("Columns", f"{df.shape[1]:,}")
    with c: st.metric("Missing cells", f"{int(df.isna().sum().sum()):,}")
    search = st.text_input("Search within booking ID (optional)", "")
    table = df.drop(columns=["_status_norm","_canceled"], errors="ignore")
    if search and "booking_id" in table:
        table = table[table["booking_id"].astype(str).str.contains(search, case=False, na=False)]
    st.dataframe(table.head(1000), use_container_width=True, hide_index=True)
    st.caption("Table preview is limited to the first 1,000 matching records for browser performance.")
    st.markdown('<div class="section-head">Data dictionary overview</div>', unsafe_allow_html=True)
    dictionary = pd.DataFrame({
        "Variable": df.columns,
        "Data type": [str(df[c].dtype) for c in df.columns],
        "Missing": [int(df[c].isna().sum()) for c in df.columns],
        "Unique values": [int(df[c].nunique(dropna=True)) for c in df.columns],
    })
    st.dataframe(dictionary, use_container_width=True, hide_index=True)
    with st.expander("Descriptive statistics"):
        st.dataframe(df.describe(include="all").T, use_container_width=True)

# -------------------- PAGE 7: METHODOLOGY --------------------
elif page == "Methodology":
    hero("How to read the analysis",
         "A concise guide to the dataset, model comparison, evaluation metrics, and limitations.",
         "PROJECT NOTES")
    st.markdown("### Dataset")
    st.write(f"The dashboard is based on **{len(df):,} reservation records** and **{df.shape[1]} columns** from the supplied cleaned dataset. The outcome variable is `booking_status`, with the classes Canceled and Not Canceled.")
    st.markdown("### Models")
    st.write("- **Logistic Regression:** linear classification baseline.")
    st.write("- **Random Forest:** ensemble of decision trees.")
    st.write("- **XGBoost:** gradient-boosted decision trees.")
    st.markdown("### Evaluation protocols")
    st.write("- **Repeated Holdout:** model performance is summarized across repeated train-test evaluations.")
    st.write("- **Stratified 10-Fold Cross-Validation:** the data are evaluated across ten folds while maintaining class proportions.")
    st.markdown("### Metrics")
    st.write("- **Accuracy:** proportion of all predictions that are correct.")
    st.write("- **Sensitivity (Recall):** proportion of canceled bookings correctly identified.")
    st.write("- **Specificity:** proportion of not-canceled bookings correctly identified.")
    st.write("- **ROC-AUC:** ability to rank canceled bookings above not-canceled bookings across thresholds.")
    st.markdown("### Important limitations")
    st.markdown('<div class="warning">The dashboard presents statistical associations and model estimates. Feature patterns do not prove causal effects. Predictive performance on future bookings may differ from the reported evaluation results.</div>', unsafe_allow_html=True)

st.markdown("---")
st.caption("StayWise · Hotel Reservation Cancellation Analytics | Final Project — Analisis Data Statistik")
