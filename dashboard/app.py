import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import joblib
from pathlib import Path

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="EARTHQUAKE PREDICTION SYSTEM",
    page_icon="🌍",
    layout="wide"
)

# --------------------------------------------------
# FILE PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

EARTHQUAKE_FILE = BASE_DIR / "dataset" / "processed" / "earthquake_cleaned.csv"
MONTHLY_FILE = BASE_DIR / "dataset" / "processed" / "monthly_earthquake_ml_corrected.csv"
MODEL_FILE = BASE_DIR / "models" / "final_xgboost_model.pkl"

# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>
.stApp {
    background-color: #0b1120;
    color: #ffffff;
}
[data-testid="stSidebar"] {
    background-color: #111827;
}
h1, h2, h3 {
    color: #f8fafc;
}
div[data-testid="stMetric"] {
    background-color: #172033;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #263449;
}
div[data-testid="stMetricValue"] {
    color: #38bdf8;
}
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# LOAD DATA AND MODEL
# --------------------------------------------------

@st.cache_data
def load_earthquake_data():
    data = pd.read_csv(EARTHQUAKE_FILE)
    data["Date"] = pd.to_datetime(data["Date"], errors="coerce")
    return data


@st.cache_data
def load_monthly_data():
    data = pd.read_csv(MONTHLY_FILE)
    data["Month"] = pd.to_datetime(data["Month"], errors="coerce")
    return data


@st.cache_resource
def load_model():
    return joblib.load(MODEL_FILE)


try:
    earthquake_data = load_earthquake_data()
    monthly_data = load_monthly_data()
except Exception as error:
    st.error(f"Unable to load dataset: {error}")
    st.stop()

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.title("🌍 EARTHQUAKE SYSTEM")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Overview",
        "Global Earthquake Map",
        "Earthquake Analytics",
        "Regional Analysis",
        "Model Performance",
        "Prediction Centre",
        "About Project"
    ]
)

st.sidebar.markdown("---")
st.sidebar.info(
    "Machine Learning Based Regional Earthquake Activity Forecasting"
)
st.sidebar.caption("MCA Data Science Project")
st.sidebar.markdown("---")
st.sidebar.caption("EARTHQUAKE PREDICTION SYSTEM © 2026")

# --------------------------------------------------
# OVERVIEW
# --------------------------------------------------

if page == "Overview":

    st.title("🌍 EARTHQUAKE PREDICTION SYSTEM")
    st.markdown("### Global Earthquake Monitoring and Regional Activity Forecasting")
    st.markdown("---")

    total = len(earthquake_data)
    avg_magnitude = earthquake_data["Magnitude"].mean()
    max_magnitude = earthquake_data["Magnitude"].max()
    avg_depth = earthquake_data["Depth"].mean()

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Earthquakes", f"{total:,}")
    col2.metric("Average Magnitude", f"{avg_magnitude:.2f}")
    col3.metric("Maximum Magnitude", f"{max_magnitude:.2f}")
    col4.metric("Average Depth", f"{avg_depth:.2f} km")

    st.markdown("---")
    left, right = st.columns(2)

    with left:
        st.subheader("Magnitude Distribution")
        fig = px.histogram(
            earthquake_data,
            x="Magnitude",
            nbins=40,
            title="Earthquake Magnitude Distribution"
        )
        fig.update_layout(template="plotly_dark", height=420)
        st.plotly_chart(fig, use_container_width=True)

    with right:
        st.subheader("Earthquakes by Year")
        yearly = (
            earthquake_data.dropna(subset=["Date"])
            .assign(Year=lambda x: x["Date"].dt.year)
            .groupby("Year")
            .size()
            .reset_index(name="Earthquake Count")
        )
        fig = px.line(
            yearly,
            x="Year",
            y="Earthquake Count",
            markers=True,
            title="Yearly Earthquake Frequency"
        )
        fig.update_layout(template="plotly_dark", height=420)
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    st.subheader("Dataset Preview")
    st.dataframe(earthquake_data.head(10), use_container_width=True)

# --------------------------------------------------
# GLOBAL EARTHQUAKE MAP
# --------------------------------------------------

elif page == "Global Earthquake Map":

    st.title("🌎 Global Earthquake Map")
    st.write("Geographical distribution of recorded earthquakes.")

    map_data = earthquake_data.dropna(
        subset=["Latitude", "Longitude", "Magnitude"]
    )

    fig = px.scatter_geo(
        map_data,
        lat="Latitude",
        lon="Longitude",
        color="Magnitude",
        size="Magnitude",
        hover_name="Type" if "Type" in map_data.columns else None,
        color_continuous_scale="Turbo",
        projection="natural earth",
        title="Global Earthquake Distribution"
    )

    fig.update_layout(
        template="plotly_dark",
        height=700,
        geo=dict(
            showland=True,
            landcolor="#1e293b",
            showocean=True,
            oceancolor="#0b1120"
        )
    )
    st.plotly_chart(fig, use_container_width=True)

# --------------------------------------------------
# EARTHQUAKE ANALYTICS
# --------------------------------------------------

elif page == "Earthquake Analytics":

    st.title("📊 Earthquake Analytics")
    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Magnitude Categories")
        bins = [-np.inf, 5, 6, 7, 8, np.inf]
        labels = ["Below 5", "5.0 - 5.9", "6.0 - 6.9", "7.0 - 7.9", "8.0+"]

        magnitude_groups = pd.cut(
            earthquake_data["Magnitude"],
            bins=bins,
            labels=labels,
            right=False
        )
        counts = magnitude_groups.value_counts().reindex(labels, fill_value=0)

        fig = px.bar(
            x=counts.index.astype(str),
            y=counts.values,
            labels={"x": "Magnitude Category", "y": "Number of Earthquakes"},
            title="Earthquakes by Magnitude Category"
        )
        fig.update_layout(template="plotly_dark", height=430)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Monthly Earthquake Frequency")
        month_names = [
            "Jan", "Feb", "Mar", "Apr", "May", "Jun",
            "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"
        ]
        monthly_frequency = (
            earthquake_data.dropna(subset=["Date"])
            .assign(MonthNumber=lambda x: x["Date"].dt.month)
            .groupby("MonthNumber")
            .size()
            .reindex(range(1, 13), fill_value=0)
        )

        fig = px.bar(
            x=month_names,
            y=monthly_frequency.values,
            labels={"x": "Month", "y": "Earthquake Count"},
            title="Monthly Earthquake Frequency"
        )
        fig.update_layout(template="plotly_dark", height=430)
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    st.subheader("Earthquake Records")
    st.dataframe(earthquake_data.head(100), use_container_width=True)

# --------------------------------------------------
# REGIONAL ANALYSIS
# --------------------------------------------------

elif page == "Regional Analysis":

    st.title("📍 Regional Earthquake Analysis")
    st.write("Analysis of earthquake activity across the model's geographical grid regions.")

    required = ["Lat_Grid", "Lon_Grid", "Earthquake_Count"]
    missing = [column for column in required if column not in monthly_data.columns]

    if missing:
        st.error(f"Missing regional dataset columns: {missing}")
    else:
        regional = (
            monthly_data.groupby(["Lat_Grid", "Lon_Grid"])["Earthquake_Count"]
            .sum()
            .reset_index()
            .rename(columns={"Earthquake_Count": "Total Earthquake Count"})
            .sort_values("Total Earthquake Count", ascending=False)
            .head(15)
        )

        regional["Region"] = (
            "Lat " + regional["Lat_Grid"].astype(str)
            + " | Lon " + regional["Lon_Grid"].astype(str)
        )

        fig = px.bar(
            regional.sort_values("Total Earthquake Count"),
            x="Total Earthquake Count",
            y="Region",
            orientation="h",
            title="Top 15 Earthquake-Active Grid Regions",
            color="Total Earthquake Count",
            color_continuous_scale="Blues"
        )
        fig.update_layout(template="plotly_dark", height=600)
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Top Earthquake-Active Regions")
        st.dataframe(
            regional[["Lat_Grid", "Lon_Grid", "Total Earthquake Count"]],
            use_container_width=True
        )

# --------------------------------------------------
# MODEL PERFORMANCE
# --------------------------------------------------

elif page == "Model Performance":

    st.title("🤖 Machine Learning Model Performance")
    st.write("Performance of the selected XGBoost classification model.")
    st.markdown("---")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Accuracy", "92.44%")
    col2.metric("Precision", "18.53%")
    col3.metric("Recall", "36.96%")
    col4.metric("F1 Score", "24.68%")

    col1, col2 = st.columns(2)
    col1.metric("ROC-AUC", "83.96%")
    col2.metric("Average Precision", "17.94%")

    st.markdown("---")
    st.subheader("Confusion Matrix")

    confusion = np.array([[5007, 299], [116, 68]])

    fig = px.imshow(
        confusion,
        text_auto=True,
        x=["Predicted No Activity", "Predicted Activity"],
        y=["Actual No Activity", "Actual Activity"],
        color_continuous_scale="Blues",
        title="XGBoost Confusion Matrix"
    )
    fig.update_layout(template="plotly_dark", height=480)
    st.plotly_chart(fig, use_container_width=True)

    st.warning(
        "The dataset is highly imbalanced. Accuracy alone is not sufficient "
        "to evaluate earthquake activity classification."
    )
    st.info(
        "Majority-class baseline accuracy: 96.65%. The selected model should "
        "also be assessed using precision, recall, F1-score, Average Precision "
        "and ROC-AUC."
    )

    st.caption(
        "These displayed metrics are from the fixed chronological test split "
        "used in the final model comparison."
    )

# --------------------------------------------------
# PREDICTION CENTRE
# --------------------------------------------------

elif page == "Prediction Centre":

    st.title("🔮 Earthquake Activity Prediction Centre")
    st.write(
        "Estimate the probability of earthquake activity in geographical "
        "grid regions for the following month."
    )
    st.markdown("---")

    try:
        model = load_model()

        features = [
            "Lat_Grid",
            "Lon_Grid",
            "Count_Last_Month",
            "Count_3_Months_Ago",
            "Count_6_Months_Ago",
            "Count_12_Months_Ago"
        ]

        missing = [column for column in features if column not in monthly_data.columns]
        if missing:
            st.error(f"Missing model features: {missing}")
            st.stop()

        latest_month = monthly_data["Month"].max()
        latest_data = monthly_data[
            monthly_data["Month"] == latest_month
        ].copy()

        latest_data = latest_data.dropna(subset=features)

        if latest_data.empty:
            st.error("No valid records are available for prediction.")
            st.stop()

        if not hasattr(model, "predict_proba"):
            st.error("The loaded model does not support probability predictions.")
            st.stop()

        X = latest_data[features]

        if hasattr(model, "feature_names_in_"):
            model_features = list(model.feature_names_in_)
            if model_features != features:
                st.error(
                    "The model's expected feature names/order do not match "
                    "the dashboard feature columns."
                )
                st.write("Model expects:", model_features)
                st.write("Dashboard provides:", features)
                st.stop()

        probabilities = model.predict_proba(X)[:, 1]

        latest_data["Activity Probability"] = probabilities

        threshold = 0.84

        latest_data["Predicted Activity"] = np.where(
            probabilities >= threshold,
            "Activity Expected",
            "No Activity Expected"
        )

        forecast_month = latest_month + pd.DateOffset(months=1)

        st.success(f"Forecast Period: {forecast_month.strftime('%B %Y')}")
        st.caption(
            f"Based on historical data through {latest_month.strftime('%B %Y')}."
        )

        col1, col2, col3 = st.columns(3)
        col1.metric("Regions Evaluated", f"{len(latest_data):,}")
        col2.metric(
            "Regions Flagged",
            int((latest_data["Predicted Activity"] == "Activity Expected").sum())
        )
        col3.metric(
            "Average Activity Probability",
            f"{probabilities.mean() * 100:.2f}%"
        )

        st.markdown("---")
        st.subheader("Regional Prediction Results")

        display_data = latest_data[
            [
                "Lat_Grid",
                "Lon_Grid",
                "Activity Probability",
                "Predicted Activity"
            ]
        ].copy()

        display_data["Activity Probability"] = (
            display_data["Activity Probability"] * 100
        ).round(2)

        display_data = display_data.sort_values(
            "Activity Probability",
            ascending=False
        )

        st.dataframe(display_data, use_container_width=True)

        st.markdown("---")
        st.subheader("Top 15 Regions by Activity Probability")

        chart_data = display_data.head(15).copy()
        chart_data["Region"] = (
            "Lat Grid " + chart_data["Lat_Grid"].astype(str)
            + " | Lon Grid " + chart_data["Lon_Grid"].astype(str)
        )

        fig = px.bar(
            chart_data.sort_values("Activity Probability"),
            x="Activity Probability",
            y="Region",
            orientation="h",
            color="Activity Probability",
            color_continuous_scale="Turbo",
            title="Highest Predicted Regional Activity Probabilities"
        )
        fig.update_layout(
            template="plotly_dark",
            height=600,
            xaxis_title="Activity Probability (%)",
            yaxis_title="Geographical Grid Region",
            showlegend=False
        )
        st.plotly_chart(fig, use_container_width=True)

        csv = display_data.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Prediction Results",
            data=csv,
            file_name="earthquake_predictions.csv",
            mime="text/csv"
        )

        st.warning(
            "Research demonstration only. These are experimental regional "
            "activity estimates, not earthquake warnings or predictions of "
            "exact time, location or magnitude. The available dataset ends "
            "in 2016, so this forecast is a historical demonstration, not a "
            "current 2026 forecast."
        )

    except Exception as error:
        st.error(f"Prediction error: {error}")

# --------------------------------------------------
# ABOUT PROJECT
# --------------------------------------------------

elif page == "About Project":

    st.title("📘 About the Project")
    st.markdown("---")

    st.subheader("EARTHQUAKE PREDICTION SYSTEM")
    st.write(
        "The EARTHQUAKE PREDICTION SYSTEM is a machine-learning academic "
        "project designed to analyse historical earthquake records and "
        "estimate the probability of earthquake activity in geographical "
        "grid regions."
    )

    st.subheader("Project Objectives")
    st.markdown("""
    - Analyse historical earthquake data.
    - Study earthquake magnitude and depth patterns.
    - Identify earthquake-active geographical regions.
    - Perform temporal and regional analysis.
    - Develop and evaluate machine-learning models.
    - Estimate next-month regional earthquake activity.
    """)

    st.subheader("Technologies Used")
    st.markdown("""
    - Python
    - Pandas and NumPy
    - Plotly
    - Scikit-learn
    - XGBoost
    - TensorFlow and Keras
    - Streamlit
    """)

    st.subheader("Dataset")
    st.write("USGS Earthquake Database from Kaggle.")

    st.subheader("Project Scope")
    st.info(
        "This project provides experimental regional monthly earthquake "
        "activity forecasting using historical data. It is not an operational "
        "earthquake early-warning system and does not predict exact earthquake "
        "time, location or magnitude."
    )

    st.markdown("---")
    st.caption("EARTHQUAKE PREDICTION SYSTEM | MCA Data Science Project | 2026")