"""
Customer Churn Prediction dashboard.
Run: streamlit run app.py
The model is trained automatically the first time if model files are missing.
"""
from pathlib import Path
import json
import subprocess
import sys
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import confusion_matrix, classification_report

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "customer_churn.csv"
MODEL_PATH = ROOT / "models" / "best_churn_model.joblib"
ALL_MODELS_PATH = ROOT / "models" / "all_churn_models.joblib"
META_PATH = ROOT / "models" / "metadata.json"
METRICS_PATH = ROOT / "reports" / "model_comparison.csv"

st.set_page_config(page_title="Customer Churn Analytics", page_icon="📊", layout="wide")

@st.cache_resource
def load_assets():
    if not MODEL_PATH.exists() or not ALL_MODELS_PATH.exists():
        result = subprocess.run([sys.executable, str(ROOT / "train_model.py")], cwd=ROOT, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(result.stderr or result.stdout or "Model training failed.")
    model = joblib.load(MODEL_PATH)
    models = joblib.load(ALL_MODELS_PATH)
    meta = json.loads(META_PATH.read_text())
    return model, models, meta

@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["ChurnFlag"] = df["Churn"].map({"No": 0, "Yes": 1})
    return df

st.title("📊 Customer Churn Prediction & Analytics")
st.caption("Machine learning models to identify customers who may leave, with an interactive retention dashboard.")

try:
    best_model, all_models, meta = load_assets()
    df = load_data()
except Exception as exc:
    st.error(f"Could not load the project data or model: {exc}")
    st.stop()

# Sidebar filters
st.sidebar.header("Dashboard Filters")
contracts = sorted(df["Contract"].dropna().unique().tolist())
selected_contracts = st.sidebar.multiselect("Contract type", contracts, default=contracts)
internet_types = sorted(df["InternetService"].dropna().unique().tolist())
selected_internet = st.sidebar.multiselect("Internet service", internet_types, default=internet_types)
filtered = df[df["Contract"].isin(selected_contracts) & df["InternetService"].isin(selected_internet)].copy()
if filtered.empty:
    st.warning("No customers match these filters. Please change the selections.")
    st.stop()

total = len(filtered)
churned = int(filtered["ChurnFlag"].sum())
churn_rate = churned / total * 100 if total else 0
retained = total - churned
avg_monthly = filtered["MonthlyCharges"].mean()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Customers", f"{total:,}")
c2.metric("Churned customers", f"{churned:,}")
c3.metric("Churn rate", f"{churn_rate:.1f}%")
c4.metric("Average monthly charge", f"${avg_monthly:,.2f}")

tab1, tab2, tab3, tab4 = st.tabs(["Overview", "Model Comparison", "Predict a Customer", "Customer Data"])

with tab1:
    left, right = st.columns(2)
    with left:
        counts = filtered["Churn"].value_counts().rename_axis("Status").reset_index(name="Customers")
        fig = px.pie(counts, names="Status", values="Customers", hole=0.48, title="Customer retention vs churn")
        st.plotly_chart(fig, use_container_width=True)
    with right:
        contract_churn = filtered.groupby("Contract", as_index=False)["ChurnFlag"].mean()
        contract_churn["Churn Rate (%)"] = contract_churn["ChurnFlag"] * 100
        fig = px.bar(contract_churn, x="Contract", y="Churn Rate (%)", color="Contract",
                     title="Churn rate by contract type", text_auto=".1f")
        st.plotly_chart(fig, use_container_width=True)

    left, right = st.columns(2)
    with left:
        tenure = filtered.groupby("Churn", as_index=False)["tenure"].mean()
        fig = px.bar(tenure, x="Churn", y="tenure", color="Churn", title="Average customer tenure")
        st.plotly_chart(fig, use_container_width=True)
    with right:
        fig = px.histogram(filtered, x="MonthlyCharges", color="Churn", nbins=30,
                           barmode="overlay", opacity=0.75, title="Monthly charges by churn status")
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Key observations")
    st.write(f"- **{churn_rate:.1f}%** of customers in the selected segment have churned.")
    st.write(f"- Average tenure is **{filtered.loc[filtered.Churn == 'Yes', 'tenure'].mean():.1f} months** for churned customers and **{filtered.loc[filtered.Churn == 'No', 'tenure'].mean():.1f} months** for retained customers.")
    st.write("- Contract type, tenure, monthly charges and service selections can help explain churn patterns.")

with tab2:
    st.subheader("Compare machine learning models")
    if METRICS_PATH.exists():
        metrics = pd.read_csv(METRICS_PATH)
        st.dataframe(metrics.style.format({c: "{:.3f}" for c in metrics.columns if c != "Model"}), use_container_width=True)
        plot_df = metrics.melt(id_vars="Model", var_name="Metric", value_name="Score")
        fig = px.bar(plot_df, x="Model", y="Score", color="Metric", barmode="group",
                     title="Model performance comparison", range_y=[0, 1])
        st.plotly_chart(fig, use_container_width=True)
        st.success(f"Selected model: {meta['best_model']} (highest F1 score on the held-out test set).")
    else:
        st.info("Run python train_model.py to generate the model comparison report.")

with tab3:
    st.subheader("Estimate churn risk for a customer")
    st.caption("Enter customer details. The model returns a probability estimate, not a guarantee.")
    with st.form("prediction_form"):
        col1, col2, col3 = st.columns(3)
        with col1:
            gender = st.selectbox("Gender", ["Female", "Male"])
            senior = st.selectbox("Senior citizen", [0, 1], format_func=lambda x: "Yes" if x else "No")
            partner = st.selectbox("Has partner", ["Yes", "No"])
            dependents = st.selectbox("Has dependents", ["Yes", "No"])
            tenure = st.slider("Tenure (months)", 0, 72, 12)
            phone = st.selectbox("Phone service", ["Yes", "No"])
            multiple = st.selectbox("Multiple lines", ["No", "Yes", "No phone service"])
        with col2:
            internet = st.selectbox("Internet service", ["DSL", "Fiber optic", "No"])
            security = st.selectbox("Online security", ["Yes", "No", "No internet service"])
            backup = st.selectbox("Online backup", ["Yes", "No", "No internet service"])
            protection = st.selectbox("Device protection", ["Yes", "No", "No internet service"])
            support = st.selectbox("Tech support", ["Yes", "No", "No internet service"])
            tv = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
            movies = st.selectbox("Streaming movies", ["Yes", "No", "No internet service"])
        with col3:
            contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
            paperless = st.selectbox("Paperless billing", ["Yes", "No"])
            payment = st.selectbox("Payment method", ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"])
            monthly = st.number_input("Monthly charges ($)", min_value=0.0, max_value=500.0, value=70.0, step=1.0)
            total_charges = st.number_input("Total charges ($)", min_value=0.0, max_value=100000.0, value=840.0, step=10.0)
        submitted = st.form_submit_button("Predict churn risk", type="primary")

    if submitted:
        sample = pd.DataFrame([{
            "gender": gender, "SeniorCitizen": senior, "Partner": partner, "Dependents": dependents,
            "tenure": tenure, "PhoneService": phone, "MultipleLines": multiple,
            "InternetService": internet, "OnlineSecurity": security, "OnlineBackup": backup,
            "DeviceProtection": protection, "TechSupport": support, "StreamingTV": tv,
            "StreamingMovies": movies, "Contract": contract, "PaperlessBilling": paperless,
            "PaymentMethod": payment, "MonthlyCharges": monthly, "TotalCharges": total_charges
        }])
        probability = float(best_model.predict_proba(sample)[0, 1])
        st.metric("Estimated churn probability", f"{probability*100:.1f}%")
        if probability >= 0.60:
            st.error("High risk: consider proactive customer-retention support.")
        elif probability >= 0.30:
            st.warning("Medium risk: monitor this customer and review their service experience.")
        else:
            st.success("Low risk based on the entered details.")
        st.progress(min(max(probability, 0.0), 1.0))

with tab4:
    st.subheader("Filtered customer records")
    show_cols = ["customerID", "gender", "tenure", "Contract", "InternetService", "MonthlyCharges", "TotalCharges", "Churn"]
    st.dataframe(filtered[show_cols], use_container_width=True, height=420)
    st.download_button("Download filtered customer data (CSV)", filtered.to_csv(index=False).encode("utf-8"),
                       file_name="filtered_customer_churn.csv", mime="text/csv")

st.divider()
st.caption("Dataset: Telco Customer Churn sample supplied with this project. MonthlyCharges is shown as a customer billing measure; this dataset does not include dated transaction records, so a true monthly sales time-series is not calculated.")
