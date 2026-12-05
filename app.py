
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt

from tensorflow.keras.models import load_model

# =====================================
# PAGE CONFIGURATION
# =====================================

st.set_page_config(
    page_title="AI Bank Fraud Detection",
    page_icon="🏦",
    layout="wide"
)

# =====================================
# PROFESSIONAL DESIGN
# =====================================

st.markdown("""
<style>
.stApp {
    background-color: #f4f7fb;
}
h1 {
    color: #12345a;
}
h2, h3 {
    color: #234b70;
}
[data-testid="stMetric"] {
    background-color: white;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #dce5ef;
}
.stButton button {
    background-color: #1769aa;
    color: white;
    border-radius: 8px;
    border: none;
    padding: 10px 20px;
}
</style>
""", unsafe_allow_html=True)

# =====================================
# SESSION STATE
# =====================================

if "history" not in st.session_state:
    st.session_state["history"] = []

# =====================================
# HEADER
# =====================================

st.title("🏦 AI-Based Bank Fraud Detection")
st.markdown(
    "### Intelligent Transaction Monitoring Dashboard"
)

st.write(
    "An educational machine learning system "
    "for identifying potentially suspicious transactions."
)

st.divider()

# =====================================
# LOAD MODELS
# =====================================

@st.cache_resource
def load_models():

    model = joblib.load("xgboost_fraud_model.pkl")

    autoencoder = load_model("autoencoder_model.keras")

    scaler = joblib.load("autoencoder_scaler.pkl")

    threshold = joblib.load("autoencoder_threshold.pkl")

    explainer = shap.TreeExplainer(model)

    return model, autoencoder, scaler, threshold, explainer


try:

    model, autoencoder, scaler, threshold, explainer = load_models()

except Exception as e:

    st.error("Unable to load trained models.")
    st.code(str(e))
    st.stop()

# =====================================
# TRANSACTION FEATURES
# =====================================

features = [
    "Time", "V1", "V2", "V3", "V4", "V5", "V6",
    "V7", "V8", "V9", "V10", "V11", "V12", "V13",
    "V14", "V15", "V16", "V17", "V18", "V19",
    "V20", "V21", "V22", "V23", "V24", "V25",
    "V26", "V27", "V28", "Amount"
]

# =====================================
# DASHBOARD SUMMARY
# =====================================

st.subheader("📊 Dashboard Overview")

if st.session_state["history"]:

    history_df = pd.DataFrame(st.session_state["history"])

    total = len(history_df)

    fraud_count = (
        history_df["Prediction"] == "Fraud"
    ).sum()

    genuine_count = (
        history_df["Prediction"] == "Genuine"
    ).sum()

    fraud_rate = fraud_count / total * 100

else:

    total = 0
    fraud_count = 0
    genuine_count = 0
    fraud_rate = 0

c1, c2, c3, c4 = st.columns(4)

c1.metric("Total Transactions", total)
c2.metric("Fraud Detected", fraud_count)
c3.metric("Genuine Transactions", genuine_count)
c4.metric("Fraud Rate", f"{fraud_rate:.2f}%")

st.divider()

# =====================================
# INPUT SECTION
# =====================================

st.subheader("💳 Enter Transaction Details")

values = {}

with st.expander("Enter transaction features", expanded=True):

    col1, col2 = st.columns(2)

    for i, feature in enumerate(features):

        with col1 if i % 2 == 0 else col2:

            values[feature] = st.number_input(
                feature,
                value=0.0,
                format="%.6f",
                key=f"input_{feature}"
            )

# =====================================
# PREDICTION BUTTON
# =====================================

if st.button("🔍 Check Transaction", use_container_width=True):

    input_data = pd.DataFrame(
        [values],
        columns=features
    )

    # XGBOOST PREDICTION

    prediction = model.predict(input_data)[0]

    probability = model.predict_proba(input_data)[0][1]

    # AUTOENCODER PREDICTION

    scaled_input = scaler.transform(input_data)

    reconstructed = autoencoder.predict(
        scaled_input,
        verbose=0
    )

    reconstruction_error = np.mean(
        np.square(scaled_input - reconstructed),
        axis=1
    )[0]

    anomaly = reconstruction_error > threshold

    # =================================
    # SAVE TRANSACTION
    # =================================

    record = values.copy()

    record["Fraud Probability"] = float(probability)

    record["Reconstruction Error"] = float(
        reconstruction_error
    )

    record["Prediction"] = (
        "Fraud" if prediction == 1 else "Genuine"
    )

    record["Anomaly"] = (
        "Yes" if anomaly else "No"
    )

    st.session_state["history"].append(record)

    # =================================
    # PREDICTION RESULTS
    # =================================

    st.divider()

    st.subheader("🔎 Transaction Prediction")

    r1, r2 = st.columns(2)

    r1.metric(
        "Estimated Fraud Probability",
        f"{probability:.2%}"
    )

    r2.metric(
        "Reconstruction Error",
        f"{reconstruction_error:.6f}"
    )

    if prediction == 1:

        st.error("🚨 Suspicious transaction detected!")

    else:

        st.success("✅ Transaction classified as genuine by the model.")

    # =================================
    # WARNING MESSAGES
    # =================================

    st.subheader("⚠️ Fraud Warning Centre")

    warnings = []

    if prediction == 1:
        warnings.append("Warning 1: Model classified this transaction as suspicious.")

    if anomaly:
        warnings.append("Warning 2: Unusual transaction pattern detected.")

    if probability > 0.50:
        warnings.append("Warning 3: Fraud probability is above 50%.")

    if reconstruction_error > threshold:
        warnings.append("Warning 4: Reconstruction error exceeds the threshold.")

    if prediction == 1 and anomaly:
        warnings.append("Warning 5: Both models indicate suspicious activity.")

    if warnings:

        for warning in warnings:
            st.warning(warning)

    else:

        st.success("No warning conditions were triggered.")

    # =================================
    # FRAUD PROBABILITY GRAPH
    # =================================

    st.subheader("📈 Fraud Probability Analysis")

    probability_data = pd.DataFrame({
        "Transaction Type": ["Genuine", "Fraud"],
        "Probability": [
            1 - probability,
            probability
        ]
    })

    st.bar_chart(
        probability_data,
        x="Transaction Type",
        y="Probability"
    )

    # =================================
    # RECONSTRUCTION ERROR GRAPH
    # =================================

    st.subheader("📉 Anomaly Detection Analysis")

    error_data = pd.DataFrame({
        "Measurement": [
            "Reconstruction Error",
            "Threshold"
        ],
        "Value": [
            reconstruction_error,
            threshold
        ]
    })

    st.bar_chart(
        error_data,
        x="Measurement",
        y="Value"
    )

    # =================================
    # SHAP EXPLANATION
    # =================================

    st.subheader("🧠 AI Decision Explanation")

    try:

        shap_values = explainer(input_data)

        plt.figure(figsize=(10, 6))

        shap.plots.waterfall(
            shap_values[0],
            show=False
        )

        st.pyplot(plt.gcf())

        plt.close()

    except Exception as e:

        st.info("SHAP explanation could not be displayed.")

        st.code(str(e))

    st.caption(
        "Predictions are educational estimates, not proof of fraud."
    )

# =====================================
# TRANSACTION HISTORY
# =====================================

st.divider()

st.subheader("📋 Transaction History")

if st.session_state["history"]:

    history_df = pd.DataFrame(
        st.session_state["history"]
    )

    st.dataframe(
        history_df,
        use_container_width=True
    )

    csv = history_df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="⬇️ Download Transaction Records",
        data=csv,
        file_name="bank_transaction_records.csv",
        mime="text/csv",
        use_container_width=True
    )

    if st.button("🗑️ Clear Transaction History"):

        st.session_state["history"] = []

        st.rerun()

else:

    st.info("No transaction records available yet.")

# =====================================
# FOOTER
# =====================================

st.divider()

st.caption(
    "AI-Based Bank Fraud Detection System | "
    "Machine Learning | XGBoost | Autoencoder | SHAP"
)

st.caption(
    "Academic project demonstration only. "
    "Not intended for real banking decisions."
)
