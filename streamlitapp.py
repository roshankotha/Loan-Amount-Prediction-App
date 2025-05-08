import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt

# ------------------- Load Trained Model ------------------- #
MODEL_PATH = "xgb_loan_model.pkl"
FEATURES_PATH = "model_features.pkl"

st.set_page_config(page_title="Loan Predictor", layout="centered", initial_sidebar_state="collapsed")

st.markdown("<h1 style='text-align: center;'>🏦 Loan Amount Predictor</h1>", unsafe_allow_html=True)
st.markdown("### Estimate the **recommended loan amount** based on borrower details.")

try:
    model = joblib.load(MODEL_PATH)
    feature_list = joblib.load(FEATURES_PATH)
except Exception as e:
    st.error(f"❌ Failed to load model or features: {e}")
    st.stop()

# ------------------- Input Form ------------------- #
with st.form("loan_form"):
    annual_inc = st.number_input("Annual Income ($)", min_value=1, value=60000)
    dti = st.number_input("Debt-to-Income Ratio (%)", min_value=0.0, max_value=100.0, value=20.0)

    purpose = st.selectbox("Loan Purpose", [
        'credit_card', 'debt_consolidation', 'home_improvement', 'major_purchase',
        'small_business', 'car', 'house', 'moving', 'medical', 'vacation', 'wedding', 'other'
    ])

    term = st.selectbox("Loan Term", ['36 months', '60 months'])

    home_ownership = st.selectbox("Home Ownership", ['RENT', 'MORTGAGE', 'OWN', 'OTHER'])

    submitted = st.form_submit_button("🔍 Predict Loan Amount")

# ------------------- Preprocessing ------------------- #
if submitted:
    input_df = pd.DataFrame([{
        'annual_inc': annual_inc,
        'dti': dti,
        'purpose': purpose,
        'term': term,
        'home_ownership': home_ownership
    }])

    # One-hot encode input
    input_encoded = pd.get_dummies(input_df)

    # Add missing columns
    for col in feature_list:
        if col not in input_encoded.columns:
            input_encoded[col] = 0

    # Reorder to match training
    input_encoded = input_encoded[feature_list]

    # ------------------- Prediction ------------------- #
    try:
        log_pred = model.predict(input_encoded)[0]
        prediction = np.expm1(log_pred)
        st.success(f"💰 Predicted Loan Amount: **${prediction:,.2f}**")

        # ------------------- SHAP Explanation ------------------- #
        st.markdown("### 📊 SHAP Feature Impact")

        shap.initjs()
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(input_encoded)

        fig, ax = plt.subplots()
        shap.waterfall_plot(shap.Explanation(
            values=shap_values[0],
            base_values=explainer.expected_value,
            data=input_encoded.iloc[0]
        ), max_display=10, show=False)

        st.pyplot(fig)

    except Exception as e:
        st.error(f"❌ Prediction or SHAP failed: {e}")
