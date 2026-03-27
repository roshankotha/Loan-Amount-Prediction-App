import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

# ------------------- Load Model & Features ------------------- #
model = joblib.load("xgb_loan_model.pkl")
feature_list = joblib.load("model_features.pkl")

# SHAP explainer (init once)
explainer = shap.Explainer(model)

# ------------------- App Layout ------------------- #
st.set_page_config(page_title="Loan Amount Predictor", layout="centered")
st.title("\U0001F3E6 Loan Amount Predictor")
st.markdown("Estimate the **recommended loan amount** based on borrower details.")

with st.sidebar:
    st.header("About this app")
    st.info("This tool uses an XGBoost model trained on LendingClub data to predict loan amounts.")
    st.markdown("Model includes SHAP explanations and monotonic constraints.")

# ------------------- Input Fields ------------------- #
annual_inc = st.number_input("Annual Income ($)", min_value=1000, step=1000, value=60000)
dti = st.number_input("Debt-to-Income Ratio (%)", min_value=0.1, max_value=100.0, step=0.1, value=15.0)
purpose = st.selectbox("Loan Purpose", [
    'credit_card', 'debt_consolidation', 'home_improvement', 'major_purchase',
    'small_business', 'car', 'house', 'moving', 'medical', 'vacation', 'wedding', 'other'
])
term = st.selectbox("Loan Term", ['36 months', '60 months'])
home_ownership = st.selectbox("Home Ownership", ['RENT', 'MORTGAGE', 'OWN', 'OTHER'])

# ------------------- Input Preprocessing ------------------- #
input_df = pd.DataFrame([{
    'annual_inc': annual_inc,
    'dti': dti,
    'purpose': purpose,
    'term': term,
    'home_ownership': home_ownership
}])

# One-hot encode and align
input_encoded = pd.get_dummies(input_df)
missing_cols = [col for col in feature_list if col not in input_encoded.columns]
for col in missing_cols:
    input_encoded[col] = 0
input_encoded = input_encoded[feature_list]  # Ensure order

# ------------------- Prediction ------------------- #
if st.button("\U0001F50D Predict Loan Amount"):
    try:
        pred_log = model.predict(input_encoded)[0]
        pred_amount = np.expm1(pred_log) if pred_log < 12 else 40000

        st.success(f"\U0001F4B0 Predicted Loan Amount: **${pred_amount:,.2f}**")

        # ------------------- SHAP Explanation ------------------- #
        st.subheader("\U0001F4CA Feature Impact (SHAP)")
        shap_values = explainer(input_encoded)
        fig, ax = plt.subplots(figsize=(10, 4))
        shap.plots.waterfall(shap_values[0], show=False)
        st.pyplot(fig)

    except Exception as e:
        st.error(f"❌ Prediction failed: {e}")
