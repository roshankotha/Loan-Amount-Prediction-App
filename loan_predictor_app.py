
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestRegressor, VotingRegressor
from xgboost import XGBRegressor
from sklearn.neural_network import MLPRegressor
import shap
import matplotlib.pyplot as plt

# Load trained models
regressor = joblib.load("voting_regressor.pkl")
classifier = joblib.load("repayment_classifier.pkl")
encoder = joblib.load("onehot_encoder.pkl")

# Load SHAP explainer
explainer = joblib.load("shap_explainer.pkl")

st.set_page_config(page_title="Loan Eligibility Predictor", layout="centered")

st.title("💰 Loan Amount & Repayment Prediction App")
st.markdown("Predict eligible loan amount and probability of successful repayment based on applicant details.")

# --- Sidebar Input ---
st.sidebar.header("Applicant Information")

income = st.sidebar.number_input("Annual Income ($)", min_value=1000, max_value=1000000, value=50000)
dti = st.sidebar.slider("Debt-to-Income Ratio (%)", 0.0, 50.0, 15.0)
emp_length = st.sidebar.slider("Employment Length (years)", 0, 40, 5)
home_ownership = st.sidebar.selectbox("Home Ownership", ['RENT', 'OWN', 'MORTGAGE', 'OTHER'])
purpose = st.sidebar.selectbox("Purpose", ['credit_card', 'debt_consolidation', 'home_improvement', 'major_purchase', 'small_business', 'car'])

# --- Create DataFrame ---
input_data = pd.DataFrame({
    'annual_inc': [income],
    'dti': [dti],
    'emp_length': [emp_length],
    'home_ownership': [home_ownership],
    'purpose': [purpose]
})

# --- Encode Categorical Columns ---
encoded = encoder.transform(input_data[['home_ownership', 'purpose']])
encoded_df = pd.DataFrame(encoded.toarray(), columns=encoder.get_feature_names_out(['home_ownership', 'purpose']))
X_final = pd.concat([input_data[['annual_inc', 'dti', 'emp_length']].reset_index(drop=True), encoded_df.reset_index(drop=True)], axis=1)

# --- Predict Loan Amount ---
predicted_loan = regressor.predict(X_final)[0]

# --- Predict Repayment Probability ---
repayment_proba = classifier.predict_proba(X_final)[0][1]
repayment_label = "✅ Likely to Repay" if repayment_proba >= 0.5 else "❌ Risky Loan"

# --- Display Results ---
st.subheader("🔍 Prediction Results")
st.metric(label="Predicted Loan Amount", value=f"${predicted_loan:,.2f}")
st.metric(label="Repayment Probability", value=f"{repayment_proba*100:.2f}%", delta=None)
st.write(f"**Assessment:** {repayment_label}")

# --- SHAP Explanation ---
st.subheader("🔎 SHAP Explanation (Why This Prediction?)")
shap_values = explainer(X_final)
fig, ax = plt.subplots()
shap.plots.waterfall(shap_values[0], max_display=6, show=False)
st.pyplot(fig)
