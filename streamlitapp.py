import streamlit as st
import pandas as pd
import joblib
import os

# ------------------- Load Model and Features ------------------- #
MODEL_PATH = "xgb_loan_model.pkl"
FEATURES_PATH = "model_features.pkl"

try:
    model = joblib.load(MODEL_PATH)
    feature_list = joblib.load(FEATURES_PATH)
    st.sidebar.success("✅ Model loaded successfully.")
except FileNotFoundError:
    st.sidebar.error("❌ Model or feature file not found!")
    st.stop()
except Exception as e:
    st.sidebar.error(f"⚠️ Error loading model: {e}")
    st.stop()

# ------------------- App Header ------------------- #
st.title("🏦 Loan Amount Predictor")
st.markdown("Estimate the **recommended loan amount** a borrower may be eligible for.")

# ------------------- Input Fields ------------------- #
annual_inc = st.number_input("Annual Income ($)", min_value=0, value=60000)
dti = st.number_input("Debt-to-Income Ratio", min_value=0.0, value=15.0)
emp_length = st.selectbox("Employment Length", [
    '< 1 year', '1 year', '2 years', '3 years', '4 years', '5 years',
    '6 years', '7 years', '8 years', '9 years', '10+ years', 'Unknown'
])
purpose = st.selectbox("Loan Purpose", [
    'debt_consolidation', 'credit_card', 'home_improvement', 'major_purchase',
    'small_business', 'car', 'house', 'moving', 'medical', 'vacation', 'wedding', 'other'
])
term = st.selectbox("Loan Term", ['36 months', '60 months'])
home_ownership = st.selectbox("Home Ownership", ['RENT', 'MORTGAGE', 'OWN', 'OTHER'])

# ------------------- Preprocess Input ------------------- #
emp_length_map = {
    '< 1 year': 0, '1 year': 1, '2 years': 2, '3 years': 3, '4 years': 4,
    '5 years': 5, '6 years': 6, '7 years': 7, '8 years': 8, '9 years': 9,
    '10+ years': 10, 'Unknown': -1
}
emp_length_num = emp_length_map[emp_length]

input_df = pd.DataFrame([{
    'annual_inc': annual_inc,
    'dti': dti,
    'emp_length_num': emp_length_num,
    'purpose': purpose,
    'term': term,
    'home_ownership': home_ownership
}])

# One-hot encode & align columns
input_encoded = pd.get_dummies(input_df)
missing_cols = [col for col in feature_list if col not in input_encoded.columns]
for col in missing_cols:
    input_encoded[col] = 0
input_encoded = input_encoded[feature_list]

# ------------------- Predict Button ------------------- #
if st.button("🔍 Predict Loan Amount"):
    prediction = model.predict(input_encoded)[0]
    st.success(f"💰 Predicted Loan Amount: **${prediction:,.2f}**")
