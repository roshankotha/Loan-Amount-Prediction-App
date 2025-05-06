import streamlit as st
import pandas as pd
import numpy as np
import joblib

# ✅ Load model and training feature list
model = joblib.load("xgb_loan_model.pkl")
features = joblib.load("model_features.pkl")

# 🧠 Input UI
st.title("🏦 Loan Amount Predictor (XGBoost)")
st.markdown("Enter applicant info to get a loan prediction based on LendingClub data.")

# Sample inputs
annual_inc = st.number_input("Annual Income ($)", min_value=0, value=60000)
dti = st.number_input("Debt-to-Income Ratio", min_value=0.0, value=15.0)
purpose = st.selectbox("Purpose", ['debt_consolidation', 'credit_card', 'home_improvement', 'major_purchase', 'other'])
term = st.selectbox("Loan Term", ['36 months', '60 months'])
home_ownership = st.selectbox("Home Ownership", ['RENT', 'MORTGAGE', 'OWN'])

# 🔄 Format as DataFrame
input_data = {
    'annual_inc': annual_inc,
    'dti': dti,
    'purpose': purpose,
    'term': term,
    'home_ownership': home_ownership
}
input_df = pd.DataFrame([input_data])

# 🧠 One-hot encode and align with training
input_encoded = pd.get_dummies(input_df)
for col in features:
    if col not in input_encoded.columns:
        input_encoded[col] = 0
input_encoded = input_encoded[features]

# 🔮 Predict
if st.button("Predict Loan Amount"):
    try:
        prediction = model.predict(input_encoded)[0]
        st.success(f"💰 Predicted Loan Amount: ${prediction:,.2f}")
    except Exception as e:
        st.error(f"❌ Prediction failed: {e}")
