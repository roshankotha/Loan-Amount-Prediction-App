# streampp.py – Final Streamlit App with Refined Input Validation
import streamlit as st
import pickle
import numpy as np
import pandas as pd

# Load model, scaler, and feature list
with open("final_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("final_scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

with open("final_features.pkl", "rb") as f:
    features = pickle.load(f)

# Define feature groups
numerical_features = [
    'annual_inc', 'dti', 'fico_range_low', 'fico_range_high',
    'open_acc', 'revol_util', 'total_acc'
]
purpose_options = [f.replace("purpose_", "") for f in features if f.startswith("purpose_")]
home_options = [f.replace("home_ownership_", "") for f in features if f.startswith("home_ownership_")]

# Streamlit UI
st.title("\U0001F4B5 Loan Amount Prediction App – Alpha Version")
st.markdown("Input your financial details. The model will analyze and predict the potential approved loan amount.")

user_input = {}

# Numerical Inputs with Refined Validation
st.header("\U0001F4CA Financial Details")
for col in numerical_features:
    if col == 'annual_inc':
        income_input = st.number_input("Annual Income ($)", value=50000.0, step=100.0)
        if income_input < 0:
            st.error("❌ Income cannot be negative.")
            st.stop()
        elif income_input < 5000:
            st.warning("⚠️ Income is very low. Treating as $0 for evaluation.")
            user_input[col] = 0
        else:
            user_input[col] = income_input
    else:
        val = st.number_input(f"{col.replace('_', ' ').title()}", value=0.0)
        if val < 0:
            st.error(f"❌ {col.replace('_', ' ').title()} cannot be negative.")
            st.stop()
        user_input[col] = val

# Categorical Inputs
st.header("\U0001F3E0 Loan Context")
selected_purpose = st.selectbox("Purpose of Loan", purpose_options)
selected_home = st.selectbox("Home Ownership", home_options)

# One-hot Encoding
for col in features:
    if col.startswith("purpose_"):
        user_input[col] = 1 if col == f"purpose_{selected_purpose}" else 0
    elif col.startswith("home_ownership_"):
        user_input[col] = 1 if col == f"home_ownership_{selected_home}" else 0

# Prediction Preparation
input_df = pd.DataFrame([user_input])[features]
scaled_input = scaler.transform(input_df)

# Predict
if st.button("\U0001F50D Predict Loan Amount"):
    prediction = model.predict(scaled_input)[0]
    st.success(f"\U0001F3AF Predicted Loan Amount: ${prediction:,.2f}")
