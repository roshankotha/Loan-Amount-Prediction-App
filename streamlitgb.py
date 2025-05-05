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

# Split into numerical + encoded categorical
numerical_features = [
    'annual_inc', 'dti', 'fico_range_low', 'fico_range_high',
    'open_acc', 'revol_util', 'total_acc'
]
purpose_options = [f.replace("purpose_", "") for f in features if f.startswith("purpose_")]
home_options = [f.replace("home_ownership_", "") for f in features if f.startswith("home_ownership_")]

# App UI
st.title("💸 Loan Amount Prediction App (Improved Model)")
st.markdown("### Input Financial Details")

user_input = {}

# Numerical inputs
for col in numerical_features:
    if col == 'annual_inc':
        raw_income = st.number_input("Annual Income", value=50000.0)
        user_input['annual_inc'] = np.log1p(raw_income)
    else:
        user_input[col] = st.number_input(f"{col.replace('_', ' ').title()}", value=0.0)

# Categorical: Purpose
st.markdown("### Loan Purpose & Home Ownership")
selected_purpose = st.selectbox("Purpose of Loan", purpose_options)
selected_home = st.selectbox("Home Ownership", home_options)

# One-hot encoding logic
for col in features:
    if col.startswith("purpose_"):
        user_input[col] = 1 if col == f"purpose_{selected_purpose}" else 0
    elif col.startswith("home_ownership_"):
        user_input[col] = 1 if col == f"home_ownership_{selected_home}" else 0

# Prepare input for prediction
input_df = pd.DataFrame([user_input])[features]
scaled_input = scaler.transform(input_df)

# Predict
if st.button("🔍 Predict Loan Amount"):
    prediction = model.predict(scaled_input)[0]
    st.success(f"🎯 Predicted Loan Amount: ${prediction:,.2f}")
