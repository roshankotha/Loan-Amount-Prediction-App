import streamlit as st
import pickle
import numpy as np
import pandas as pd

# Load model, scaler, and features
with open("final_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("final_scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

with open("final_features.pkl", "rb") as f:
    features = pickle.load(f)

st.title("🔍 Loan Amount Prediction App (Gradient Boosting)")

# Separate numerical and one-hot encoded columns
numerical_features = [
    'annual_inc', 'dti', 'fico_range_low', 'fico_range_high',
    'open_acc', 'revol_util', 'total_acc'
]
purpose_options = [f.replace("purpose_", "") for f in features if f.startswith("purpose_")]
home_options = [f.replace("home_ownership_", "") for f in features if f.startswith("home_ownership_")]

# Input: numerical
user_input = {}
st.subheader("📥 Enter Financial Details:")
for col in numerical_features:
    user_input[col] = st.number_input(f"{col.replace('_', ' ').title()}", value=0.0)

# Input: categorical (select boxes)
st.subheader("🏠 Select Purpose & Home Ownership:")
selected_purpose = st.selectbox("Loan Purpose", purpose_options)
selected_home = st.selectbox("Home Ownership", home_options)

# One-hot encode purpose
for col in features:
    if col.startswith("purpose_"):
        user_input[col] = 1 if col == f"purpose_{selected_purpose}" else 0
    elif col.startswith("home_ownership_"):
        user_input[col] = 1 if col == f"home_ownership_{selected_home}" else 0

# Create DataFrame and reorder columns to match training
input_df = pd.DataFrame([user_input])[features]

# Scale the data
scaled_input = scaler.transform(input_df)

# Predict
if st.button("💸 Predict Loan Amount"):
    prediction = model.predict(scaled_input)[0]
    st.success(f"🎯 Predicted Loan Amount: ${prediction:,.2f}")
