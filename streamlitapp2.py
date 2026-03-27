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

# Define feature categories
numerical_features = ['annual_inc', 'dti', 'fico_range_low', 'fico_range_high', 'open_acc', 'revol_util', 'total_acc']
purpose_options = [f.replace("purpose_", "") for f in features if f.startswith("purpose_")]
home_options = [f.replace("home_ownership_", "") for f in features if f.startswith("home_ownership_")]

# Streamlit UI
st.title("💰 Voting Regressor Loan Prediction App")

user_input = {}

st.header("📊 Financial Inputs")
for col in numerical_features:
    if col == 'annual_inc':
        income = st.number_input("Annual Income ($)", value=50000.0, step=100.0)
        if income < 5000:
            st.warning("⚠️ Income too low — treating as $0.")
            user_input[col] = 0
        elif income < 0:
            st.error("❌ Income cannot be negative.")
            st.stop()
        else:
            user_input[col] = income
    else:
        val = st.number_input(f"{col.replace('_', ' ').title()}", value=0.0)
        if val < 0:
            st.error(f"❌ {col} cannot be negative.")
            st.stop()
        user_input[col] = val

st.header("🏠 Loan Context")
selected_purpose = st.selectbox("Purpose", purpose_options)
selected_home = st.selectbox("Home Ownership", home_options)

# One-hot encoding
for col in features:
    if col.startswith("purpose_"):
        user_input[col] = 1 if col == f"purpose_{selected_purpose}" else 0
    elif col.startswith("home_ownership_"):
        user_input[col] = 1 if col == f"home_ownership_{selected_home}" else 0

# Prepare input for model
input_df = pd.DataFrame([user_input])[features]
scaled_input = scaler.transform(input_df)

# Prediction
if st.button("🔍 Predict Loan Amount"):
    prediction = model.predict(scaled_input)[0]
    st.success(f"🎯 Predicted Loan Amount: ${prediction:,.2f}")
