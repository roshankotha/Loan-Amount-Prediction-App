import streamlit as st
import pickle
import numpy as np
import pandas as pd

# Load final model, scaler, and feature list
with open("final_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("final_scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

with open("final_features.pkl", "rb") as f:
    feature_list = pickle.load(f)

st.title("Loan Amount Prediction App")

# Collect user input for each feature
user_input = {}
for feature in feature_list:
    if 'purpose_' in feature or 'home_ownership_' in feature:
        continue  # We will handle these separately
    user_input[feature] = st.number_input(f"Enter {feature}", step=1.0)

# One-hot encode categorical variables
purpose_options = [f.replace('purpose_', '') for f in feature_list if 'purpose_' in f]
selected_purpose = st.selectbox("Select purpose", purpose_options)

home_options = [f.replace('home_ownership_', '') for f in feature_list if 'home_ownership_' in f]
selected_home = st.selectbox("Select home ownership", home_options)

# Add one-hot columns
for col in feature_list:
    if 'purpose_' in col:
        user_input[col] = 1 if col == f"purpose_{selected_purpose}" else 0
    elif 'home_ownership_' in col:
        user_input[col] = 1 if col == f"home_ownership_{selected_home}" else 0

# Convert to DataFrame
input_df = pd.DataFrame([user_input])[feature_list]

# Scale the input
input_scaled = scaler.transform(input_df)

# Predict
if st.button("Predict Loan Amount"):
    prediction = model.predict(input_scaled)[0]
    st.success(f"Predicted Loan Amount: ${prediction:,.2f}")
