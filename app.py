import streamlit as st
import pandas as pd
import joblib

# Load model + features
model = joblib.load("xgb_loan_model.pkl")
features = joblib.load("model_features.pkl")

# App UI
st.title("🏦 Loan Amount Predictor (XGBoost)")
annual_inc = st.number_input("Annual Income", value=60000)
dti = st.number_input("DTI", value=15.0)
purpose = st.selectbox("Purpose", ['debt_consolidation', 'credit_card', 'home_improvement', 'major_purchase', 'other'])
term = st.selectbox("Term", ['36 months', '60 months'])
home_ownership = st.selectbox("Home Ownership", ['RENT', 'MORTGAGE', 'OWN'])

# Format input
input_dict = {
    'annual_inc': annual_inc,
    'dti': dti,
    'purpose': purpose,
    'term': term,
    'home_ownership': home_ownership
}
df = pd.DataFrame([input_dict])
df_encoded = pd.get_dummies(df)

# Align with training
for col in features:
    if col not in df_encoded:
        df_encoded[col] = 0
df_encoded = df_encoded[features]

# Ensure missing cols are added
for col in features:
    if col not in df_encoded.columns:
        df_encoded[col] = 0

# Drop any extra cols not used during training
df_encoded = df_encoded[features]


# Predict
if st.button("Predict Loan Amount"):
    pred = model.predict(df_encoded)[0]
    st.success(f"💰 Predicted Loan Amount: ${pred:,.2f}")
