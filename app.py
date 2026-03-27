import streamlit as st
import pandas as pd
import joblib

# ✅ Load model and feature list
try:
    model = joblib.load("xgb_loan_model.pkl")           # Make sure this file exists
    features = joblib.load("model_features.pkl")        # Make sure this file exists
except Exception as e:
    st.error(f"❌ Failed to load model or features: {e}")
    st.stop()

# 🧠 User Inputs
st.title("🏦 Loan Amount Predictor (XGBoost)")
st.markdown("Fill in applicant details to predict the loan amount.")

annual_inc = st.number_input("Annual Income", min_value=0, value=60000)
dti = st.number_input("Debt-to-Income Ratio", min_value=0.0, value=15.0)
purpose = st.selectbox("Loan Purpose", ['debt_consolidation', 'credit_card', 'home_improvement', 'major_purchase', 'other'])
term = st.selectbox("Loan Term", ['36 months', '60 months'])
home_ownership = st.selectbox("Home Ownership", ['RENT', 'MORTGAGE', 'OWN'])

# 🧾 Format inputs
input_dict = {
    'annual_inc': annual_inc,
    'dti': dti,
    'purpose': purpose,
    'term': term,
    'home_ownership': home_ownership
}
input_df = pd.DataFrame([input_dict])
input_encoded = pd.get_dummies(input_df)

# Align with training features
for col in features:
    if col not in input_encoded:
        input_encoded[col] = 0
input_encoded = input_encoded[features]

# 🔮 Predict
if st.button("Predict Loan Amount"):
    try:
        pred = model.predict(input_encoded)[0]
        st.success(f"💰 Predicted Loan Amount: **${pred:,.2f}**")
    except Exception as e:
        st.error(f"❌ Prediction failed: {e}")
