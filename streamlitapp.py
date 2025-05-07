import streamlit as st
import pandas as pd
import joblib

# ------------------- Load Model and Features ------------------- #
MODEL_PATH = "xgb_loan_model.pkl"
FEATURES_PATH = "model_features.pkl"

try:
    model = joblib.load(MODEL_PATH)
    feature_list = joblib.load(FEATURES_PATH)
    st.sidebar.success("✅ Model and features loaded successfully.")
    st.sidebar.write("🔍 Model type:", type(model))
except FileNotFoundError:
    st.sidebar.error("❌ Model or features not found!")
    st.stop()
except Exception as e:
    st.sidebar.error(f"⚠️ Error loading model: {e}")
    st.stop()

# ------------------- App Header ------------------- #
st.title("🏦 Loan Amount Predictor")
st.markdown("Use this app to estimate the **loan amount** a borrower might receive based on LendingClub data.")

# ------------------- User Inputs ------------------- #
st.header("🔍 Enter Applicant Information")

annual_inc = st.number_input("📈 Annual Income ($)", min_value=1, value=60000, step=1000)
dti = st.number_input("💳 Debt-to-Income Ratio (%)", min_value=0.0, value=15.0)

purpose = st.selectbox("🎯 Purpose of Loan", [
    'debt_consolidation', 'credit_card', 'home_improvement', 'major_purchase',
    'small_business', 'car', 'house', 'moving', 'medical', 'vacation',
    'wedding', 'other'
])

term = st.selectbox("📅 Loan Term", ['36 months', '60 months'])

home_ownership = st.selectbox("🏠 Home Ownership Status", ['RENT', 'MORTGAGE', 'OWN', 'OTHER'])

# ------------------- Prediction ------------------- #
if st.button("🚀 Predict Loan Amount"):

    # Build input DataFrame
    input_df = pd.DataFrame([{
        'annual_inc': annual_inc,
        'dti': dti,
        'purpose': purpose,
        'term': term,
        'home_ownership': home_ownership
    }])

    # One-hot encode input
    input_encoded = pd.get_dummies(input_df)

    # Add missing columns
    missing_cols = [col for col in feature_list if col not in input_encoded.columns]
    for col in missing_cols:
        input_encoded[col] = 0

    # Ensure correct column order
    input_encoded = input_encoded[feature_list]

    try:
        prediction = model.predict(input_encoded)[0]
        st.success(f"💰 Estimated Loan Amount: **${prediction:,.2f}**")
    except AttributeError:
        st.error("❌ Model prediction failed. The loaded object is not a trained model. Please re-save the model using joblib.dump().")
    except Exception as e:
        st.error(f"❌ Prediction failed: {e}")
