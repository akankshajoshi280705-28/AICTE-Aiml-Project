import streamlit as st
import pickle
import numpy as np
import os

# ----------------------------
# Page Configuration
# ----------------------------
st.set_page_config(
    page_title="Smart Loan Prediction System",
    page_icon="🏦",
    layout="wide"
)

# ----------------------------
# Custom Styling
# ----------------------------
st.markdown("""
    <style>
    .main {
        background-color: #f4f6f9;
    }
    .stButton>button {
        background-color: #1f77b4;
        color: white;
        height: 3em;
        width: 100%;
        border-radius: 8px;
        font-size: 16px;
    }
    </style>
""", unsafe_allow_html=True)

# ----------------------------
# Load Model & Encoders

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(BASE_DIR, "..", "backend", "model.pkl")
encoders_path = os.path.join(BASE_DIR, "..", "backend", "encoders.pkl")

model = pickle.load(open(model_path, "rb"))
encoders = pickle.load(open(encoders_path, "rb"))

# ----------------------------
# Title Section
# ----------------------------
st.title("🏦 Smart Loan Approval Prediction System")
st.write("### Enter Applicant Details Below")

st.divider()

# ----------------------------
# Input Layout
# ----------------------------
col1, col2 = st.columns(2)

with col1:
    no_of_dependents = st.number_input("Number of Dependents", min_value=0, step=1)
    education = st.selectbox("Education", ["Graduate", "Not Graduate"])
    self_employed = st.selectbox("Self Employed", ["Yes", "No"])
    income_annum = st.number_input("Annual Income (₹)", min_value=0)
    cibil_score = st.slider("CIBIL Score", 300, 900, 650)

with col2:
    loan_amount = st.number_input("Loan Amount (₹)", min_value=0)
    loan_term = st.number_input("Loan Term (Months)", min_value=0)
    residential_assets_value = st.number_input("Residential Assets Value (₹)", min_value=0)
    commercial_assets_value = st.number_input("Commercial Assets Value (₹)", min_value=0)
    luxury_assets_value = st.number_input("Luxury Assets Value (₹)", min_value=0)
    bank_asset_value = st.number_input("Bank Asset Value (₹)", min_value=0)

st.divider()

# ----------------------------
# Prediction Button
# ----------------------------
if st.button("🔍 Predict Loan Status"):

    # Encode categorical variables
    education_encoded = encoders["education"].transform([education])[0]
    self_employed_encoded = encoders["self_employed"].transform([self_employed])[0]

    # Create feature array
    features = np.array([[  
        no_of_dependents,
        education_encoded,
        self_employed_encoded,
        income_annum,
        loan_amount,
        loan_term,
        cibil_score,
        residential_assets_value,
        commercial_assets_value,
        luxury_assets_value,
        bank_asset_value
    ]])

    # Prediction
    prediction = model.predict(features)[0]
    probability = model.predict_proba(features)[0]
    result = encoders["loan_status"].inverse_transform([prediction])[0]

    approval_prob = round(max(probability) * 100, 2)

    # ----------------------------
    # Summary Section
    # ----------------------------
    st.divider()
    st.subheader("📋 Application Summary")

    colA, colB = st.columns(2)

    with colA:
        st.metric("Annual Income", f"₹ {income_annum:,}")
        st.metric("Loan Amount", f"₹ {loan_amount:,}")
        st.metric("CIBIL Score", cibil_score)

    with colB:
        st.metric("Approval Confidence", f"{approval_prob}%")
        st.progress(int(approval_prob))

        # Risk Level Indicator
        if approval_prob >= 75:
            st.success("🟢 Risk Level: Low")
        elif approval_prob >= 50:
            st.warning("🟡 Risk Level: Medium")
        else:
            st.error("🔴 Risk Level: High")

    st.divider()

    # ----------------------------
    # Final Result Display
    # ----------------------------
    if result == "Approved":
        st.success("🎉 Loan Approved!")
        st.balloons()
    else:
        st.error("❌ Loan Rejected")
