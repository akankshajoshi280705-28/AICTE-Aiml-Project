import os
import streamlit as st
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

----------------------------


Page Configuration


----------------------------

st.set_page_config(
page_title="Smart Loan Prediction System",
page_icon="🏦",
layout="wide"
)

----------------------------


Custom Styling


----------------------------

st.markdown("""
""", unsafe_allow_html=True)

----------------------------


Train & Cache Model Directly from Dataset


----------------------------

@st.cache_resource
def load_model_and_encoders():
base_dir = os.path.dirname(os.path.abspath(file))
csv_path = os.path.join(base_dir, "..", "datasets", "loan_data.csv")
df = pd.read_csv(csv_path)
df.columns = df.columns.str.strip()
if "loan_id" in df.columns:
df.drop("loan_id", axis=1, inplace=True)
for col in df.select_dtypes(include="object").columns:
df[col] = df[col].str.strip()
df.fillna(df.mode().iloc[0], inplace=True)
encoders = {}
for column in df.select_dtypes(include="object").columns:
le = LabelEncoder()
df[column] = le.fit_transform(df[column])
encoders[column] = le
X = df.drop("loan_status", axis=1)
y = df["loan_status"]
clf = RandomForestClassifier(random_state=42)
clf.fit(X, y)
return clf, encoders
model, encoders = load_model_and_encoders()

----------------------------


Title Section


----------------------------

st.title("🏦 Smart Loan Approval Prediction System")
st.write("### Enter Applicant Details Below")
st.divider()

----------------------------


Input Layout


----------------------------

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

----------------------------


Prediction Button


----------------------------

if st.button("🔍 Predict Loan Status"):

Encode categorical variables

education_encoded = encoders["education"].transform([education])
self_employed_encoded = encoders["self_employed"].transform([self_employed])

Create feature array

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

Prediction

prediction = model.predict(features)
probability = model.predict_proba(features)
result = encoders["loan_status"].inverse_transform([prediction])
approval_prob = round(max(probability) * 100, 2)

----------------------------


Summary Section


----------------------------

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

Risk Level Indicator

if approval_prob >= 75:
st.success("🟢 Risk Level: Low")
elif approval_prob >= 50:
st.warning("🟡 Risk Level: Medium")
else:
st.error("🔴 Risk Level: High")
st.divider()

----------------------------


Final Result Display


----------------------------

if result == "Approved":
st.success("🎉 Loan Approved!")
st.balloons()
else:
st.error("❌ Loan Rejected")
