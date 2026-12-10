import joblib
import numpy as np
import streamlit as st

model = joblib.load("loan_approval_model.pkl")

st.title("Bank Loan Approval Prediction App")
st.write(
    "Enter the applicant's details below to check loan eligibility using Random Forest."
)

income = st.number_input(
    "Applicant Income (₹'000 / month)", min_value=10, max_value=500, value=50
)
credit_score = st.number_input(
    "Credit Score", min_value=300, max_value=900, value=720
)
loan_amount = st.number_input(
    "Loan Amount (₹'000)", min_value=50, max_value=2000, value=250
)
emp_years = st.number_input(
    "Employment Years", min_value=0, max_value=40, value=5
)

if st.button("Predict Loan Status"):
    input_data = np.array([[income, credit_score, loan_amount, emp_years]])
    prediction = model.predict(input_data)

    if prediction[0] == "Approved":
        st.success("✅ Congratulations! The Loan Application is **Approved**.")
    else:
        st.error("Sorry, the Loan Application is **Rejected**.")
