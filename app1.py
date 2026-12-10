import streamlit as st
import pandas as pd
import joblib

model = joblib.load('loan_model.pkl')

st.title("Bank Loan Approval Prediction")

income = st.number_input("Applicant Income (₹'000/month)", min_value=0, value=45)
credit_score = st.number_input("Credit Score", min_value=300, max_value=900, value=750)
loan_amount = st.number_input("Loan Amount (₹'000)", min_value=0, value=200)
employment_years = st.number_input("Employment Years", min_value=0, value=5)

if st.button("Predict Loan Status"):
    input_data = pd.DataFrame(
        [[income, credit_score, loan_amount, employment_years]],
        columns=['Applicant_Income', 'Credit_Score', 'Loan_Amount', 'Employment_Years']
    )
    result = model.predict(input_data)[0]
    
    if result == 'Approved':
        st.success(f"Loan Status: {result}")
    else:
        st.error(f"Loan Status: {result}")
