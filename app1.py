import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

@st.cache_resource
def load_model():
   data = {
    'Applicant': ['A1', 'A2', 'A3', 'A4', 'A5', 'A6', 'A7', 'A8', 'A9', 'A10', 'A11', 'A12', 'A13', 'A14', 'A15', 'A16'],
    'Applicant_Income':[45,25,60,30,75,35,55,28,80,40,65,32,70,48,27,58],
    'Credit_Score':[750,580,780,620,810,590,720,560,830,650,790,610,800,690,570,760],
    'Loan_Amount':[200,300,250,350,300,250,200,400,350,300,250,280,320,220,360,280],
    'Employment_Years':[5,2,8,3,10,1,6,2,12,4,9,2,11,5,1,7],
    'Loan_Status': ['Approved', 'Rejected', 'Approved', 'Rejected', 'Approved', 'Rejected', 'Approved', 'Rejected',
                    'Approved', 'Rejected', 'Approved', 'Rejected', 'Approved', 'Approved', 'Rejected', 'Approved']
}
    df = pd.DataFrame(data)
    X = df[['Applicant_Income', 'Credit_Score', 'Loan_Amount', 'Employment_Years']]
    y = df['Loan_Status']
    
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X, y)
    return model

model = load_model()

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
