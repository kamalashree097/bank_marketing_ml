import streamlit as st
import pickle
import numpy as np

# Load Model
model = pickle.load(open("bank_model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

st.set_page_config(
    page_title="Bank Marketing Prediction",
    page_icon="🏦",
    layout="centered"
)

st.title("🏦 Bank Marketing Prediction")
st.write("Predict whether a customer will subscribe to a term deposit.")

st.markdown("---")

# Numerical Inputs
age = st.number_input("Age", 18, 100, 30)
balance = st.number_input("Balance", -5000, 100000, 1000)
day = st.number_input("Last Contact Day", 1, 31, 15)
duration = st.number_input("Call Duration (seconds)", 0, 5000, 300)
campaign = st.number_input("Campaign Contacts", 1, 50, 2)
pdays = st.number_input("Days Since Previous Contact", -1, 1000, -1)
previous = st.number_input("Previous Contacts", 0, 50, 0)

# Categorical Inputs
job = st.selectbox("Job",
[
'admin.',
'blue-collar',
'entrepreneur',
'housemaid',
'management',
'retired',
'self-employed',
'services',
'student',
'technician',
'unemployed',
'unknown'
])

marital = st.selectbox("Marital Status",
[
'divorced',
'married',
'single'
])

education = st.selectbox("Education",
[
'primary',
'secondary',
'tertiary',
'unknown'
])

default = st.selectbox("Credit in Default",
[
'no',
'yes'
])

housing = st.selectbox("Housing Loan",
[
'no',
'yes'
])

loan = st.selectbox("Personal Loan",
[
'no',
'yes'
])

contact = st.selectbox("Contact Type",
[
'cellular',
'telephone',
'unknown'
])

month = st.selectbox("Month",
[
'jan','feb','mar','apr','may','jun',
'jul','aug','sep','oct','nov','dec'
])

poutcome = st.selectbox("Previous Campaign Outcome",
[
'failure',
'other',
'success',
'unknown'
])

# -------------------------
# Manual Encoding
# -------------------------

job_dict = {
'admin.':0,
'blue-collar':1,
'entrepreneur':2,
'housemaid':3,
'management':4,
'retired':5,
'self-employed':6,
'services':7,
'student':8,
'technician':9,
'unemployed':10,
'unknown':11
}

marital_dict = {
'divorced':0,
'married':1,
'single':2
}

education_dict = {
'primary':0,
'secondary':1,
'tertiary':2,
'unknown':3
}

binary = {
'no':0,
'yes':1
}

contact_dict = {
'cellular':0,
'telephone':1,
'unknown':2
}

month_dict = {
'jan':0,
'feb':1,
'mar':2,
'apr':3,
'may':4,
'jun':5,
'jul':6,
'aug':7,
'sep':8,
'oct':9,
'nov':10,
'dec':11
}

poutcome_dict = {
'failure':0,
'other':1,
'success':2,
'unknown':3
}

if st.button("Predict"):

    sample = np.array([[
        age,
        job_dict[job],
        marital_dict[marital],
        education_dict[education],
        binary[default],
        balance,
        binary[housing],
        binary[loan],
        contact_dict[contact],
        day,
        month_dict[month],
        duration,
        campaign,
        pdays,
        previous,
        poutcome_dict[poutcome]
    ]])

    sample = scaler.transform(sample)

    prediction = model.predict(sample)[0]
    probability = model.predict_proba(sample)[0][1]

    st.markdown("---")

    if prediction == 1:
        st.success("✅ Customer is likely to Subscribe.")
    else:
        st.error("❌ Customer is NOT likely to Subscribe.")

    st.write(f"Prediction Probability : **{probability*100:.2f}%**")