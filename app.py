import streamlit as st
import pandas as pd
import joblib


model = joblib.load("xgb_housing_model.pkl")
feature_names = joblib.load("feature_names.pkl")


st.title("Boston Housing Price Prediction")

st.write("This app predicts the median house price using the trained XGBRegressor model.")
st.warning("Note: This model is based on the Boston Housing dataset, so it is mainly for learning purposes and not for real modern house price valuation.")

st.subheader("Example input values")

st.write("""
You can test the app using these example values:

- CRIM: 0.1
- ZN: 18.0
- INDUS: 2.31
- CHAS: 0
- NOX: 0.5
- RM: 6.5
- AGE: 65.0
- DIS: 4.0
- RAD: 1
- TAX: 300
- PTRATIO: 15.3
- LSTAT: 8.5
""")


CRIM = st.number_input("Crime rate per town (CRIM)", min_value=0.0, value=0.1)
ZN = st.number_input("Residential land zoned over 25,000 sq.ft. (ZN)", min_value=0.0, value=18.0)
INDUS = st.number_input("Non-retail business acres per town (INDUS)", min_value=0.0, value=2.31)
CHAS = st.selectbox("Bounds Charles River? (CHAS)", [0, 1])
NOX = st.number_input("Nitric oxides concentration (NOX)", min_value=0.0, value=0.5)
RM = st.number_input("Average number of rooms (RM)", min_value=0.0, value=6.5)
AGE = st.number_input("Older owner-occupied units percentage (AGE)", min_value=0.0, value=65.0)
DIS = st.number_input("Distance to employment centres (DIS)", min_value=0.0, value=4.0)
RAD = st.number_input("Accessibility to radial highways (RAD)", min_value=0, value=1)
TAX = st.number_input("Property tax rate (TAX)", min_value=0, value=300)
PTRATIO = st.number_input("Pupil-teacher ratio (PTRATIO)", min_value=0.0, value=15.3)
LSTAT = st.number_input("Lower status population percentage (LSTAT)", min_value=0.0, value=8.5)


if st.button("Predict Price"):

    if RM > 10:
        st.warning("The average number of rooms looks unusually high. Please check the RM value.")

    elif LSTAT > 100:
        st.warning("LSTAT is a percentage, so it should not be above 100.")

    elif AGE > 100:
        st.warning("AGE is a percentage, so it should not be above 100.")

    else:
        input_data = pd.DataFrame([[
            CRIM, ZN, INDUS, CHAS, NOX, RM, AGE, DIS, RAD, TAX, PTRATIO, LSTAT
        ]], columns=feature_names)

        prediction = model.predict(input_data)[0]

        st.success(f"Predicted median house price: ${prediction * 1000:,.2f}")



st.subheader("Model Information")

st.write("""
The model used in this app is XGBRegressor.

During testing, it achieved an RMSE of 2.6627, which means the model predictions were usually around 2.66 units away from the real MEDV values.

Because MEDV is measured in thousands of dollars, this is approximately $2,662.70.
""")