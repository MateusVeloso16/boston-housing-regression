import pandas as pd
import joblib


model = joblib.load("xgb_housing_model.pkl")
feature_names = joblib.load("feature_names.pkl")


def predict_house_price(input_data):
    input_df = pd.DataFrame([input_data], columns=feature_names)
    prediction = model.predict(input_df)
    return prediction[0]


new_house = [
    0.1,    # CRIM
    18.0,   # ZN
    2.31,   # INDUS
    0,      # CHAS
    0.5,    # NOX
    6.5,    # RM
    65.0,   # AGE
    4.0,    # DIS
    1,      # RAD
    300,    # TAX
    15.3,   # PTRATIO
    8.5     # LSTAT
]

predicted_price = predict_house_price(new_house)

print("Predicted house price:", predicted_price)

