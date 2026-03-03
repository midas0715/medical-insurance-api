import joblib
import pandas as pd

model = joblib.load("../models/medical_insurance_model.pkl")

def predict_insurance(data_dict):
    df = pd.DataFrame([data_dict])
    prediction = model.predict(df)[0]
    return prediction