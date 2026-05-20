# Medical Insurance API

A FastAPI-based machine learning API for predicting medical insurance charges based on user details such as age, BMI, number of children, sex, smoking status, and region.

## Features

- FastAPI backend
- Loads a pre-trained model from `models/medical_insurance_model.pkl`
- Serves a simple homepage from `static/index.html`
- REST API endpoint for predictions
- Lightweight Python stack using Pandas, Joblib, NumPy, and scikit-learn

## Project Structure

```bash
medical-insurance-api/
├── data/
├── models/
├── notebook/
├── static/
├── app.py
├── requirements.txt
└── README.md