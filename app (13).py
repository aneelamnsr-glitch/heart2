import streamlit as st
import joblib
import numpy as np

# Load the NEW model and scaler
model = joblib.load("heart_model.pkl")
scaler = joblib.load("heart_scaler.pkl")

st.title("❤️ Heart Disease Prediction")

# Collect 13 inputs
age = st.number_input("Age", 1, 120, 50)
sex = st.selectbox("Sex (1=M, 0=F)", [1, 0])
cp = st.slider("Chest Pain Type (0-3)", 0, 3, 0)
trestbps = st.number_input("Resting BP", 50, 200, 120)
chol = st.number_input("Cholesterol", 100, 500, 200)
fbs = st.selectbox("Fasting Blood Sugar > 120 (1=True, 0=False)", [0, 1])
restecg = st.slider("Resting ECG (0-2)", 0, 2, 0)
thalach = st.number_input("Max Heart Rate", 50, 220, 150)
exang = st.selectbox("Exercise Angina (1=Yes, 0=No)", [0, 1])
oldpeak = st.number_input("Oldpeak", 0.0, 10.0, 1.0)
slope = st.slider("Slope (0-2)", 0, 2, 1)
ca = st.slider("Major Vessels (0-4)", 0, 4, 0)
thal = st.slider("Thal (0-3)", 0, 3, 1)

if st.button("Predict"):
    # Create array with exactly 13 features
    features = np.array([[age, sex, cp, trestbps, chol, fbs, restecg,
                          thalach, exang, oldpeak, slope, ca, thal]])

    # Scale and Predict
    features_scaled = scaler.transform(features)
    prediction = model.predict(features_scaled)

    if prediction[0] >= 0.5:
        st.error(f"High Risk ({prediction[0]:.2f})")
    else:
        st.success(f"Low Risk ({prediction[0]:.2f})")
