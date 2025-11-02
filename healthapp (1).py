#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
data = {
    "Age": [25, 45, 35, 60, 29, 50, 40, 55, 33, 48],
    "BMI": [21.5, 29.0, 26.4, 31.2, 23.1, 28.8, 27.3, 32.5, 25.0, 30.1],
    "BloodPressure": [110, 145, 130, 160, 120, 150, 135, 170, 125, 155],
    "Glucose": [95, 155, 120, 180, 105, 160, 130, 190, 110, 170],
    "Disease": [0, 1, 0, 1, 0, 1, 0, 1, 0, 1]
}

df = pd.DataFrame(data)
st.title("🩺 Mental Health & Disease Prediction Prototype")
st.write("A simple decision support system that assesses mental well-being and predicts disease risk.")
page = st.sidebar.radio("Select Module:", ["Mental Health Assessment", "Disease Prediction"])
if page == "Mental Health Assessment":
    st.header("🧠 Mental Health Self-Assessment")

    st.write("Rate the following symptoms (0 = Not at all, 3 = Nearly every day):")

    q1 = st.slider("Feeling sad or hopeless", 0, 3, 0)
    q2 = st.slider("Little interest or pleasure in doing things", 0, 3, 0)
    q3 = st.slider("Feeling anxious or restless", 0, 3, 0)
    q4 = st.slider("Trouble sleeping or concentrating", 0, 3, 0)
    q5 = st.slider("Feeling tired or lacking energy", 0, 3, 0)

    total_score = q1 + q2 + q3 + q4 + q5

    st.write(f"### 🧾 Your Total Mental Health Score: {total_score}")
    if total_score <= 4:
        st.success("✅ Low Stress Level — Maintain your healthy routine.")
    elif total_score <= 8:
        st.warning("⚠️ Moderate Stress — Try relaxation or mindfulness exercises.")
    else:
        st.error("❌ High Stress Level — Consider seeking professional support.")

    st.info("Note: This is a self-assessment prototype and not a medical diagnosis.")
elif page == "Disease Prediction":
    st.header("🧬 Disease Prediction Using Random Forest")

    st.write("Enter your basic health details to predict possible disease risk:")
    age = st.number_input("Age", min_value=18, max_value=100, value=30)
    bmi = st.number_input("Body Mass Index (BMI)", min_value=10.0, max_value=50.0, value=22.0)
    bp = st.number_input("Blood Pressure (mmHg)", min_value=80, max_value=200, value=120)
    glucose = st.number_input("Glucose Level (mg/dL)", min_value=50, max_value=300, value=100)

    X = df[["Age", "BMI", "BloodPressure", "Glucose"]]
    y = df["Disease"]

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X, y)
    if st.button("Predict"):
        input_data = np.array([[age, bmi, bp, glucose]])
        prediction = model.predict(input_data)[0]
        probability = model.predict_proba(input_data)[0][1]

        if prediction == 1:
            st.error(f"❌ High Risk of Disease (Confidence: {probability*100:.1f}%)")
        else:
            st.success(f"✅ Low Risk of Disease (Confidence: {(1-probability)*100:.1f}%)")
    st.subheader("📊 BMI Distribution in Dataset")
    st.bar_chart(df["BMI"])



# In[ ]:


pip install scikit-learn



