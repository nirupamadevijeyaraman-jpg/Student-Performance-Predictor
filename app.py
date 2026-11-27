import streamlit as st
import pandas as pd
from model import train_model

st.set_page_config(page_title="Student Performance Predictor", page_icon="🎓", layout="centered")
st.title("🎓 Student Performance Predictor")
st.write("Estimate a student's performance category using study habits and attendance.")

model, accuracy = train_model()
st.caption(f"Demo model validation accuracy: {accuracy:.0%}")

with st.form("prediction_form"):
    study_hours = st.slider("Daily study hours", 0.0, 12.0, 4.0, 0.5)
    attendance = st.slider("Attendance (%)", 0, 100, 80)
    sleep = st.slider("Sleep hours per day", 0.0, 12.0, 7.0, 0.5)
    assignments = st.slider("Assignments completed (%)", 0, 100, 75)
    previous_score = st.slider("Previous exam score (%)", 0, 100, 65)
    submitted = st.form_submit_button("Predict performance")

if submitted:
    row = pd.DataFrame([{
        "study_hours": study_hours,
        "attendance": attendance,
        "sleep_hours": sleep,
        "assignment_completion": assignments,
        "previous_score": previous_score
    }])
    prediction = model.predict(row)[0]
    probabilities = model.predict_proba(row)[0]
    st.subheader(f"Predicted category: {prediction}")
    st.progress(float(max(probabilities)))
    st.write(f"Model confidence: {max(probabilities):.0%}")
    st.info("This is an educational demo, not a reliable measure of a student's ability.")
