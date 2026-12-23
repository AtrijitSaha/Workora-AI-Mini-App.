from pathlib import Path
import joblib
import pandas as pd
import streamlit as st
st.title("Exam Score Estimator")
st.caption("Educational demonstration of linear regression")
st.warning("Not for grading, admissions or other high-stakes decisions. Trained on synthetic data; real-world accuracy is unknown.")
hours=st.slider("Daily study hours",1.0,10.0,5.0)
attendance=st.slider("Attendance (%)",55.0,100.0,80.0)
practice=st.slider("Practice test score",30.0,95.0,70.0)
if st.button("Predict"):
    model=joblib.load(Path(__file__).with_name("model.joblib"))
    row=pd.DataFrame([[hours,attendance,practice]],columns=["study_hours","attendance","practice_test_score"])
    score=float(model.predict(row)[0])
    st.metric("Estimated final score",f"{score:.2f} / 100")
    if not 0 <= score <= 100: st.warning("Prediction outside valid score range; do not interpret literally.")
