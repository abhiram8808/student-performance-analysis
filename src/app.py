
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path
if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []

# Locate project folders
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"

# Load trained model and feature columns
model = joblib.load(MODEL_DIR / "student_grade_model.pkl")
feature_columns = joblib.load(MODEL_DIR / "feature_columns.pkl")

# Page configuration
st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="🎓",
    layout="wide"
)
st.markdown("""
<style>
    .main {
        background-color: #f5f7fb;
    }

    h1 {
        color: #17365D;
        font-weight: 700;
    }

    h2, h3 {
        color: #24476b;
    }

    div[data-testid="stMetric"] {
        background-color: white;
        border: 1px solid #e0e6ef;
        padding: 18px;
        border-radius: 12px;
    }

    div.stButton > button,
    div.stFormSubmitButton > button {
        border-radius: 8px;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)

st.title("🎓 Student Performance Predictor")
metrics = joblib.load(MODEL_DIR / "model_metrics.pkl")

st.header("Model Performance Dashboard")

col1, col2, col3, col4 = st.columns(4)

col1.metric("MAE", f"{metrics['MAE']:.2f}")
col2.metric("MSE", f"{metrics['MSE']:.2f}")
col3.metric("RMSE", f"{metrics['RMSE']:.2f}")
col4.metric("R2 Score", f"{metrics['R2 Score']:.2%}")

st.caption("Metrics shown are from the Linear Regression baseline model.")
st.write(
    "Predict student final examination grades using "
    "Machine Learning."
)

st.info(
    "Enter student information below. Previous grades G1 and G2 "
    "are used to predict the final grade G3."
)

# Input form
with st.form("student_form"):

    st.header("1. Personal Information")

    col1, col2, col3 = st.columns(3)

    with col1:
        school = st.selectbox("School", ["GP", "MS"])
        sex = st.selectbox("Sex", ["F", "M"])
        age = st.number_input("Age", 15, 22, 17)

    with col2:
        address = st.selectbox("Address", ["U", "R"])
        famsize = st.selectbox("Family Size", ["LE3", "GT3"])
        Pstatus = st.selectbox("Parent Status", ["T", "A"])

    with col3:
        guardian = st.selectbox(
            "Guardian", ["mother", "father", "other"]
        )
        reason = st.selectbox(
            "Reason for School",
            ["home", "reputation", "course", "other"]
        )

    st.header("2. Family Information")

    col1, col2 = st.columns(2)

    with col1:
        Medu = st.selectbox("Mother's Education", [0, 1, 2, 3, 4])
        Fedu = st.selectbox("Father's Education", [0, 1, 2, 3, 4])
        Mjob = st.selectbox(
            "Mother's Job",
            ["teacher", "health", "services", "at_home", "other"]
        )
        Fjob = st.selectbox(
            "Father's Job",
            ["teacher", "health", "services", "at_home", "other"]
        )

    with col2:
        famrel = st.slider("Family Relationship Quality", 1, 5, 4)
        schoolsup = st.selectbox("School Support", ["yes", "no"])
        famsup = st.selectbox("Family Support", ["yes", "no"])
        paid = st.selectbox("Extra Paid Classes", ["yes", "no"])

    st.header("3. Study and Lifestyle")

    col1, col2 = st.columns(2)

    with col1:
        traveltime = st.selectbox("Travel Time", [1, 2, 3, 4])
        studytime = st.selectbox("Weekly Study Time", [1, 2, 3, 4])
        failures = st.selectbox("Past Class Failures", [0, 1, 2, 3])
        activities = st.selectbox("Extra Activities", ["yes", "no"])
        nursery = st.selectbox("Attended Nursery School", ["yes", "no"])
        higher = st.selectbox("Wants Higher Education", ["yes", "no"])

    with col2:
        internet = st.selectbox("Internet Access", ["yes", "no"])
        romantic = st.selectbox("In a Romantic Relationship", ["yes", "no"])
        freetime = st.slider("Free Time", 1, 5, 3)
        goout = st.slider("Going Out Frequency", 1, 5, 3)
        Dalc = st.slider("Workday Alcohol Consumption", 1, 5, 1)
        Walc = st.slider("Weekend Alcohol Consumption", 1, 5, 1)
        health = st.slider("Current Health", 1, 5, 3)

    st.header("4. Academic Information")

    col1, col2, col3 = st.columns(3)

    with col1:
        absences = st.number_input(
            "Number of Absences", 0, 100, 0
        )

    with col2:
        G1 = st.number_input(
            "First Period Grade (G1)", 0, 20, 10
        )

    with col3:
        G2 = st.number_input(
            "Second Period Grade (G2)", 0, 20, 10
        )

    submitted = st.form_submit_button(
        "Predict Final Grade 🎯",
        use_container_width=True
    )

# Make prediction
if submitted:

    student_data = {
        "school": school,
        "sex": sex,
        "age": age,
        "address": address,
        "famsize": famsize,
        "Pstatus": Pstatus,
        "Medu": Medu,
        "Fedu": Fedu,
        "Mjob": Mjob,
        "Fjob": Fjob,
        "reason": reason,
        "guardian": guardian,
        "traveltime": traveltime,
        "studytime": studytime,
        "failures": failures,
        "schoolsup": schoolsup,
        "famsup": famsup,
        "paid": paid,
        "activities": activities,
        "nursery": nursery,
        "higher": higher,
        "internet": internet,
        "romantic": romantic,
        "famrel": famrel,
        "freetime": freetime,
        "goout": goout,
        "Dalc": Dalc,
        "Walc": Walc,
        "health": health,
        "absences": absences,
        "G1": G1,
        "G2": G2
    }

    input_df = pd.DataFrame([student_data])

    categorical_columns = input_df.select_dtypes(
        include=["object", "str"]
    ).columns.tolist()

    encoded_input = pd.get_dummies(
        input_df,
        columns=categorical_columns,
        drop_first=True,
        dtype=int
    )

    # Match training feature names and order
    encoded_input = encoded_input.reindex(
        columns=feature_columns,
        fill_value=0
    )

    prediction = model.predict(encoded_input)[0]

    prediction = max(0, min(20, prediction))
    st.session_state.prediction_history.append({
    "Predicted Grade": round(float(prediction), 2),
    "G1": G1,
    "G2": G2,
    "Absences": absences
})

    st.success("Prediction completed!")

    st.metric(
        "Predicted Final Grade",
        f"{prediction:.2f} / 20"
    )

    if prediction >= 15:
        st.balloons()
        st.write("Excellent predicted performance!")
    elif prediction >= 10:
        st.write("Good predicted performance.")
    else:
        st.write("There may be room for academic improvement.")

st.divider()

st.caption(
    "Student Performance Analysis | Machine Learning Project"
)
st.divider()

st.header("Prediction History")

if st.session_state.prediction_history:
    history_df = pd.DataFrame(st.session_state.prediction_history)
    st.dataframe(history_df, use_container_width=True)

    if st.button("Clear Prediction History"):
        st.session_state.prediction_history = []
        st.rerun()
else:
    st.info("No predictions made yet.")