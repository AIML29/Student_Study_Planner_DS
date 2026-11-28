import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# Page settings
st.set_page_config(
    page_title="Student Study Planner",
    page_icon="📚",
    layout="wide"
)

st.title("📚 Student Study Planner")
st.write(
    "Analyze study habits, predict exam scores, "
    "and get personalized study suggestions."
)

# Load trained model
MODEL_PATH = (
    Path(__file__).parent
    / "data"
    / "processed"
    / "best_student_score_model.joblib"
)

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

if not MODEL_PATH.exists():
    st.error("Trained model file not found. Please check the model path.")
    st.stop()

model = load_model()

st.subheader("Enter Student Details")

# Academic habits
st.markdown("### 📖 Academic Habits")

col1, col2 = st.columns(2)

with col1:
    hours = st.number_input(
        "Hours Studied", min_value=1, max_value=44, value=20
    )
    attendance = st.number_input(
        "Attendance", min_value=60, max_value=100, value=80
    )
    previous_scores = st.number_input(
        "Previous Scores", min_value=50, max_value=100, value=75
    )

with col2:
    tutoring = st.number_input(
        "Tutoring Sessions", min_value=0, max_value=8, value=1
    )
    sleep = st.number_input(
        "Sleep Hours", min_value=4, max_value=10, value=7
    )
    activity = st.number_input(
        "Physical Activity", min_value=0, max_value=6, value=3
    )

# Personal and learning factors
st.markdown("### 👨‍🎓 Personal & Learning Factors")

col3, col4 = st.columns(2)

with col3:
    parental_involvement = st.selectbox(
        "Parental Involvement", ["Low", "Medium", "High"]
    )
    resources = st.selectbox(
        "Access to Resources", ["Low", "Medium", "High"]
    )
    extracurricular = st.selectbox(
        "Extracurricular Activities", ["Yes", "No"]
    )
    motivation = st.selectbox(
        "Motivation Level", ["Low", "Medium", "High"]
    )
    internet = st.selectbox(
        "Internet Access", ["Yes", "No"]
    )
    family_income = st.selectbox(
        "Family Income", ["Low", "Medium", "High"]
    )
    teacher_quality = st.selectbox(
        "Teacher Quality", ["Low", "Medium", "High"]
    )

with col4:
    school_type = st.selectbox(
        "School Type", ["Public", "Private"]
    )
    peer_influence = st.selectbox(
        "Peer Influence", ["Positive", "Neutral", "Negative"]
    )
    learning_disabilities = st.selectbox(
        "Learning Disabilities", ["Yes", "No"]
    )
    education = st.selectbox(
        "Parental Education Level",
        ["High School", "College", "Postgraduate"]
    )
    distance = st.selectbox(
        "Distance from Home", ["Near", "Moderate", "Far"]
    )
    gender = st.selectbox(
        "Gender", ["Male", "Female"]
    )

# Prediction
if st.button("Predict Exam Score", type="primary"):

    student_data = pd.DataFrame([{
        "Hours_Studied": hours,
        "Attendance": attendance,
        "Parental_Involvement": parental_involvement,
        "Access_to_Resources": resources,
        "Extracurricular_Activities": extracurricular,
        "Sleep_Hours": sleep,
        "Previous_Scores": previous_scores,
        "Motivation_Level": motivation,
        "Internet_Access": internet,
        "Tutoring_Sessions": tutoring,
        "Family_Income": family_income,
        "Teacher_Quality": teacher_quality,
        "School_Type": school_type,
        "Peer_Influence": peer_influence,
        "Physical_Activity": activity,
        "Learning_Disabilities": learning_disabilities,
        "Parental_Education_Level": education,
        "Distance_from_Home": distance,
        "Gender": gender
    }])

    prediction = model.predict(student_data)[0]

    st.success("Prediction Completed!")
    st.metric("Predicted Exam Score", f"{prediction:.2f}")

    # Personalized suggestions
    st.subheader("💡 Study Suggestions")

    suggestions = []

    if attendance < 75:
        suggestions.append("Try to improve your class attendance.")

    if hours < 15:
        suggestions.append(
            "Consider adding a consistent study session to your routine."
        )

    if sleep < 6:
        suggestions.append(
            "Try to maintain a regular sleep schedule."
        )

    if tutoring == 0:
        suggestions.append(
            "If a topic is difficult, consider asking a teacher or peer for help."
        )

    if motivation == "Low":
        suggestions.append(
            "Set small daily study goals to help maintain motivation."
        )

    if not suggestions:
        suggestions.append(
            "Continue maintaining your current study habits and review your progress regularly."
        )

    for suggestion in suggestions:
        st.write("✅", suggestion)

    st.caption(
        "Note: Predictions are estimates from a machine learning model. "
        "Suggestions are general guidance, not guaranteed outcomes."
    )
