# 🎯 Exam Stress Predictor - Streamlit App
# ---------------------------------------
# Predicts a student's exam stress level using AI (Random Forest Classifier)
# Suggestions are personalized based on user input

import streamlit as st
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import random

# 🌱 Page Setup
st.set_page_config(page_title="💯 Student Stress-o-meter", page_icon="💯")
st.title("💯 Student Stress-o-meter")
st.write("Predict your exam stress level based on daily habits and get personalized tips!")

# 📊 Load or Train Model
@st.cache_data
def train_model():
    data = pd.read_csv("exam_stress_data.csv")
    X = data.drop("Stress_Level", axis=1)
    y = data["Stress_Level"]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_scaled, y)

    return model, scaler

model, scaler = train_model()

# ✏️ User Inputs
st.header("📋 Enter Your Daily Details")
sleep = st.slider("Average Sleep Hours", 0, 10, 7)
study = st.slider("Average Study Hours", 0, 12, 4)
mood = st.slider("Mood Rating (1 = Anxious, 5 = Calm)", 1, 5, 3)
days_left = st.slider("Days Left for Exam", 0, 30, 5)
caffeine = st.slider("Caffeine Intake (cups per day)", 0, 5, 1)
physical = st.slider("Physical Activity (minutes per day)", 0, 120, 45)
social = st.slider("Social Interaction Level (1–5)", 1, 5, 3)
screen = st.slider("Screen Time (non-study hours)", 0, 8, 3)
diet = st.slider("Diet Quality (1 = Poor, 5 = Healthy)", 1, 5, 4)
study_quality = st.slider("Study Quality (1–5)", 1, 5, 4)

# 📦 Prepare Input
input_data = [[sleep, study, mood, days_left, caffeine,
               physical, social, screen, diet, study_quality]]
scaled_input = scaler.transform(input_data)

# Feature names for tailored suggestions
feature_names = ["sleep_hours", "study_hours", "mood", "days_left", "caffeine",
                 "physical_activity", "social_interaction", "screen_time", "diet", "study_quality"]

# 🧮 Prediction & Personalized Suggestions
if st.button("Predict Stress Level"):
    prediction = model.predict(scaled_input)[0]

    st.subheader("🧩 Predicted Stress Level:")
    if prediction == "High":
        st.error("😟 High Stress — Let's identify what might be causing it:")
    elif prediction == "Medium":
        st.warning("😐 Medium Stress — A few areas might need attention:")
    elif prediction == "Low":
        st.success("😄 Low Stress — You’re doing well! Small tweaks can help even more.")

    # 💡 Tailored Suggestions Based on Input
    user_input = dict(zip(feature_names, [sleep, study, mood, days_left, caffeine,
                                          physical, social, screen, diet, study_quality]))

    suggestions = []

    if user_input["sleep_hours"] < 6:
        suggestions.append("⏰ Consider maintaining consistent sleep hours (6–8 hours).")
    if user_input["study_hours"] > 8 and user_input["days_left"] < 7:
        suggestions.append("📚 Break study sessions into smaller chunks and take short breaks.")
    if user_input["mood"] <= 2:
        suggestions.append("🧘 Practice mindfulness or deep-breathing exercises to improve mood.")
    if user_input["caffeine"] > 3:
        suggestions.append("☕ Reduce caffeine intake in the evening to avoid sleep disruption.")
    if user_input["physical_activity"] < 30:
        suggestions.append("🏃 Include some physical activity daily to reduce stress.")
    if user_input["social_interaction"] <= 2:
        suggestions.append("🤝 Connect with friends/family to boost your mood.")
    if user_input["screen_time"] > 3:
        suggestions.append("📵 Limit non-study screen time to relax your mind.")
    if user_input["diet"] <= 2:
        suggestions.append("🥗 Eat balanced meals to maintain energy and focus.")
    if user_input["study_quality"] <= 2:
        suggestions.append("📝 Focus on effective study strategies rather than just hours studied.")

    # Display suggestions
    if suggestions:
        st.info("💡 Personalized Tips:")
        for tip in suggestions:
            st.write(tip)
    else:
        st.info("✅ Your habits look good! Keep maintaining them.")

# 🧾 Footer
st.write("---")
st.caption("Created by: Manasi Sivakumar | Ria Jadu | Ritisha Agarwala | Saianshee Mishra | Tashmeet Kaur | 12-K DPSBE")
