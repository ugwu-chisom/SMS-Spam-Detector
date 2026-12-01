
import streamlit as st
import joblib

# Page configuration
st.set_page_config(page_title="SMS Spam Detector", page_icon="📩", layout="centered")


@st.cache_resource
def load_artifacts():
    model = joblib.load("sms_spam_model.pkl")
    vectorizer = joblib.load("tfidf_vectorizer.pkl")
    return model, vectorizer


model, vectorizer = load_artifacts()

# Application title
st.title("📩 SMS Spam Detection System")
st.write("Welcome! This AI-powered application detects whether an SMS message is Spam or Ham.")
st.divider()

# User input
message = st.text_area(
    "Enter your SMS message below:",
    placeholder="Type your SMS message here...",
)

# Prediction button
if st.button("Check SMS", type="primary"):
    if message.strip() == "":
        st.warning("Please enter an SMS message.")
    else:
        # Convert message into numerical features
        message_vector = vectorizer.transform([message])

        # Make prediction
        prediction = model.predict(message_vector)[0]
        st.subheader("Prediction result")

        if str(prediction).lower() in ("spam", "1"):
            st.error("🚨 SPAM MESSAGE DETECTED")
        else:
            st.success("☑️ HAM: This is a legitimate message.")

        # Display confidence if supported
        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(message_vector)[0]
            confidence = max(probabilities) * 100
            st.write(f"Prediction confidence: {confidence:.2f}%")

        st.divider()
        st.caption("Developed as an AI & Machine Learning Capstone Project.")
