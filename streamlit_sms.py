import streamlit as st
import joblib
import re
from pathlib import Path

# 1. Get the directory where this script is located
BASE_DIR = Path(__file__).resolve().parent

# 2. Define the paths to your model and vectorizer
model_path = BASE_DIR / "sms_spam_model.pkl"
vectorizer_path = BASE_DIR / "tfidf_vectorizer.pkl"

# 3. Use @st.cache_resource so the model loads only once (much faster for users)
@st.cache_resource
def load_models():
    # Check if files exist to give a clear error message if they are missing from GitHub
    if not model_path.exists() or not vectorizer_path.exists():
        st.error("Error: Model files not found. Please ensure 'sms_spam_model.pkl' and 'tfidf_vectorizer.pkl' are uploaded to your GitHub repository in the same folder as this script.")
        st.stop()
        
    model = joblib.load(model_path)
    vectorizer = joblib.load(vectorizer_path)
    return model, vectorizer

# Load the models
model, vectorizer = load_models()

# 4. Page Configuration
st.set_page_config(page_title="SMS Spam Detector", page_icon="🛡️", layout="centered")

# 5. Application Title
st.title("🛡️ SMS Spam Detection System")
st.write("Welcome! This AI-powered application will help you determine if a text message is spam or legitimate (ham).")

# 6. User Input Area
user_input = st.text_area("Enter the SMS message here:", height=150)

# 7. Prediction Logic
if st.button("Check Message"):
    if user_input.strip() == "":
        st.warning("Please enter a message to analyze.")
    else:
        # Transform the input text using the loaded vectorizer
        # Note: We wrap user_input in a list because the vectorizer expects an iterable
        transformed_input = vectorizer.transform([user_input])
        
        # Make the prediction
        prediction = model.predict(transformed_input)[0]
        
        # Display the result
        # Note: Assuming 1 is spam and 0 is ham. Change this logic if your model is different.
        if prediction == 1 or str(prediction).lower() == 'spam':
            st.error("🚨 **Warning:** This message is likely **SPAM**.")
        else:
            st.success("✅ **Safe:** This message appears to be **Legitimate (Ham)**.")

# Optional: Add some basic info at the bottom
st.markdown("---")
st.caption("Powered by Streamlit and Scikit-Learn.")
