import streamlit as st
import pickle
import re

#page comfiguration
st.set_page_config(page_title="SMS Spam Detector", page_icon="📩", layout="cemtered")

# Load trained model and vectorizer
with open("spam_model.pkl", "rb") as file:
    model= pickle.load(file)
    
    with open("tfidf_vectorizer.pkl", "rb") as file:
        vectorizer= pickle.load(file)
        
        #Application title
        st.title("📩 SMS Spam Detection System")
        st.write("welcome! this ai-powered applicatin "
                 "detects wether an SMS message is Spam or Ham"
                 )
        st.divider()
        
        #User imput
        message = st.text_area("Enter your SMS message below:",
                               placeholder="type your SMS message here..."
                               )
        
       # prediction button
        if st.button ("check SMS", type ="primary"):
         if message.strip()== "":
           st.warning("please enter an SMS message.")
         else:
             
             #convert message into numerical features
             message_vector= vectorizer.transform([message])
             #make prediction
             prediction=model.predict(message_vector)[0]
             st.subheader(" prediction result")
             if prediction=="Spam":
                 st.error("🚨 SPAM MESSAGE DETECTED")
             else:
                 st.success("☑️ HAM:this is a legitimate message.")
                 
                 # Display confidence if supported
             if hasattr(model, "predict_proba"):
                 probabilities= model.predict_proba(message_vector[0])
                 confidence = max(probabilities)*100
                 st.write(f"prediction confidence: {confidence:.2f}%")
                 st.divider
                 st.caption("developed as an AI & Machine Learning Capstone Project.")
                 st.capstone("SMS Spam Detection using Machine Learning and NLP.")