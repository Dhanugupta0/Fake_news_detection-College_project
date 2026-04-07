import streamlit as st
import joblib

# Load model
model = joblib.load("svm_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")

st.title("📰 Fake News Detection App")

st.write("Enter a news statement to check if it's Fake or Real")

# Input box
user_input = st.text_area("Enter news text:")

if st.button("Predict"):
    if user_input.strip() == "":
        st.warning("Please enter some text")
    else:
        # Transform input
        input_vec = vectorizer.transform([user_input])
        
        # Predict
        prediction = model.predict(input_vec)[0]

        # Output
        if prediction == 0:
            st.error("❌ Fake News")
        else:
            st.success("✅ Real News")