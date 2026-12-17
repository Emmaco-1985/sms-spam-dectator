

import streamlit as st
import pickle
import re
import string

# Page configuration
st.set_page_config(
    page_title="SMS Spam Detector",
    layout="wide"
)

# Load saved model
@st.cache_resource
    def load_model():
    with open("spam_model.pkl", "rb") as file:
        model = pickle.load(file)

    with open("tfidf_vectorizer.pkl", "rb") as file:
        vectorizer = pickle.load(file)

    return model, vectorizer


    model, vectorizer = load_model()

# Clean message
def clean_text(text):
    text = text.lower()
    text = text.translate(
        str.maketrans("", "", string.punctuation)
    )
    text = re.sub(r"\s+", " ", text)
    return text.strip()


# Application title
st.title("SMS Spam Detection System")

st.write(
    "This application uses Machine Learning "
    "to identify spam and legitimate SMS messages."
)

st.divider()

# User input
st.subheader("Enter your SMS message")

message = st.text_area(
    "Type or paste your SMS here:",
    height=150,
    placeholder="Enter your message..."
)

# Prediction button
if st.button("Check Message", type="primary"):

    if not message.strip():
        st.warning("Please enter an SMS message.")

    else:
        cleaned_message = clean_text(message)

        # Convert message into numerical features
        message_vector = vectorizer.transform(
            [cleaned_message]
        )

        # Predict message
        prediction = model.predict(message_vector)[0]

        # Get prediction probability
        probabilities = model.predict_proba(message_vector)[0]

        spam_probability = probabilities[
            list(model.classes_).index(1)
        ]

        confidence = max(probabilities) * 100

        st.divider()

        if prediction == 1:
            st.error("SPAM MESSAGE DETECTED!")
        else:
            st.success("THIS IS NOT SPAM.")

        st.metric(
            "Prediction Confidence",
            f"{confidence:.2f}%"
        )

        st.metric(
            "Spam Probability",
            f"{spam_probability * 100:.2f}%"
        )

        st.progress(float(spam_probability))

        st.caption(
            "The confidence score represents the model's "
            "estimated probability for its predicted class."
        )

# Footer
st.divider()

st.caption(
    "AI & Machine Learning Capstone Project | "
    "SMS Spam Detection using NLP"
)
