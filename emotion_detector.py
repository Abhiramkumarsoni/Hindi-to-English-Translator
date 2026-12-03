
import streamlit as st
from transformers import pipeline

# Page configuration
st.set_page_config(
    page_title="Emotion Detector",
    page_icon="😊",
    layout="centered"
)

# Load model only once
@st.cache_resource
def load_model():
    return pipeline(
        "text-classification",
        model="j-hartmann/emotion-english-distilroberta-base"
    )

# Load emotion detection model
with st.spinner("Loading emotion detection model..."):
    emotion_detector = load_model()

# App heading
st.title("😊 Emotion Detection App")
st.write(
    "Enter a sentence below and let AI identify "
    "the emotion behind your words."
)

st.divider()

# User input
user_text = st.text_area(
    "Enter your sentence:",
    placeholder="Example: I am feeling really happy today!",
    height=120
)

# Emotion detection
if st.button("Detect Emotion", use_container_width=True):

    if user_text.strip():

        with st.spinner("Analyzing your emotion..."):

            result = emotion_detector(user_text)[0]

            emotion = result["label"]
            confidence = result["score"]

        # Emotion display
        st.success("Emotion detected successfully!")

        st.subheader("Detection Result")

        # Display emotion
        st.markdown(f"### 🎭 Emotion: **{emotion.upper()}**")

        # Display confidence
        st.write(f"Confidence: {confidence * 100:.2f}%")

        st.progress(confidence)

        # Additional information
        st.info(
            "This prediction is generated using a "
            "pre-trained DistilRoBERTa emotion classification model."
        )

    else:
        st.warning("Please enter a sentence first.")

st.divider()

st.caption("Built with Python, Streamlit and Hugging Face Transformers")

# streamlit run emotion_detector.py
# python -m streamlit run emotion_detector.py