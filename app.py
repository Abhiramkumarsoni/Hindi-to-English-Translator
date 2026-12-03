
import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# Page configuration
st.set_page_config(
    page_title="English to Hindi Translator",
    page_icon="🌐",
    layout="centered"
)

# Custom styling
st.markdown("""
<style>
    .main-title {
        text-align: center;
        font-size: 35px;
        font-weight: bold;
        color: #4F46E5;
    }
    .subtitle {
        text-align: center;
        color: gray;
        font-size: 16px;
    }
</style>
""", unsafe_allow_html=True)

# Load model only once
@st.cache_resource
def load_model():
    model_name = "Helsinki-NLP/opus-mt-en-hi"

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

    return tokenizer, model


# Application heading
st.markdown(
    '<div class="main-title">🌐 English to Hindi Translator</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Translate English sentences into Hindi using AI</div>',
    unsafe_allow_html=True
)

st.divider()

# Load model
try:
    with st.spinner("Loading translation model..."):
        tokenizer, model = load_model()

    st.success("Translation model is ready!")

except Exception as e:
    st.error(f"Model loading failed: {e}")
    st.stop()


# Input section
st.subheader("📝 Enter English Text")

english_text = st.text_area(
    "English Text",
    placeholder="Enter your English sentence here...",
    height=150
)

# Translation button
if st.button("Translate to Hindi 🚀", type="primary",
              use_container_width=True):

    if english_text.strip():

        with st.spinner("Translating your text..."):

            inputs = tokenizer(
                english_text,
                return_tensors="pt",
                truncation=True,
                max_length=512
            )

            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=100
                )

            translation = tokenizer.decode(
                outputs[0],
                skip_special_tokens=True
            )

        st.subheader("🇮🇳 Hindi Translation")

        st.text_area(
            "Translated Text",
            value=translation,
            height=150
        )

        st.success("Translation completed successfully!")

    else:
        st.warning("Please enter some English text first.")

st.divider()

st.caption("Powered by Hugging Face Transformers | Helsinki-NLP")


# streamlit run app.py

# git add .