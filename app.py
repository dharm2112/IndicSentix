import streamlit as st
import torch
import re
import os
from transformers import AutoTokenizer, AutoModelForSequenceClassification

st.set_page_config(page_title="Indic Language Sentiment Analysis", layout="centered")

MODEL_DIR = "saved_models/indicbert"
LABEL_MAP = {0: "Negative", 1: "Positive"}
MAX_LENGTH = 64

# Load IndicBERT Model and Tokenizer
@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_DIR):
        return None, None
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
    model.eval()
    # Load on CPU for inference to save GPU memory for training/other processes
    device = torch.device("cpu")
    model.to(device)
    return tokenizer, model

tokenizer, model = load_model()

if model is None:
    st.error(
        f"❌ IndicBERT model not found at `{MODEL_DIR}/`.\n\n"
        "Please run `python train_indicbert.py` first to train and save the model."
    )
    st.stop()

device = next(model.parameters()).device

# Text Cleaning Function
def clean_text(text):
    # Keep punctuation and normalize whitespace as IndicBERT tokenizer handles punctuation
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def predict_sentiment(text):
    inputs = tokenizer(
        text,
        return_tensors="pt",
        padding="max_length",
        truncation=True,
        max_length=MAX_LENGTH
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        outputs = model(**inputs)
    logits = outputs.logits
    probs = torch.softmax(logits, dim=-1)[0].cpu().tolist()
    pred_id = int(torch.argmax(logits, dim=-1).item())
    return LABEL_MAP[pred_id], probs

# -----------------------------------------------
# Streamlit UI
# -----------------------------------------------
st.title("🌐 Indic Language Sentiment Analysis")
st.markdown("Powered by **IndicBERT** (`ai4bharat/IndicBERTv2-MLM-only`) — fine-tuned for Indic sentiment classification.")

st.divider()

languages = [
    "Assamese (as)", "Bengali (bn)", "Bodo (bd)", "Gujarati (gu)",
    "Hindi (hi)", "Kannada (kn)", "Malayalam (ml)", "Marathi (mr)",
    "Odia (or)", "Punjabi (pa)", "Tamil (ta)", "Telugu (te)", "Urdu (ur)"
]

selected_language = st.selectbox("🗣️ Select Language", languages)
user_text = st.text_area("✍️ Enter text here:", height=150, placeholder="Type a review or sentence in the selected language...")

if st.button("🔍 Predict Sentiment", use_container_width=True):
    if not user_text.strip():
        st.warning("Please enter some text to analyze.")
    else:
        # 1. Clean text
        cleaned = clean_text(user_text)
        st.subheader("🧹 Cleaned Text")
        st.info(cleaned if cleaned else "⚠️ No valid text remaining after cleaning.")

        if cleaned:
            # 2. Predict
            with st.spinner("Analyzing sentiment..."):
                sentiment, probs = predict_sentiment(cleaned)
                neg_prob, pos_prob = probs[0], probs[1]
                confidence = pos_prob if sentiment == "Positive" else neg_prob

            # 3. Display Results
            st.subheader("📊 Prediction Results")
            col1, col2 = st.columns(2)
            col1.metric("Predicted Sentiment", sentiment)
            col2.metric("Confidence (Winning Class)", f"{confidence:.2%}")

            if sentiment == "Positive":
                st.success(f"✅ The text expresses a **Positive** sentiment! (Confidence: {confidence:.2%})")
            else:
                st.error(f"❌ The text expresses a **Negative** sentiment! (Confidence: {confidence:.2%})")

            st.subheader("📈 Probability Distribution")
            
            # Draw custom Styled bars or metrics for probabilities
            col_pos, col_neg = st.columns(2)
            with col_pos:
                st.metric("Positive Sentiment", f"{pos_prob:.2%}")
                st.progress(pos_prob)
            with col_neg:
                st.metric("Negative Sentiment", f"{neg_prob:.2%}")
                st.progress(neg_prob)
