import streamlit as st
import torch
import re
import os
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# Set up page configurations
st.set_page_config(
    page_title="Indic Language Sentiment Analysis", 
    page_icon="🌐",
    layout="centered"
)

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
        "Please run `python src/train_indicbert.py` first to train and save the model."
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
# Custom Premium Styling (CSS injection)
# -----------------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&family=Inter:wght@300;400;500;600&display=swap');

/* Apply modern typography globally */
html, body, [class*="css"], [class*="st-"] {
    font-family: 'Outfit', 'Inter', sans-serif;
}

/* Gradient Title */
.main-title {
    font-size: 2.8rem;
    font-weight: 700;
    background: linear-gradient(135deg, #3b82f6 0%, #8b5cf6 50%, #ec4899 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    text-align: center;
    margin-bottom: 0px;
    padding-top: 10px;
}

.subtitle {
    font-size: 1.1rem;
    text-align: center;
    color: #8a8d9b;
    margin-bottom: 25px;
    font-weight: 400;
}

/* Glassmorphism panels */
.premium-card {
    background: rgba(255, 255, 255, 0.02);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 12px;
    padding: 20px;
    margin-bottom: 25px;
    box-shadow: 0 4px 30px rgba(0, 0, 0, 0.1);
    backdrop-filter: blur(5px);
    -webkit-backdrop-filter: blur(5px);
}

.result-card {
    padding: 22px;
    border-radius: 12px;
    margin-top: 15px;
    margin-bottom: 25px;
}

.positive-card {
    background: rgba(16, 185, 129, 0.06);
    border: 1px solid rgba(16, 185, 129, 0.3);
    border-left: 6px solid #10b981;
}

.negative-card {
    background: rgba(239, 68, 68, 0.06);
    border: 1px solid rgba(239, 68, 68, 0.3);
    border-left: 6px solid #ef4444;
}

/* Button style modifications */
div.stButton > button {
    background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 100%);
    color: white !important;
    font-weight: 600;
    border: none;
    border-radius: 8px;
    padding: 10px 20px;
    font-size: 1rem;
    transition: all 0.3s ease;
    box-shadow: 0 4px 15px rgba(124, 58, 237, 0.3);
}

div.stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 6px 20px rgba(124, 58, 237, 0.4);
    background: linear-gradient(135deg, #4338ca 0%, #6d28d9 100%);
}

div.stButton > button:active {
    transform: translateY(1px);
}

/* Progress bar container customization */
.prog-container {
    margin-bottom: 18px;
}

.prog-label {
    display: flex;
    justify-content: space-between;
    margin-bottom: 6px;
    font-size: 0.95rem;
    font-weight: 500;
}

.prog-bg {
    background-color: rgba(255, 255, 255, 0.07);
    border-radius: 10px;
    height: 12px;
    overflow: hidden;
}

.prog-fill-pos {
    background: linear-gradient(90deg, #10b981 0%, #059669 100%);
    height: 100%;
}

.prog-fill-neg {
    background: linear-gradient(90deg, #ef4444 0%, #dc2626 100%);
    height: 100%;
}
</style>
""", unsafe_allow_html=True)

# Title Header
st.markdown('<div class="main-title">🌐 Indic Language Sentiment Analysis</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Powered by <b>IndicBERT</b> (ai4bharat/IndicBERTv2-MLM-only) — fine-tuned for Indic sentiment classification.</div>', unsafe_allow_html=True)

st.divider()

# Main Input Section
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
        
        st.markdown('<div class="premium-card">', unsafe_allow_html=True)
        st.write("🧹 **Cleaned Text:**")
        st.info(cleaned if cleaned else "⚠️ No valid text remaining after cleaning.")
        st.markdown('</div>', unsafe_allow_html=True)

        if cleaned:
            # 2. Predict
            with st.spinner("Analyzing sentiment..."):
                sentiment, probs = predict_sentiment(cleaned)
                neg_prob, pos_prob = probs[0], probs[1]
                confidence = pos_prob if sentiment == "Positive" else neg_prob

            # 3. Display Custom Premium Results Card
            card_class = "positive-card" if sentiment == "Positive" else "negative-card"
            emoji = "✅" if sentiment == "Positive" else "❌"
            
            st.markdown(f"""
            <div class="result-card {card_class}">
                <h3 style="margin-top:0; font-size: 1.5rem; font-weight:700;">{emoji} Predicted Sentiment: {sentiment}</h3>
                <p style="margin-bottom:0; font-size: 1.05rem;">The text expresses a <b>{sentiment.lower()}</b> sentiment with a confidence score of <b>{confidence:.2%}</b>.</p>
            </div>
            """, unsafe_allow_html=True)

            # Custom styled probability bars
            st.subheader("📈 Probability Distribution")
            
            # Positive Bar
            st.markdown(f"""
            <div class="prog-container">
                <div class="prog-label">
                    <span>😊 Positive Sentiment</span>
                    <span><b>{pos_prob:.2%}</b></span>
                </div>
                <div class="prog-bg">
                    <div class="prog-fill-pos" style="width: {pos_prob*100}%;"></div>
                </div>
            </div>
            """, unsafe_allow_html=True)
            
            # Negative Bar
            st.markdown(f"""
            <div class="prog-container">
                <div class="prog-label">
                    <span>😞 Negative Sentiment</span>
                    <span><b>{neg_prob:.2%}</b></span>
                </div>
                <div class="prog-bg">
                    <div class="prog-fill-neg" style="width: {neg_prob*100}%;"></div>
                </div>
            </div>
            """, unsafe_allow_html=True)
