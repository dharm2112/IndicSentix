"""
app.py
------
Streamlit UI for IndicSentix — Indic Sentiment Analysis.

Loads a fine-tuned IndicBERT model and runs single-sample inference.
All prediction logic is wrapped in try/except so UI never shows a raw traceback.
"""

import re
import os
import logging
import sys
from pathlib import Path

import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# Add the repository root so src imports work when Streamlit launches app/app.py
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing import is_romanized

logger = logging.getLogger(__name__)

st.set_page_config(
    page_title="IndicSentix - Indic Sentiment Analysis",
    page_icon="",
    layout="centered"
)

# ── Constants ──────────────────────────────────────────────────────────────────
MODEL_DIR      = str(PROJECT_ROOT / "models" / "indicbert")
LABEL_MAP      = {0: "Negative", 1: "Positive"}
MAX_LENGTH     = 64
EXPECTED_LABELS = 2          # model must have exactly 2 output classes
INPUT_WARN_LEN  = 1000       # characters — show truncation warning above this

# Unicode control / invisible characters (RTL marks, zero-width spaces, etc.)
_CONTROL_CHAR_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060-\u2064\ufeff]")

# ── CSS ────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* Remove default padding */
.block-container { padding-top: 2rem; padding-bottom: 2rem; }

/* Title */
.app-title {
    font-size: 2rem;
    font-weight: 700;
    color: #f1f5f9;
    margin-bottom: 4px;
}
.app-sub {
    font-size: 0.9rem;
    color: #64748b;
    margin-bottom: 2rem;
}

/* Section label */
.sec-label {
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 0.06em;
    color: #475569;
    text-transform: uppercase;
    margin-bottom: 6px;
    margin-top: 20px;
}

/* Result cards */
.result-box {
    border-radius: 10px;
    padding: 18px 22px;
    margin-top: 16px;
}
.result-positive {
    background: rgba(16, 185, 129, 0.08);
    border: 1px solid rgba(16, 185, 129, 0.35);
    border-left: 5px solid #10b981;
}
.result-negative {
    background: rgba(239, 68, 68, 0.08);
    border: 1px solid rgba(239, 68, 68, 0.3);
    border-left: 5px solid #ef4444;
}
.result-neutral {
    background: rgba(251, 191, 36, 0.06);
    border: 1px solid rgba(251, 191, 36, 0.3);
    border-left: 5px solid #f59e0b;
}
.result-label {
    font-size: 1.3rem;
    font-weight: 700;
    color: #f1f5f9;
    margin: 0 0 6px 0;
}
.result-desc {
    font-size: 0.88rem;
    color: #94a3b8;
    margin: 0;
}

/* Probability bar */
.prob-row {
    display: flex;
    align-items: center;
    gap: 12px;
    margin: 6px 0;
}
.prob-name {
    font-size: 0.83rem;
    color: #94a3b8;
    width: 68px;
    flex-shrink: 0;
}
.prob-track {
    flex: 1;
    background: rgba(255,255,255,0.07);
    border-radius: 6px;
    height: 8px;
    overflow: hidden;
}
.prob-fill-pos {
    background: #10b981;
    height: 100%;
    border-radius: 6px;
}
.prob-fill-neg {
    background: #ef4444;
    height: 100%;
    border-radius: 6px;
}
.prob-val {
    font-size: 0.83rem;
    font-weight: 600;
    color: #cbd5e1;
    width: 42px;
    text-align: right;
    flex-shrink: 0;
}

/* Analyze button */
div.stButton > button {
    background: #4f46e5;
    color: white !important;
    font-weight: 600;
    border: none;
    border-radius: 8px;
    padding: 10px 28px;
    font-size: 0.95rem;
    width: 100%;
    transition: background 0.2s;
}
div.stButton > button:hover {
    background: #4338ca;
}

/* Divider */
hr { border-color: rgba(255,255,255,0.07); margin: 1.5rem 0; }
</style>
""", unsafe_allow_html=True)


# ── Helpers ────────────────────────────────────────────────────────────────────

def clean_text(text: str) -> str:
    """Strip control chars and normalize whitespace."""
    # Guard: remove invisible Unicode control characters first
    text = _CONTROL_CHAR_RE.sub("", text)
    return re.sub(r"\s+", " ", text).strip()

# Language codes for Google Transliteration API
LANG_CODES = {
    "Hindi": "hi", "Bengali": "bn", "Tamil": "ta", "Telugu": "te",
    "Gujarati": "gu", "Marathi": "mr", "Kannada": "kn", "Malayalam": "ml",
    "Punjabi": "pa", "Urdu": "ur", "Odia": "or", "Assamese": "as"
}

def auto_transliterate(text: str, lang_name: str) -> tuple[str, bool]:
    """Transliterate text to native script if it's romanized."""
    if not is_romanized(text):
        return text, False
    
    # Extract the base language name even if it's within "Code-Mixed (...)"
    match = re.search(r'\b(Hindi|Bengali|Tamil|Telugu|Gujarati|Marathi|Kannada|Malayalam|Punjabi|Urdu|Odia|Assamese)\b', lang_name)
    base_lang = match.group(1) if match else lang_name
    
    lang_code = LANG_CODES.get(base_lang)
    
    if not lang_code:
        return text, False
        
    try:
        from google.transliteration import transliterate_word
        
        def _replace(match):
            word = match.group(0)
            try:
                res = transliterate_word(word, lang_code=lang_code)
                return res[0] if res else word
            except Exception:
                return word
                
        transliterated = re.sub(r'[a-zA-Z]+', _replace, text)
        return transliterated, True
    except ImportError:
        logger.warning("google-transliteration-api not installed.")
        return text, False
    except Exception as e:
        logger.error("Transliteration failed: %s", e)
        return text, False


# ── Model Loading ──────────────────────────────────────────────────────────────

@st.cache_resource
def load_model():
    """
    Load tokenizer and model from MODEL_DIR.

    Returns (None, None) on any failure so the caller can show a user-friendly error.
    """
    # Guard: directory must exist
    if not os.path.isdir(MODEL_DIR):
        logger.error("Model directory not found: %s", MODEL_DIR)
        return None, None

    # Guard: config.json must be present — incomplete saves produce cryptic errors
    if not os.path.isfile(os.path.join(MODEL_DIR, "config.json")):
        logger.error("config.json missing in %s — model save may be incomplete.", MODEL_DIR)
        return None, None

    try:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
        model     = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
        model.eval()
        model.to(torch.device("cpu"))

        # Guard: model must have exactly 2 output labels for binary sentiment
        if model.config.num_labels != EXPECTED_LABELS:
            logger.error(
                "Model has %d labels — expected %d.",
                model.config.num_labels, EXPECTED_LABELS,
            )
            return None, None

        return tokenizer, model

    except Exception as exc:
        # Catch any HuggingFace / PyTorch load failure (corrupt weights, missing files, etc.)
        logger.error("Failed to load model from '%s': %s", MODEL_DIR, exc)
        return None, None


tokenizer, model = load_model()

if model is None:
    st.error(
        f"**Model could not be loaded from `{MODEL_DIR}/`.**\n\n"
        "Possible reasons:\n"
        "- Directory does not exist → run `python src/train_indicbert.py` first.\n"
        "- `config.json` is missing → the previous training save may be incomplete.\n"
        "- Weight files are corrupt → delete the directory and retrain."
    )
    st.stop()

device = next(model.parameters()).device if model is not None else torch.device("cpu")


def predict(text: str):
    """
    Run sentiment inference on `text`.

    Parameters
    ----------
    text : str
        Cleaned input text.

    Returns
    -------
    (label, probs) : (str, list[float]) or (None, None) on error
        label — "Positive" or "Negative"
        probs — [neg_prob, pos_prob]
    """
    # Guard: empty text should not reach the model
    if not text:
        return None, None

    try:
        inputs = tokenizer(
            text,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=MAX_LENGTH,
        )

        # Guard: move all tensors to the model's device
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model(**inputs)

        logits = outputs.logits

        # Guard: logits must be shape [1, 2] for binary classification
        if logits.shape != torch.Size([1, EXPECTED_LABELS]):
            logger.error(
                "Unexpected logits shape: %s — expected [1, %d].",
                logits.shape, EXPECTED_LABELS,
            )
            return None, None

        probs   = torch.softmax(logits, dim=-1)[0].cpu().tolist()
        pred_id = int(torch.argmax(logits, dim=-1).item())

        # Guard: pred_id must be a valid key in LABEL_MAP
        if pred_id not in LABEL_MAP:
            logger.error("pred_id %d not in LABEL_MAP %s.", pred_id, LABEL_MAP)
            return None, None

        return LABEL_MAP[pred_id], probs

    except Exception as exc:
        logger.error("predict() failed: %s", exc)
        return None, None


# ── Demo Examples ──────────────────────────────────────────────────────────────
# Format: (label, expected, text)
# expected = "Positive" | "Negative" | "Uncertain"  — honest labels, some will fail
DEMO_EXAMPLES = {
    "Hindi": [
        ("Positive — short, clear",          "Positive",
         "यह फिल्म सच में बहुत शानदार थी। निर्देशक ने कहानी को बेहद खूबसूरती से पेश किया।"),
        ("Negative — short, clear",          "Negative",
         "यह रेस्तरां बेहद निराशाजनक था। खाना ठंडा और बेस्वाद था, सेवा बहुत धीमी थी।"),
        ("Positive — long review",           "Positive",
         "इस होटल में हमारा अनुभव वाकई अविस्मरणीय था। कमरे साफ और आरामदायक थे, स्टाफ बेहद विनम्र और मददगार था। "
         "खाना बेहतरीन था और सभी सुविधाएं उच्च स्तर की थीं। हम अगली बार भी यहीं रुकेंगे और सभी दोस्तों को सुझाएंगे।"),
        ("Negative — long complaint",        "Negative",
         "इस उत्पाद को खरीदना मेरी सबसे बड़ी गलती थी। पैकेजिंग टूटी हुई थी, प्रोडक्ट की क्वालिटी बेहद खराब थी। "
         "कस्टमर केयर ने कोई जवाब नहीं दिया। तीन हफ्ते बाद भी रिफंड नहीं मिला। किसी को भी यह नहीं खरीदना चाहिए।"),
        ("Mixed — model may be uncertain",   "Uncertain",
         "फिल्म की कहानी और संगीत तो अच्छा था लेकिन अभिनय बेहद कमजोर था। कुछ दृश्य प्रभावशाली थे पर अंत निराशाजनक।"),
    ],
    "Bengali": [
        ("Positive — clear",                 "Positive",
         "এই সিনেমাটি সত্যিই অসাধারণ ছিল। পরিচালক অত্যন্ত দক্ষতার সাথে গল্পটি উপস্থাপন করেছেন।"),
        ("Negative — clear",                 "Negative",
         "এই পণ্যটি একদম নিম্নমানের। মাত্র তিন দিনেই নষ্ট হয়ে গেছে। কেউ সাহায্য করতে রাজি হয়নি।"),
        ("Negative — long",                  "Negative",
         "এই রেস্তোরাঁয় খাবার ছিল ঠান্ডা এবং স্বাদহীন। পরিষেবা অত্যন্ত ধীর ছিল এবং কর্মীরা অভদ্র ছিল। "
         "দাম অত্যন্ত বেশি ছিল অথচ মান একেবারেই ছিল না। আমি আর কখনো এখানে আসব না।"),
        ("Mixed — model may fail",           "Uncertain",
         "খাবার ভালো ছিল কিন্তু পরিষেবা খুব খারাপ ছিল। পরিবেশটা সুন্দর হলেও দাম অনেক বেশি।"),
    ],
    "Tamil": [
        ("Positive — clear",                 "Positive",
         "இந்த திரைப்படம் மிகவும் அற்புதமாக இருந்தது. இயக்குனர் கதையை மிகவும் திறமையாக சொல்லியிருக்கிறார்."),
        ("Negative — clear",                 "Negative",
         "இந்த உணவகம் மிகவும் ஏமாற்றமளித்தது. உணவு குளிர்ச்சியாகவும் சுவையற்றதாகவும் இருந்தது."),
        ("Negative — long",                  "Negative",
         "இந்த தயாரிப்பை வாங்கியது மிகவும் தவறான முடிவு. தரம் மிகவும் மோசமாக இருந்தது, "
         "வாடிக்கையாளர் சேவை எந்த பதிலும் தரவில்லை. பணத்தை வீணடித்தது போல் உணர்கிறேன்."),
        ("Mixed — borderline",               "Uncertain",
         "படம் நடுவரை நன்றாக இருந்தது ஆனால் இறுதியில் கதை வலிமை இழந்தது. சில காட்சிகள் நல்லது."),
    ],
    "Telugu": [
        ("Positive — clear",                 "Positive",
         "ఈ సినిమా నిజంగా అద్భుతంగా ఉంది. దర్శకుడు కథను చాలా నైపుణ్యంగా చెప్పాడు."),
        ("Negative — clear",                 "Negative",
         "ఈ ఉత్పత్తి చాలా నాసిరకంగా ఉంది. కేవలం రెండు రోజుల్లోనే పాడైపోయింది. డబ్బు వృథా అయింది."),
        ("Positive — long",                  "Positive",
         "ఈ హోటల్లో మా అనుభవం చాలా అద్భుతంగా ఉంది. గదులు చాలా శుభ్రంగా మరియు సౌకర్యంగా ఉన్నాయి. "
         "సిబ్బంది చాలా మర్యాదగా మరియు సహాయకారిగా ఉన్నారు. మళ్ళీ తప్పకుండా వస్తాం."),
        ("Mixed — may fail",                 "Uncertain",
         "సినిమా కథ బాగుంది కానీ నటన పెద్దగా బాగోలేదు. సంగీతం మాత్రం చాలా బాగుంది."),
    ],
    "Gujarati": [
        ("Positive — clear",                 "Positive",
         "આ ફિલ્મ ખરેખર અદ્ભુત હતી. દિગ્દર્શકે વાર્તાને ખૂબ કુશળતાથી રજૂ કરી."),
        ("Negative — clear",                 "Negative",
         "આ રેસ્તોરાં ખૂબ નિરાશાજનક હતું. ખોરાક ઠંડો અને સ્વાદહીન હતો, સેવા ખૂબ ધીમી હતી."),
        ("Negative — long complaint",        "Negative",
         "આ ઉત્પાદન ખરીદવું ભૂલ હતી. ગુણવત્તા ઘણી ખરાબ છે, ત્રણ દિવસ પછી ખરાબ થઈ ગઈ. "
         "કસ્ટમર સર્વિસ કોઈ જવાબ નહોતો. પૈસા બરબાદ. ક્યારેય ફરી ખરીદું નહીં."),
    ],
    "Marathi": [
        ("Positive — clear",                 "Positive",
         "हा चित्रपट खरोखरच अप्रतिम होता. दिग्दर्शकाने कथा अतिशय कुशलतेने मांडली आहे."),
        ("Negative — clear",                 "Negative",
         "हे उत्पादन घेणे चुकीचे होते. दर्जा खूपच वाईट आहे, ग्राहक सेवा उत्तरच देत नाही."),
        ("Mixed — uncertain",                "Uncertain",
         "चित्रपटाची कथा चांगली होती पण अभिनय जास्त प्रभावी नव्हता. संगीत मात्र उत्तम होते."),
    ],
    "Kannada": [
        ("Positive — clear",                 "Positive",
         "ಈ ಚಲನಚಿತ್ರ ನಿಜವಾಗಿಯೂ ಅದ್ಭುತವಾಗಿದೆ. ನಿರ್ದೇಶಕರು ಕಥೆಯನ್ನು ಬಹಳ ಚಾಣಾಕ್ಷತನದಿಂದ ನಿರೂಪಿಸಿದ್ದಾರೆ."),
        ("Negative — clear",                 "Negative",
         "ಈ ಉತ್ಪನ್ನ ತುಂಬಾ ಕಳಪೆ ಗುಣಮಟ್ಟದ್ದಾಗಿದೆ. ಮೂರು ದಿನದಲ್ಲಿ ಹಾಳಾಯಿತು. ಹಣ ವ್ಯರ್ಥವಾಯಿತು."),
    ],
    "Malayalam": [
        ("Positive — clear",                 "Positive",
         "ഈ സിനിമ ശരിക്കും അദ്ഭുതകരമായിരുന്നു. സംവിധായകൻ കഥ വളരെ മനോഹരമായി അവതരിപ്പിച്ചു."),
        ("Negative — clear",                 "Negative",
         "ഈ ഉൽപ്പന്നം വളരെ മോശമായ നിലവാരമുള്ളതാണ്. മൂന്ന് ദിവസത്തിനുള്ളിൽ കേടായി. പണം നഷ്ടമായി."),
    ],
    "Punjabi": [
        ("Positive — clear",                 "Positive",
         "ਇਹ ਫ਼ਿਲਮ ਸੱਚਮੁੱਚ ਬਹੁਤ ਸ਼ਾਨਦਾਰ ਸੀ। ਨਿਰਦੇਸ਼ਕ ਨੇ ਕਹਾਣੀ ਨੂੰ ਬਹੁਤ ਖੂਬਸੂਰਤੀ ਨਾਲ ਪੇਸ਼ ਕੀਤਾ।"),
        ("Negative — clear",                 "Negative",
         "ਇਹ ਉਤਪਾਦ ਬਹੁਤ ਮਾੜੀ ਕੁਆਲਿਟੀ ਦਾ ਹੈ। ਤਿੰਨ ਦਿਨਾਂ ਵਿੱਚ ਖਰਾਬ ਹੋ ਗਿਆ। ਪੈਸਾ ਬਰਬਾਦ ਹੋਇਆ।"),
    ],
    "Urdu": [
        ("Positive — clear",                 "Positive",
         "یہ فلم واقعی شاندار تھی۔ ہدایتکار نے کہانی کو بہت خوبصورتی سے پیش کیا ہے۔"),
        ("Negative — clear",                 "Negative",
         "یہ مصنوع بالکل ناقص تھا، صرف دو دن میں خراب ہو گیا۔ کسٹمر سروس بہت بری تھی۔"),
    ],
    "Odia": [
        ("Positive — clear",                 "Positive",
         "ଏହି ଚଳଚ୍ଚିତ୍ରଟି ସତ୍ୟରେ ଅଦ୍ଭୁତ ଥିଲା। ନିର୍ଦ୍ଦେଶକ ଗଳ୍ପଟି ଅତ୍ୟନ୍ତ ଦକ୍ଷତାର ସହ ଉପସ୍ଥାପନ କରିଛନ୍ତି।"),
        ("Negative — clear",                 "Negative",
         "ଏହି ଉତ୍ପାଦ ବହୁତ ଖରାପ ଗୁଣବତ୍ତାର। ତିନି ଦିନ ପରେ ନଷ୍ଟ ହୋଇଗଲା। ଟଙ୍କା ନଷ୍ଟ ହେଲା।"),
    ],
    "Assamese": [
        ("Positive — clear",                 "Positive",
         "এই ছবিখন সঁচাকৈয়ে অসাধাৰণ আছিল। পৰিচালকে কাহিনীটো অত্যন্ত দক্ষতাৰে উপস্থাপন কৰিছে।"),
        ("Negative — clear",                 "Negative",
         "এই সামগ্ৰীটো অতি নিম্নমানৰ। মাত্ৰ তিনিদিনতে নষ্ট হৈ গ'ল। গ্ৰাহক সেৱাই কোনো উত্তৰ নিদিলে।"),
    ],
    "Code-Mixed (Gujarati)": [
        ("Positive — code-mixed",            "Positive",
         "Aa movie kharekhar amazing hati. Direction pan khub saras hatu. Sachu kahu to, evi masterpeice pahela kyarey nathi joi. Highly recommended!"),
        ("Negative — code-mixed",            "Negative",
         "Bhai aa product bilkul bakwaas chhe. Quality etli kharab chhe ke be divas ma tuti gayi. Customer service e pan koi jawab na apyo. Paise barbaad."),
    ],
    "Code-Mixed (Hindi + English)": [
        ("Positive — code-mixed",            "Positive",
         "Yaar, yeh movie bohot amazing thi! Direction was top-notch aur acting ne dil jeet liya. "
         "Sach mein, aisa masterpiece pehle kabhi nahi dekha. Highly recommended!"),
        ("Negative — code-mixed",            "Negative",
         "Bhai yeh product bilkul bakwaas hai. Quality itni kharab ki sirf 2 din mein toot gayi. "
         "Customer service ne koi response nahi diya. Total waste of money, kabhi mat khareedna."),
        ("Long mixed — may be uncertain",    "Uncertain",
         "Yaar movie ka first half bahut acha tha, story engaging thi aur characters relatable the. "
         "But second half mein direction weak ho gayi aur climax disappointing tha. "
         "Overall theek-thaak film hai, ek baar dekh sakte ho lekin masterpiece nahi hai. "
         "Soundtrack though was really good, songs are still stuck in my head."),
    ],
    "Code-Mixed (Tamil + English)": [
        ("Negative — code-mixed",            "Negative",
         "Ippo vandha product romba worst quality, delivery also late aagudhu. "
         "Customer service-um respond pannala, total waste of money."),
        ("Positive — code-mixed",            "Positive",
         "Anna, this movie was super la! Kadhai romba nalla irundhuchu and acting was brilliant. "
         "Director made a really good job, paakave theriyudhu effort. Must watch for everyone!"),
        ("Mixed — model may fail",           "Uncertain",
         "Film la story was okay okay but visuals were stunning. "
         "Nadipu slightly weak but background score was fantastic. "
         "Mixed feelings la irukken, half good half not so good."),
    ],
}

LANGUAGES = list(DEMO_EXAMPLES.keys())

# ── UI ─────────────────────────────────────────────────────────────────────────
st.markdown('<div class="app-title">Indic Sentiment Analysis</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="app-sub">Powered by IndicBERT v2 fine-tuned on ai4bharat/IndicSentiment '
    '(13 Indic languages)</div>',
    unsafe_allow_html=True,
)

st.divider()

# Step 1 — Language
st.markdown('<div class="sec-label">Step 1 — Select language</div>', unsafe_allow_html=True)
selected_lang = st.selectbox(
    "Language",
    LANGUAGES,
    label_visibility="collapsed",
)

# Step 2 — Demo example
st.markdown('<div class="sec-label">Step 2 — Pick a demo example (optional)</div>', unsafe_allow_html=True)

examples_for_lang = DEMO_EXAMPLES[selected_lang]
demo_options      = ["None (type your own)"] + [label for label, expected, text in examples_for_lang]

selected_demo = st.selectbox(
    "Demo example",
    demo_options,
    label_visibility="collapsed",
)

# Resolve demo text and expected outcome
demo_text     = ""
demo_expected = None
if selected_demo != "None (type your own)":
    for label, expected, text in examples_for_lang:
        if label == selected_demo:
            demo_text     = text
            demo_expected = expected
            break

# Show expected label hint
if demo_expected:
    if demo_expected == "Positive":
        st.caption("Expected: Positive sentiment")
    elif demo_expected == "Negative":
        st.caption("Expected: Negative sentiment")
    else:
        st.caption("Expected: Uncertain — the model may not classify this clearly")

# Step 3 — Text input
st.markdown('<div class="sec-label">Step 3 — Enter or edit text</div>', unsafe_allow_html=True)
user_text = st.text_area(
    "Text input",
    value=demo_text,
    height=140,
    placeholder="Type a sentence or review in the selected language...",
    label_visibility="collapsed",
)

# Step 4 — Analyze
st.markdown('<div class="sec-label">Step 4 — Analyze</div>', unsafe_allow_html=True)
analyze_btn = st.button("Analyze Sentiment", use_container_width=True)

# ── Prediction ─────────────────────────────────────────────────────────────────
if analyze_btn:
    # Guard: empty or whitespace-only input
    if not user_text or not user_text.strip():
        st.warning("Please enter some text before analyzing.")
    else:
        cleaned = clean_text(user_text)

        # Guard: warn user if input is very long (will be truncated by tokenizer)
        if len(user_text) > INPUT_WARN_LEN:
            st.info(
                f"Input is {len(user_text):,} characters — only the first ~{MAX_LENGTH} tokens "
                "will be used (truncated by the tokenizer)."
            )

        # Guard: clean_text may return empty string if input was all control chars
        if not cleaned:
            st.warning("Input contained only whitespace or invisible characters — please enter readable text.")
        else:
            with st.spinner("Processing text..."):
                processed_text, was_transliterated = auto_transliterate(cleaned, selected_lang)
                raw_label, probs = predict(processed_text)

            # Guard: predict() returns (None, None) on any internal error
            if raw_label is None or probs is None:
                st.error(
                    "Inference failed — an unexpected error occurred. "
                    "Check the application logs for details."
                )
            else:
                # Guard: probs must have exactly 2 elements
                if len(probs) != EXPECTED_LABELS:
                    st.error(
                        f"Model returned {len(probs)} probability values — expected {EXPECTED_LABELS}. "
                        "The model may be corrupt."
                    )
                else:
                    neg_prob, pos_prob = probs[0], probs[1]

                    # Neutral detection — gap below threshold means uncertain
                    NEUTRAL_THRESHOLD = 0.15
                    gap = abs(pos_prob - neg_prob)
                    if gap < NEUTRAL_THRESHOLD:
                        label    = "Neutral"
                        card_cls = "result-neutral"
                        desc     = (
                            f"The model is uncertain between "
                            f"Positive ({pos_prob:.1%}) and Negative ({neg_prob:.1%})."
                        )
                    elif pos_prob > neg_prob:
                        label    = "Positive"
                        card_cls = "result-positive"
                        desc     = f"Positive with {pos_prob:.1%} confidence."
                    else:
                        label    = "Negative"
                        card_cls = "result-negative"
                        desc     = f"Negative with {neg_prob:.1%} confidence."

                    # Result card
                    st.markdown(
                        f'<div class="result-box {card_cls}">'
                        f'<p class="result-label">{label}</p>'
                        f'<p class="result-desc">{desc}</p>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

                    # Probability bars
                    st.markdown("**Probability breakdown**")
                    st.markdown(
                        f"""
                        <div class="prob-row">
                            <span class="prob-name">Positive</span>
                            <div class="prob-track">
                                <div class="prob-fill-pos" style="width:{pos_prob*100:.1f}%"></div>
                            </div>
                            <span class="prob-val">{pos_prob:.1%}</span>
                        </div>
                        <div class="prob-row">
                            <span class="prob-name">Negative</span>
                            <div class="prob-track">
                                <div class="prob-fill-neg" style="width:{neg_prob*100:.1f}%"></div>
                            </div>
                            <span class="prob-val">{neg_prob:.1%}</span>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                    # Cleaned text in expander (not cluttering main view)
                    with st.expander("Cleaned input text"):
                        st.text(cleaned)
                        
                    if was_transliterated:
                        st.info(f"**Auto-Transliterated to Native Script:**\n\n{processed_text}")

                    # Show expected vs predicted for demo examples
                    if demo_expected and demo_expected != "Uncertain":
                        st.divider()
                        matched = (label == demo_expected)
                        if matched:
                            st.success(f"Model prediction matches expected label: {demo_expected}")
                        else:
                            st.error(
                                f"Prediction: {label} | Expected: {demo_expected}  "
                                f"— This is a known difficult case for the model."
                            )
