import streamlit as st
import joblib
import numpy as np
import re

# ------------------- Load Model -------------------
try:
    model = joblib.load("sentiment_model.pkl")
    tfidf = joblib.load("tfidf_vectorizer.pkl")
except FileNotFoundError:
    st.error("❌ Model or vectorizer file not found. Please make sure both files are in the same directory.")
    st.stop()

# ------------------- Negation Handler -------------------
def handle_negation(text):
    """
    Adds a '_NEG' suffix to words following a negation term to help model capture negation.
    Example: 'not good' → 'not good_NEG'
    """
    negation_words = ["not", "no", "never", "n't", "cannot", "can't", "won't", "didn't", "doesn't", "isn't", "wasn't"]
    tokens = re.findall(r"\w+|[^\w\s]", text.lower(), re.UNICODE)
    new_tokens = []
    negate = False

    for token in tokens:
        if token in negation_words:
            negate = True
            new_tokens.append(token)
        elif negate and re.match(r"\w+", token):
            new_tokens.append(token + "_NEG")
            negate = False
        else:
            new_tokens.append(token)
    return " ".join(new_tokens)

# ------------------- Page Setup -------------------
st.set_page_config(page_title="Sentiment Analyzer", page_icon="💬", layout="centered")

# ------------------- Custom Styling -------------------
st.markdown("""
    <style>
        body {
            background: linear-gradient(135deg, #74ABE2 10%, #5563DE 100%);
            color: white;
        }
        .stApp {
            background-color: #0d1117;
            border-radius: 15px;
            padding: 2rem;
            box-shadow: 0px 0px 20px rgba(255,255,255,0.2);
        }
        .main-title {
            text-align: center;
            font-size: 3rem;
            font-weight: bold;
            color: #00FFAA;
        }
        .sub-text {
            text-align: center;
            font-size: 1.2rem;
            color: #b0b0b0;
            margin-bottom: 2rem;
        }
        textarea {
            background-color: #161B22 !important;
            color: white !important;
            border-radius: 10px !important;
        }
        .result-box {
            font-size: 1.5rem;
            text-align: center;
            padding: 1rem;
            border-radius: 10px;
            margin-top: 1.5rem;
        }
        .positive { background-color: #16a34a; }
        .negative { background-color: #dc2626; }
        .neutral { background-color: #2563eb; }
    </style>
""", unsafe_allow_html=True)

# ------------------- App Header -------------------
st.markdown('<p class="main-title">💬 Sentiment Analysis App</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-text">Analyze emotions and get confidence percentage using SVC Model (with Negation Handling)</p>', unsafe_allow_html=True)

# ------------------- Input -------------------
user_text = st.text_area("📝 Enter your text below:", height=150, placeholder="e.g., I don’t like this product...")

# ------------------- Predict Button -------------------
if st.button("🔍 Analyze Sentiment", use_container_width=True):
    if user_text.strip():
        with st.spinner("Analyzing sentiment..."):
            # Preprocess text (handle negation)
            processed_text = handle_negation(user_text)

            # Vectorize input
            vectorized = tfidf.transform([processed_text])
            prediction = model.predict(vectorized)[0]

            # ------------------- Compute Confidence -------------------
            confidence = None
            try:
                probs = model.predict_proba(vectorized)[0]
                labels = model.classes_
                prob_dict = dict(zip(labels, probs))
                confidence = round(np.max(probs) * 100, 2)
            except AttributeError:
                try:
                    decision = model.decision_function(vectorized)[0]
                    if isinstance(decision, np.ndarray):
                        decision = decision.max()
                    confidence = round(1 / (1 + np.exp(-decision)) * 100, 2)
                except Exception:
                    confidence = None

            # ------------------- Post-processing: quick negation rule -------------------
            text_lower = user_text.lower()
            if ("not " in text_lower or "n't" in text_lower) and prediction.lower() == "positive":
                prediction = "negative"

            # ------------------- Determine color and emoji -------------------
            if str(prediction).lower() == "positive":
                box_class = "positive"; emoji = "😊"
            elif str(prediction).lower() == "negative":
                box_class = "negative"; emoji = "😞"
            else:
                box_class = "neutral"; emoji = "😐"

            # ------------------- Display Result -------------------
            if confidence is not None:
                st.markdown(
                    f'<div class="result-box {box_class}">{emoji} Predicted Sentiment: <b>{prediction}</b><br>'
                    f'🎯 Sentiment Score: <b>{confidence}%</b></div>',
                    unsafe_allow_html=True
                )
            else:
                st.markdown(
                    f'<div class="result-box {box_class}">{emoji} Predicted Sentiment: <b>{prediction}</b></div>',
                    unsafe_allow_html=True
                )
    else:
        st.warning("⚠ Please enter some text to analyze.")