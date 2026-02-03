import streamlit as st
import pickle
import re
import nltk
import numpy as np
from nltk.stem import WordNetLemmatizer
from nltk.corpus import stopwords
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# =========================
# 1. Initialize NLTK
# =========================
@st.cache_resource
def load_nltk_resources():
    nltk.download('stopwords', quiet=True)
    nltk.download('wordnet', quiet=True)
    nltk.download('omw-1.4', quiet=True)

    stop_words = set(stopwords.words('english'))
    lemmatizer = WordNetLemmatizer()
    lemmatizer.lemmatize("warmup")
    return stop_words, lemmatizer

stop_words, lemmatizer = load_nltk_resources()

# =========================
# 2. Load RNN assets
# =========================
MODEL_PATH = r"E:\Project\Main\PROJECT_RNN\complaint_rnn_model.h5"
TOKENIZER_PATH = r"E:\Project\Main\PROJECT_RNN\tokenizer.pkl"
LABEL_ENCODER_PATH = r"E:\Project\Main\PROJECT_RNN\label_encoder.pkl"
@st.cache_resource
def load_models():
    model = load_model(MODEL_PATH)
    with open(TOKENIZER_PATH, "rb") as f:
        tokenizer = pickle.load(f)
    with open(LABEL_ENCODER_PATH, "rb") as f:
        label_encoder = pickle.load(f)
    return model, tokenizer, label_encoder

model, tokenizer, label_encoder = load_models()

# =========================
# 3. Text Cleaning
# =========================
def clean_input(text):
    text = str(text).lower()
    text = re.sub(r'[^a-z\s]', '', text)
    tokens = [lemmatizer.lemmatize(w) for w in text.split() if w not in stop_words]
    return " ".join(tokens)

# =========================
# 4. Streamlit UI
# =========================
st.set_page_config(page_title="Complaint Segmenter (RNN)", layout="centered")
st.title("📁 Customer Complaint Router (RNN)")
st.info("Running on **LSTM (RNN) Deep Learning Model**")

user_text = st.text_area(
    "Enter Customer Narrative:",
    height=150,
    placeholder="Type the complaint here..."
)

MAX_LEN = 100  # same value used during training

if st.button("Analyze & Route"):
    if user_text.strip() == "":
        st.warning("Please enter a complaint narrative.")
    else:
        # Step A: Clean text
        cleaned = clean_input(user_text)

        # Step B: Tokenize & Pad
        seq = tokenizer.texts_to_sequences([cleaned])
        padded_seq = pad_sequences(seq, maxlen=MAX_LEN, padding="post")

        # Step C: Predict
        probs = model.predict(padded_seq)
        pred_index = np.argmax(probs, axis=1)[0]
        prediction = label_encoder.inverse_transform([pred_index])[0]
        confidence = np.max(probs) * 100

        # Step D: Display result
        st.divider()

        if confidence > 70:
            st.success(f"### Suggested Department: **{prediction}**")
        else:
            st.warning(f"### Suggested Department: **{prediction}** (Low Confidence)")

        st.write(f"**Model Confidence:** {confidence:.2f}%")
        st.progress(int(confidence))

        with st.expander("View Backend Processing"):
            st.write(f"**Cleaned Text:** {cleaned}")
            st.write("**Model:** LSTM (RNN)")
            st.write("**Vectorization:** Tokenizer + Padding")
