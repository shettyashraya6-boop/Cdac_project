import streamlit as st
import pickle
import re
import nltk
import numpy as np
from nltk.stem import WordNetLemmatizer
from nltk.corpus import stopwords

# 1. Initialize NLTK components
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

# 2. Load SVM Model & Vectorizer
model_path = r"E:\Project\Main\PROJECT_SVM\complaint_model.pkl"
vec_path = r"E:\Project\Main\PROJECT_SVM\vectorizer.pkl"

@st.cache_resource
def load_ml_models():
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    with open(vec_path, 'rb') as f:
        vectorizer = pickle.load(f)
    return model, vectorizer

model, vectorizer = load_ml_models()

# 3. Cleaning Function
def clean_input(text):
    text = str(text).lower()
    text = re.sub(r'[^a-z\s]', '', text)
    tokens = [lemmatizer.lemmatize(w) for w in text.split() if w not in stop_words]
    return ' '.join(tokens)

# 4. Streamlit UI
st.set_page_config(page_title="SVM Complaint Router", layout="centered")
st.title("⚡ AI Customer Complaint Router")
st.info("Currently running on **Support Vector Machine (SVM)**")

user_text = st.text_area(
    "Enter Customer Narrative:",
    height=150,
    placeholder="Type the complaint here..."
)

if st.button("Analyze & Route"):
    if user_text.strip() == "":
        st.warning("Please enter a complaint narrative.")
    else:
        # Step A: Cleaning
        cleaned = clean_input(user_text)

        # Step B: Vectorization
        vec_text = vectorizer.transform([cleaned])

        # Step C: Prediction
        prediction = model.predict(vec_text)[0]

        # Step D: Confidence (Distance from Hyperplane)
        decision_scores = model.decision_function(vec_text)
        confidence = np.max(np.abs(decision_scores))
        confidence_percent = min(confidence * 10, 100)  # scaled

        # Step E: Display
        st.divider()

        if confidence_percent > 60:
            st.success(f"### Suggested Department: **{prediction}**")
        else:
            st.warning(f"### Suggested Department: **{prediction}** (Low Confidence)")

        st.write(f"**Confidence Score:** {confidence_percent:.2f}%")
        st.progress(int(confidence_percent))

        with st.expander("View Model Details"):
            st.write(f"**Cleaned Text:** {cleaned}")
            st.write("**Algorithm:** Support Vector Machine (LinearSVC)")
            st.write("**Confidence Method:** Distance from Hyperplane")
