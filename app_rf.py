import streamlit as st
import pickle
import re
import nltk
from nltk.stem import WordNetLemmatizer
from nltk.corpus import stopwords

# 1. Initialize NLTK components
@st.cache_resource 
def load_nltk_resources():
    try:
        nltk.download('stopwords', quiet=True)
        nltk.download('wordnet', quiet=True)
        nltk.download('omw-1.4', quiet=True)
    except:
        pass
    
    stop_words = set(stopwords.words('english'))
    lemmatizer = WordNetLemmatizer()
    lemmatizer.lemmatize("warmup") 
    return stop_words, lemmatizer

stop_words, lemmatizer = load_nltk_resources()

# 2. Load the trained models
# Make sure your RandomForest model is saved as 'complaint_model.pkl'
model_path = r"C:\Users\KIIT\Downloads\complaint_model.pkl"
vec_path = r"C:\Users\KIIT\Downloads\vectorizer.pkl"

@st.cache_resource
def load_ml_models():
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    with open(vec_path, 'rb') as f:
        vectorizer = pickle.load(f)
    return model, vectorizer

model, vectorizer = load_ml_models()

# 3. Define the cleaning function
def clean_input(text):
    text = str(text).lower()
    text = re.sub(r'[^a-z\s]', '', text)
    tokens = [lemmatizer.lemmatize(w) for w in text.split() if w not in stop_words]
    return ' '.join(tokens)

# 4. Streamlit UI Layout
st.set_page_config(page_title="Random Forest Complaint Router", layout="centered")
st.title("🌲 AI Customer Complaint Router")
st.info("Currently running on **Random Forest Ensemble Engine**")

user_text = st.text_area("Enter Customer Narrative:", height=150, placeholder="Type the complaint here...")

if st.button("Analyze & Route"):
    if user_text.strip() == "":
        st.warning("Please enter a complaint narrative.")
    else:
        # Step A: Preprocessing
        cleaned = clean_input(user_text)
        
        # Step B: Vectorization
        vec_text = vectorizer.transform([cleaned])
        
        # Step C: Prediction & Probability
        # Random Forest uses the average of all trees to find the probability
        prediction = model.predict(vec_text)[0]
        probabilities = model.predict_proba(vec_text) 
        confidence = max(probabilities[0]) * 100 
        
        # Step D: Display Results
        st.divider()
        
        # Confidence logic for Ensemble models
        if confidence > 65: # Forest models sometimes have lower peak confidence than Logistic
            st.success(f"### Suggested Department: **{prediction}**")
        else:
            st.warning(f"### Suggested Department: **{prediction}** (Uncertain)")

        # Confidence Bar
        st.write(f"**Voting Confidence:** {confidence:.2f}%")
        st.progress(int(confidence))
        
        with st.expander("View Model Details"):
            st.write(f"**Cleaned Text:** {cleaned}")
            st.write(f"**Algorithm:** Random Forest Classifier")
            st.write(f"**N_Estimators:** {model.n_estimators} Trees")
