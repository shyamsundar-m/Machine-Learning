import streamlit as st
import pickle
import numpy as np
import re , string
from nltk.stem import WordNetLemmatizer
# Try importing pad_sequences from tensorflow.keras first, and fall back to standalone keras if needed
try:
    from tensorflow.keras.preprocessing.sequence import pad_sequences # type: ignore
except Exception:
    from keras.preprocessing.sequence import pad_sequences
import tensorflow as tf

# Load models and vectorizer/tokenizer
@st.cache_resource
def load_models():
    # Load Naive Bayes model and TfidfVectorizer
    with open("nb_model.pkl", "rb") as file:
        nb_model = pickle.load(file)

    with open("tfidf_vectorizer.pkl", "rb") as file:
        tfidf_vectorizer = pickle.load(file)

    # Load LSTM model and tokenizer
    # Assuming the LSTM model is saved in TensorFlow's native format
    lstm_model = tf.keras.models.load_model("lstm_model.h5") # Assuming you saved it as .h5

    # Assuming the tokenizer is saved as a pickle file
    with open("tokenizer.pkl", "rb") as file: # Assuming you saved it as tokenizer.pkl
        tokenizer = pickle.load(file)

    return nb_model, tfidf_vectorizer, lstm_model, tokenizer

nb_model, tfidf_vectorizer, lstm_model, tokenizer = load_models()

# Category mapping
category_mapping = {0:"World", 1:"Sports", 2:"Business", 3:"Sci/Tech"}

# Data Cleaning function (same as in your notebook)
def clean_text(text):
  text = text.lower() #lower_case the text
  text = re.sub(r'\[.*?\]', '', text) #remove brackets and words
  text = re.sub(r'https?://\S+|www\.\S+', '', text) #remove urls
  text = re.sub(r'<.*?>+', '', text) #remove html tags
  text = re.sub(r'[%s]' % re.escape(string.punctuation), '', text)# remove punctuationz
  text = re.sub(r'\n', '', text) #remove newline characters from the text.
  text = re.sub(r'\w*\d\w*', '', text) #remove digits
  text= re.sub(r'[^\x00-\x7F]+', '', text) # remove emoji
  return text

# Stop words removal (same as in your notebook)
def stop_words(text):
  from nltk.corpus import stopwords
  stop_words = set(stopwords.words("english"))
  text = [words for words in text if words not in stop_words]
  return text

# Lemmatization (same as in your notebook)
def lemma(text):
  lemma_stem = WordNetLemmatizer()
  text = " ".join(lemma_stem.lemmatize(words) for words in text)
  return text

# Preprocessing function for new text
def preprocess_text(text, model_type):
    cleaned_text = clean_text(text)
    if model_type != "LSTM":
        # For Naive Bayes, XGBoost, Random Forest
        tokenized_text = cleaned_text.split() # Simple split for these models
        stop_words_removed = stop_words(tokenized_text)
        lemmatized_text = lemma(stop_words_removed)
        return lemmatized_text
    else:
        # For LSTM
        new_text_seq = tokenizer.texts_to_sequences([cleaned_text])
        max_len = 100 # Use the same max_len used during training
        new_text_padded = pad_sequences(new_text_seq, maxlen=max_len)
        return new_text_padded


# Streamlit app
st.title("News Headline Prediction App")

text_input = st.text_area("Enter news text here:")

model_choice = st.selectbox("Choose a model:", ("Naive Bayes", "LSTM")) # Add other models as needed

if st.button("Classify"):
    if text_input:
        if model_choice == "Naive Bayes":
            processed_text = preprocess_text(text_input, "Naive Bayes")
            new_text_tfidf = tfidf_vectorizer.transform([processed_text])
            prediction = nb_model.predict(new_text_tfidf)

        elif model_choice == "LSTM":
            processed_text = preprocess_text(text_input, "LSTM")
            prediction_probs = lstm_model.predict(processed_text)
            prediction = np.argmax(prediction_probs, axis=1)

        # Get the predicted category
        predicted_category = category_mapping[prediction[0]]

        st.success(f"Predicted Category: {predicted_category}")
    else:
        st.warning("Please enter some text for classification.")
st.write("Created by Shyam Sundar")
