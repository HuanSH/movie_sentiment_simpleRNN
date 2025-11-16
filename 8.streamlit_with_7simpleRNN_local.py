
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import tensorflow as tf
import numpy as np
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing import sequence#for padding sequences
from tensorflow.keras.models import load_model

#load imdb index
word_index = imdb.get_word_index()#dictionary {word: index}
reverse_word_index = {value: key for (key, value) in word_index.items()}


#load the simpleRNN model
model = load_model('/home/oscar/resources/simpleRNN_keras/simpleRNN_imdb_model.h5')

#encode and decode functions
import string
def encode_review(text):
    text = text.translate(str.maketrans('', '', string.punctuation)).lower()
    text_indices = [word_index.get(word, 2) + 3 for word in text.split()]
    # Filter out indices >= max_features
    text_indices = [idx if idx < 5000 else 2 for idx in text_indices]#max_features=5000;text_indices is a list of word indices
    print("Review indices:", text_indices)  # Debug: see the word indices
    review_padded = sequence.pad_sequences([text_indices], maxlen=100, padding='post')#review_padded is a 2D array
    print("Padded review shape:", review_padded.shape)  # Debug: see the shape of the padded review
    return review_padded

def decode_review(text_indices):
    words = [reverse_word_index.get(idx - 3, '?') for idx in text_indices if idx >= 3]
    return ' '.join(words)  #join the words into a single string


#predict function
def predict_sentiment(text):
    encoded_review = encode_review(text)
    prediction = model.predict(encoded_review)
    sentiment = "Positive" if prediction[0][0] >= 0.5 else "Negative"

    return sentiment, prediction[0][0]


#create streamlit app
import streamlit as st  

st.title("Movie Sentiment Analysis with SimpleRNN")
st.write("This model is trained on IMDB dataset. Please enter a movie review below to predict its sentiment.")

user_input = st.text_area("Enter your movie review here:", height=200)

if st.button("Predict"):
    sentiment, confidence = predict_sentiment(user_input)
    st.write(f"Sentiment: {sentiment}")
    st.write(f"Confidence: {confidence:.2f}")

