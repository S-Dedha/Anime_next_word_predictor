
import streamlit as st
import numpy as np
import pickle
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# -----------------------------
# Load tokenizer
# -----------------------------

with open("tokenizer.pickle", "rb") as handle:
    tokenizer = pickle.load(handle)

# Load max_len
with open("max_len.pkl", "rb") as f:
    max_len = pickle.load(f)

# Load models
lstm_model = load_model("lstm_model.h5")
rnn_model = load_model("rnn_model.h5")

# -----------------------------
# Predictor Function
# -----------------------------

def predictor(model, tokenizer, text, max_len):

    text = text.lower()

    seq = tokenizer.texts_to_sequences([text])[0]

    seq = pad_sequences(
        [seq],
        maxlen=max_len,
        padding='pre'
    )

    pred = model.predict(seq, verbose=0)

    predicted_index = np.argmax(pred)

    for word, index in tokenizer.word_index.items():
        if index == predicted_index:
            return word

    return ""


# -----------------------------
# Text Generator Function
# -----------------------------

def generate_text(model, tokenizer, max_len, seed_text, num_words):

    for _ in range(num_words):

        next_word = predictor(
            model,
            tokenizer,
            seed_text,
            max_len
        )

        if next_word == "":
            break

        seed_text += " " + next_word

    return seed_text


# -----------------------------
# Streamlit UI
# -----------------------------

st.title("🎌 Anime Next Word Prediction App")

st.write(
    "Generate anime-style text using LSTM and RNN models."
)

# Model selection
model_choice = st.selectbox(
    "Choose Model",
    ["LSTM Model", "RNN Model"]
)

# Text input
seed_text = st.text_input(
    "Enter Starting Text",
    "the memory of life"
)

# Number of words
num_words = st.slider(
    "Number of words to generate",
    1,
    20,
    10
)

# Select model
if model_choice == "LSTM Model":
    selected_model = lstm_model
else:
    selected_model = rnn_model


# Generate button
if st.button("Generate Text"):

    if seed_text.strip() != "":

        generated_text = generate_text(
            selected_model,
            tokenizer,
            max_len,
            seed_text,
            num_words
        )

        st.success("Generated Text:")
        st.write(generated_text)

    else:
        st.warning("Please enter some text.")
