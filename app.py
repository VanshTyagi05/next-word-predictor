import streamlit as st
import pickle
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Load the tokenizer
try:
    with open('tokenizer.pkl', 'rb') as f:
        tokenizer = pickle.load(f)
except FileNotFoundError:
    st.error("Error: tokenizer.pkl not found. Make sure it's in the same directory as app.py")
    st.stop()

# Load the trained model
try:
    model = load_model('my_model.h5')
except FileNotFoundError:
    st.error("Error: my_model.h5 not found. Make sure it's in the same directory as app.py")
    st.stop()
except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()

# Get max sequence length from the model's input shape
max_sequence_length = model.input_shape[1]

def generate_text(seed_text, next_words, max_sequence_length):
    for _ in range(next_words):
        token_list = tokenizer.texts_to_sequences([seed_text])[0]
        token_list = pad_sequences([token_list], maxlen=max_sequence_length - 1, padding='pre')
        predicted_probs = model.predict(token_list, verbose=0)
        predicted_word_index = np.argmax(predicted_probs)

        output_word = ""
        for word, index in tokenizer.word_index.items():
            if index == predicted_word_index:
                output_word = word
                break
        seed_text += " " + output_word
    return seed_text

# Streamlit UI
st.title("Text Generation with LSTM")

st.write("Enter some text to generate a continuation:")

seed_text_input = st.text_input("Enter your seed text here:", "What is the course")

next_words_slider = st.slider("Number of words to generate:", 1, 50, 10)

if st.button("Generate Text"):
    if seed_text_input:
        generated_text = generate_text(seed_text_input, next_words_slider, max_sequence_length)
        st.write("Generated Text:")
        st.write(generated_text)
    else:
        st.warning("Please enter some seed text.")

st.write("---")
st.write("This is a simple text generation model trained on a set of FAQs.")