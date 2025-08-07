import streamlit as st
import numpy as np
import os
import pickle
from tensorflow.keras.models import load_model, Model
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input
from tensorflow.keras.preprocessing import image
from tensorflow.keras.preprocessing.sequence import pad_sequences
import cv2
import tempfile
import matplotlib.pyplot as plt

# Load necessary files and models 
max_length = 40

with open("words_to_indices.pkl", "rb") as f:
    words_to_indices = pickle.load(f)
with open("indices_to_words.pkl", "rb") as f:
    indices_to_words = pickle.load(f)

model = load_model("caption_model.keras")

# Load ResNet50 base model for image feature extraction
base_model = ResNet50(weights='imagenet', include_top=False, pooling='avg')
model_resnet = Model(inputs=base_model.input, outputs=base_model.output)

# Caption generation functions 
def extract_features(img_path):
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)
    features = model_resnet.predict(img_array, verbose=0)
    return features.reshape(1, 2048)

def greedy_search(photo):
    in_text = '<start>'
    for _ in range(max_length):
        seq = [words_to_indices[word] for word in in_text.split() if word in words_to_indices]
        seq = pad_sequences([seq], maxlen=max_length, padding='post')
        y_pred = model.predict([photo, seq], verbose=0)
        y_pred = np.argmax(y_pred[0])
        word = indices_to_words.get(y_pred, '')
        in_text += ' ' + word
        if word == '<end>':
            break
    final = in_text.split()[1:-1]
    return ' '.join(final)

def beam_search(photo, k):
    start_seq = ["<start>"]
    sequences = [(start_seq, 1.0)]  # (sequence, score)
    completed_sequences = []

    while len(completed_sequences) < k and len(sequences) > 0:
        all_candidates = []

        for seq, score in sequences:
            if seq[-1] == "<end>":
                completed_sequences.append((seq, score))
                continue

            sequence_ids = [words_to_indices[word] for word in seq if word in words_to_indices]
            sequence_ids = pad_sequences([sequence_ids], maxlen=max_length, padding='post')

            y_pred = model.predict([photo, sequence_ids], verbose=0)[0]
            top_preds = np.argsort(y_pred)[-k:][::-1]

            for word_idx in top_preds:
                word = indices_to_words[word_idx]
                new_seq = seq + [word]
                new_score = score * y_pred[word_idx]
                all_candidates.append((new_seq, new_score))

        sequences = sorted(all_candidates, key=lambda tup: tup[1], reverse=True)[:k]

    best_seq = sorted(completed_sequences, key=lambda tup: tup[1], reverse=True)[0][0]
    final_caption = [word for word in best_seq if word not in ("<start>", "<end>")]
    return " ".join(final_caption)

# Streamlit UI 
st.title("📸 Image Caption Generator")
st.write("Upload an image and get its caption using a trained model!")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Save uploaded file temporarily
    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp_file:
        tmp_file.write(uploaded_file.read())
        tmp_path = tmp_file.name

    try:
        st.image(tmp_path, caption="Uploaded Image", use_container_width=True)
        st.write("Generating captions...")

        photo = extract_features(tmp_path)

        greedy_caption = greedy_search(photo)
        beam_caption = beam_search(photo, k=3)

        st.subheader("Greedy Search Caption:")
        st.write(greedy_caption)

        st.subheader("Beam Search Caption (k=3):")
        st.write(beam_caption)

    finally:
        os.remove(tmp_path)  # Delete the temporary image file