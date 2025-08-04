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

def beam_search(photo, k=3):
    photo = photo.reshape(1, 2048)
    in_text = '<start>'
    
    # First prediction
    sequence = [words_to_indices[s] for s in in_text.split(" ") if s in words_to_indices]
    sequence = pad_sequences([sequence], maxlen=max_length, padding='post')
    y_pred = model.predict([photo, sequence], verbose=0).reshape(-1)

    predicted = [(i, y_pred[i]) for i in range(len(y_pred))]
    predicted = sorted(predicted, key=lambda x: x[1], reverse=True)

    b_search = []
    for i in range(k):
        word = indices_to_words.get(predicted[i][0], '<unk>')
        b_search.append((in_text + ' ' + word, predicted[i][1]))

    # Expand each sequence
    for _ in range(max_length):
        b_search_square = []
        for text, score in b_search:
            if text.split()[-1] == "<end>":
                b_search_square.append((text, score))
                continue

            sequence = [words_to_indices[s] for s in text.split(" ") if s in words_to_indices]
            sequence = pad_sequences([sequence], maxlen=max_length, padding='post')
            y_pred = model.predict([photo, sequence], verbose=0).reshape(-1)

            predicted = [(i, y_pred[i]) for i in range(len(y_pred))]
            predicted = sorted(predicted, key=lambda x: x[1], reverse=True)

            for i in range(k):
                word = indices_to_words.get(predicted[i][0], '<unk>')
                new_text = text + ' ' + word
                new_score = score * predicted[i][1]  
                b_search_square.append((new_text, new_score))

        if b_search_square:
            b_search = sorted(b_search_square, key=lambda x: x[1], reverse=True)[:k]
        else:
            break

    final = b_search[0][0].split()
    final = [word for word in final if word not in ("<start>", "<end>")]
    return ' '.join(final)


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