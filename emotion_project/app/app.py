"""Streamlit app: streamlit run app/app.py"""
# & "C:\Users\acer\AppData\Local\Programs\Python\Python312\python.exe" train.py
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
import tensorflow as tf

from preprocess import crop_face, detect_faces, to_model_input

LABELS = ["angry", "happy", "neutral", "sad"]


@st.cache_resource
def load_model():
    return tf.keras.models.load_model(Path(__file__).parent / "emotion_model.keras")


st.title("Face Emotion Recognition")
source = st.radio("Image source", ["Upload", "Camera"], horizontal=True)
if source == "Upload":
    file = st.file_uploader("Choose a photo", type=["jpg", "jpeg", "png"])
else:
    file = st.camera_input("Take a photo")

if file:
    image = cv2.imdecode(np.frombuffer(file.getvalue(), np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        st.error("That file could not be read as an image.")
        st.stop()
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    faces = detect_faces(gray)
    if not faces:
        st.warning("No face found. Try a clear, front-facing photo.")
    results = []
    for n, box in enumerate(faces, 1):
        probs = load_model().predict(to_model_input(crop_face(gray, box)), verbose=0)[0]
        best = int(probs.argmax())
        x, y, w, h = (int(v) for v in box)
        cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(image, f"{n}: {LABELS[best]} {probs[best]:.0%}", (x, max(y - 8, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        results.append((n, probs))
    st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    for n, probs in results:
        st.write(f"Face {n}")
        st.bar_chart({"probability": {l: float(p) for l, p in zip(LABELS, probs)}})
