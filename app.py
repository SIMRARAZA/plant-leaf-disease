import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import streamlit as st
from PIL import Image

HERE = Path(__file__).parent

@st.cache_resource
def load():
    session = ort.InferenceSession(str(HERE / "model.onnx"))
    classes = json.loads((HERE / "classes.json").read_text())
    return session, classes

def prepare(image):
    x = np.array(image.resize((224, 224)), dtype=np.float32) / 255
    x = (x - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    return x.transpose(2, 0, 1)[None].astype(np.float32)

st.title("Tomato Leaf Disease Detector")
file = st.file_uploader("Upload a tomato leaf photo", type=["jpg", "jpeg", "png"])

if file:
    image = Image.open(file).convert("RGB")
    st.image(image, width=300)

    session, classes = load()
    scores = session.run(None, {"image": prepare(image)})[0][0]
    probs = np.exp(scores - scores.max())
    probs /= probs.sum()
    best = int(probs.argmax())

    st.success(classes[best].replace("_", " "))
    st.write(f"Confidence: {probs[best]:.1%}")