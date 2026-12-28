import sys, json, time
from pathlib import Path
import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))
from preprocess_layer import Preprocess
from gradcam import predict_with_gradcam, overlay

st.set_page_config(page_title="Plant Disease Detector", page_icon="🌿")

@st.cache_resource
def load_resources():
    best = json.loads((ROOT / "models" / "best_model.json").read_text())["best_model"]
    model = tf.keras.models.load_model(ROOT / "models" / f"{best}.keras", compile=False)
    names = json.loads((ROOT / "models" / "class_names.json").read_text())
    advice = json.loads((ROOT / "src" / "recommendations.json").read_text())
    return model, names, advice

def pretty(name):
    return " ".join(name.replace("_", " ").split())

st.title("🌿 Plant Disease Detector")
st.write("Upload a clear photo of a single **pepper, potato or tomato** leaf.")

model, class_names, advice = load_resources()
file = st.file_uploader("Leaf image", type=["jpg", "jpeg", "png"])

if file:
    try:
        photo = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
    except Exception:
        st.error("This file could not be read as an image.")
        st.stop()

    image = (tf.image.resize(np.array(photo), (224, 224)) / 255.0).numpy()

    with st.spinner("Analysing..."):
        start = time.perf_counter()
        probs, cam = predict_with_gradcam(model, image)
        elapsed = time.perf_counter() - start

    idx = int(probs.argmax())
    name, confidence = class_names[idx], float(probs[idx])

    col1, col2 = st.columns(2)
    col1.image(image, caption="Your leaf", width=320)
    col2.image(overlay(image, cam), caption="Where the model looked", width=320)

    if confidence < 0.70:
        st.warning("Low confidence. Try a closer, well-lit photo on a plain background.")
    elif name.endswith("healthy"):
        st.success(f"Detected: {pretty(name)}")
    else:
        st.error(f"Detected: {pretty(name)}")

    st.metric("Confidence", f"{confidence:.1%}")

    if confidence >= 0.70:
        st.subheader("Suggested action")
        st.info(advice[name])

    st.subheader("Top 3 predictions")
    for i in probs.argsort()[::-1][:3]:
        st.progress(float(probs[i]), text=f"{pretty(class_names[i])}: {probs[i]:.1%}")

    st.caption(f"Prediction and heatmap time: {elapsed:.2f} s. "
               "General guidance only: check with a local agriculture officer before spraying.")

    