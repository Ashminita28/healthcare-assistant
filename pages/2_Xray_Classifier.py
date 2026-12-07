from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

from module_2 import inference as cnn
from module_6 import inference as resnet

ROOT = Path(__file__).parent.parent

st.title("Chest X-ray Classifier")
st.write("Classifies an X-ray with the basic CNN and the pretrained ResNet18.")


@st.cache_resource
def get_models():
    return cnn.load_model(), resnet.load_model()


samples = sorted((ROOT / "data" / "sample_xrays").glob("*.png"))
uploaded = st.file_uploader("Upload a chest X-ray", type=["png", "jpg", "jpeg"])
sample = st.selectbox("Or use a sample image", samples, format_func=lambda file: file.stem)

image = Image.open(uploaded or sample)
st.image(image, width=250)

if st.button("Classify"):
    cnn_model, resnet_model = get_models()
    results = {
        "Basic CNN": cnn.predict_xray(image, cnn_model),
        "ResNet18": resnet.predict_xray(image, resnet_model),
    }
    for column, (name, probabilities) in zip(st.columns(2), results.items()):
        best = probabilities.index(max(probabilities))
        column.metric(name, cnn.CLASS_NAMES[best])
        column.write(f"Confidence: {probabilities[best]:.1%}")

st.subheader("Which model is better?")
st.write("Results on the PneumoniaMNIST test set:")
comparison = pd.read_csv(ROOT / "module_6" / "saved" / "comparison.csv", index_col="Model")
st.dataframe(comparison)


