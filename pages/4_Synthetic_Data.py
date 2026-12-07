import io
import zipfile

import streamlit as st
from PIL import Image

from module_2.inference import CLASS_NAMES
from module_4.inference import generate_xrays, load_model

st.title("Synthetic Chest X-rays")

get_model = st.cache_resource(load_model)


def make_zip(images, name):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for i, image in enumerate(images, start=1):
            png = io.BytesIO()
            Image.fromarray(image).save(png, format="PNG")
            archive.writestr(f"synthetic_{name.lower()}_{i}.png", png.getvalue())
    return buffer.getvalue()


name = st.radio("Type of X-ray", CLASS_NAMES, horizontal=True)
count = st.slider("Number of X-rays", 4, 40, 12, step=4)

if st.button("Generate"):
    images = generate_xrays(count, CLASS_NAMES.index(name), get_model())
    st.session_state["synthetic_xrays"] = (name, images)

if "synthetic_xrays" in st.session_state:
    name, images = st.session_state["synthetic_xrays"]
    st.subheader(f"Synthetic X-rays: {name}")
    columns = st.columns(4)
    for i, image in enumerate(images):
        columns[i % 4].image(image, width=150)
    st.download_button("Download images", make_zip(images, name), f"synthetic_{name.lower()}.zip")
