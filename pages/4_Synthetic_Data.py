from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from module_1.model import FEATURES
from module_4.inference import generate_patients, load_model

ROOT = Path(__file__).parent.parent

st.title("Synthetic Patient Data")
st.write("A VAE learned from the Framingham data and can now create artificial patients.")

get_model = st.cache_resource(load_model)

count = st.slider("Number of patients", 100, 2000, 500, step=100)

if st.button("Generate"):
  
    st.session_state["synthetic"] = generate_patients(count, *get_model())

if "synthetic" in st.session_state:
    synthetic = st.session_state["synthetic"]
    real = pd.read_csv(ROOT / "data" / "framingham.csv")

    st.dataframe(synthetic)
    st.download_button("Download CSV", synthetic.to_csv(index=False), "synthetic_patients.csv")

    st.subheader("Real vs synthetic")
    column = st.selectbox("Column", FEATURES, index=FEATURES.index("age"))
    figure, axis = plt.subplots(figsize=(9, 4))
    axis.hist(real[column].dropna(), bins=30, alpha=0.6, density=True, label="Real")
    axis.hist(synthetic[column], bins=30, alpha=0.6, density=True, label="Synthetic")
    axis.set_xlabel(column)
    axis.legend()
    st.pyplot(figure)


