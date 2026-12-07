"""Home page"""

import streamlit as st

st.set_page_config(page_title="Healthcare Assistant")

st.title("Healthcare Assistant")

st.markdown("""
| Page | What it does | Model |
|---|---|---|
| Risk Prediction | Predicts 10 year heart disease risk | ANN |
| Xray Classifier | Compares two models to predict Normal or pneumonia | Basic CNN and pretrained ResNet18 |
| Health Trends | Finds the glucose trend and predicts the next days | LSTM |
| Synthetic Data | Creates artificial chest X-rays | Conditional GAN (cGAN) |
| Clinical Notes | Turns a note into a structured summary | Pretrained FLAN-T5 |
""")


