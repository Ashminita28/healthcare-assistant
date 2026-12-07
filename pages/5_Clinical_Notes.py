import streamlit as st

from module_5.inference import load_model, summarize_note
from module_5.sample_notes import SAMPLE_NOTES

st.title("Clinical Note Summary")
st.write("Turns a short clinical note into a structured summary with FLAN-T5.")

get_model = st.cache_resource(load_model)

choice = st.selectbox("Start from a sample note", list(SAMPLE_NOTES))
note = st.text_area("Clinical note (you can edit it)", SAMPLE_NOTES[choice], height=180)

if st.button("Summarize"):
    if not note.strip():
        st.error("Please enter a note.")
        st.stop()

    with st.spinner("Reading the note (the first run downloads the model)..."):
        tokenizer, model = get_model()
        result = summarize_note(note, tokenizer, model)

    for field, answer in result.items():
        st.markdown(f"**{field}:** {answer}")


