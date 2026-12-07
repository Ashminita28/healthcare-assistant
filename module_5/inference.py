"""Turn a clinical note into a structured summary with FLAN-T5."""

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

MODEL_NAME = "google/flan-t5-base"


QUESTIONS = {
    "Patient": "Who is the patient?",
    "Symptoms": "What symptoms does the patient have?",
    "Diagnosis": "What is the diagnosis?",
    "Treatment": "What medication and dose was prescribed?",
    "Follow-up": "When is the follow-up?",
}


def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
    model.eval()
    return tokenizer, model


def ask(prompt, tokenizer, model, num_beams=1):
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
    with torch.no_grad():
        output = model.generate(**inputs, max_new_tokens=80, num_beams=num_beams)
    return tokenizer.decode(output[0], skip_special_tokens=True)


def summarize_note(note, tokenizer, model):
    """Returns a dictionary with one answer per question, plus a short summary."""
    result = {}
    for field, question in QUESTIONS.items():
        prompt = (
            "Read this and answer the question. If the question is unanswerable, "
            f'say "unanswerable".\n\n{note}\n\n{question}'
        )
        answer = ask(prompt, tokenizer, model)
        result[field] = "Not mentioned" if answer == "unanswerable" else answer

  
    prompt = f"Summarize this clinical note: {note}"
    result["Summary"] = ask(prompt, tokenizer, model, num_beams=4)
    return result
