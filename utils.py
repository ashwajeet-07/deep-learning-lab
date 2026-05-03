import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline
import evaluate
import streamlit as st

# Function to load the model locally
@st.cache_resource
def load_summarization_model(model_name_or_path="t5-small"):
    """
    Loads the pre-trained transformer model and tokenizer locally.
    """
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name_or_path)
    
    # Check if GPU is available
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    
    return model, tokenizer

def generate_summary(model, tokenizer, text, max_length=150, min_length=30):
    """
    Manually handles inference using the model and tokenizer.
    This avoids issues with pipeline task registration.
    """
    device = model.device
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=512).to(device)
    
    # Generate output tokens
    summary_ids = model.generate(
        inputs["input_ids"], 
        max_length=max_length, 
        min_length=min_length, 
        length_penalty=2.0, 
        num_beams=4, 
        early_stopping=True
    )
    
    # Decode tokens back to text
    summary = tokenizer.decode(summary_ids[0], skip_special_tokens=True)
    return summary

def calculate_rouge_scores(generated_summary, reference_summary):
    """
    Calculates ROUGE scores (ROUGE-1, ROUGE-2, ROUGE-L) 
    to evaluate the quality of the summary.
    """
    metric = evaluate.load("rouge")
    
    # Compute scores
    results = metric.compute(
        predictions=[generated_summary], 
        references=[reference_summary], 
        use_stemmer=True
    )
    
    # Extract scores (evaluate returns a dict of floats directly)
    rouge_scores = {
        "rouge1": results["rouge1"] * 100,
        "rouge2": results["rouge2"] * 100,
        "rougeL": results["rougeL"] * 100
    }
    return rouge_scores

def preprocess_text(text):
    """
    Basic text cleaning before tokenization.
    """
    text = text.strip().replace("\n", " ")
    # T5 models expect a prefix for the task
    return f"summarize: {text}"
