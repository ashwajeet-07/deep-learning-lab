import streamlit as st
from utils import load_summarization_model, calculate_rouge_scores, preprocess_text, generate_summary
import os

# Page Config
st.set_page_config(
    page_title="AI Text Summarizer",
    page_icon="📝",
    layout="wide"
)

# Custom CSS for Premium Look
st.markdown("""
    <style>
    .main {
        background-color: #0e1117;
        color: #ffffff;
    }
    .stButton>button {
        width: 100%;
        border-radius: 5px;
        height: 3em;
        background-color: #ff4b4b;
        color: white;
    }
    .stTextArea>div>div>textarea {
        background-color: #161b22;
        color: white;
    }
    </style>
    """, unsafe_allow_html=True)

def main():
    st.title("📝 AI Text Summarizer (Deep Learning)")
    st.markdown("### Powered by HuggingFace Transformers (T5)")
    
    # Sidebar - Model Selection
    st.sidebar.header("Model Settings")
    model_path = st.sidebar.selectbox(
        "Select Model Source",
        ["t5-small (Pre-trained)", "Local Fine-tuned Model (if available)"]
    )
    
    target_model = "t5-small"
    if "Local" in model_path:
        if os.path.exists("./saved_model"):
            target_model = "./saved_model"
        else:
            st.sidebar.warning("Local model not found. Run train.py first!")
    
    # Load Model
    with st.spinner("Loading AI Model locally..."):
        model, tokenizer = load_summarization_model(target_model)
    
    # Main Layout
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Input Text")
        input_text = st.text_area("Enter the article or text you want to summarize:", height=300)
        
        # Optional: Reference summary for evaluation
        reference_summary = st.text_area("Optional: Enter reference summary (for ROUGE scoring):", height=100)
        
        if st.button("Generate Summary"):
            if input_text:
                with st.spinner("Summarizing..."):
                    # Preprocess and Infer
                    cleaned_text = preprocess_text(input_text)
                    summary = generate_summary(model, tokenizer, cleaned_text)
                    
                    # Store in session state
                    st.session_state['generated_summary'] = summary
            else:
                st.error("Please enter some text first.")

    with col2:
        st.subheader("Generated Summary")
        if 'generated_summary' in st.session_state:
            st.success(st.session_state['generated_summary'])
            
            # ROUGE Evaluation
            if reference_summary:
                st.markdown("---")
                st.subheader("Evaluation Metrics (ROUGE)")
                scores = calculate_rouge_scores(st.session_state['generated_summary'], reference_summary)
                
                # Display scores in columns
                sc1, sc2, sc3 = st.columns(3)
                sc1.metric("ROUGE-1", f"{scores['rouge1']:.2f}%")
                sc2.metric("ROUGE-2", f"{scores['rouge2']:.2f}%")
                sc3.metric("ROUGE-L", f"{scores['rougeL']:.2f}%")
                
                st.info("Note: ROUGE scores indicate the overlap between your summary and the reference.")

    # Footer
    st.markdown("---")
    st.markdown("Created for Deep Learning Mini Project | HuggingFace + Streamlit")

if __name__ == "__main__":
    main()
    main()
