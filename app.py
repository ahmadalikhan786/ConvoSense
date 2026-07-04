import sys
# Tell Python to look inside the 'src' folder
sys.path.append('src')

import streamlit as st
import os
import joblib
import pandas as pd
import numpy as np

# Set up page configurations
st.set_page_config(
    page_title="ConvoSense AI",
    page_icon="💬",
    layout="centered"
)

# Safe cache loading of assets
@st.cache_resource
def load_assets():
    try:
        rel_pipeline = joblib.load("models/relevance_pipeline.pkl")
        rel_model = joblib.load("models/relevance_model.pkl")
        sent_pipeline = joblib.load("models/sentiment_pipeline.pkl")
        sent_model = joblib.load("models/sentiment_model.pkl")
        return rel_pipeline, rel_model, sent_pipeline, sent_model, None
    except Exception as e:
        return None, None, None, None, str(e)

rel_pipeline, rel_model, sent_pipeline, sent_model, err = load_assets()

st.title("💬 ConvoSense AI")
st.markdown("##### Enterprise Customer Support & Relevance Analyzer")
st.write(
    "Powered by **XGBoost** and **Hugging Face BERT Embeddings**. "
    "Submit a context prompt and a corresponding reply to analyze semantic relevance and sentiment."
)

if err:
    st.error(f"Error loading model files: {err}")
else:
    with st.form("inference_form"):
        prompt_input = st.text_area("Customer Prompt / Question", value="How do I cancel my subscription and get a refund?")
        reply_input = st.text_area("Agent Proposed Response", value="I can help with that. Please go to your account settings and click 'Cancel Subscription'. I will process your refund right away.")
        submit_btn = st.form_submit_button("Analyze Response")

    if submit_btn:
        if not prompt_input.strip() or not reply_input.strip():
            st.warning("Please provide valid inputs for both text regions.")
        else:
            with st.spinner('Extracting BERT Embeddings...'):
                single_run_df = pd.DataFrame([{"prompt": prompt_input, "reply": reply_input}])
                
                # Relevance Evaluation (New BERT + XGBoost Model)
                X_rel, df_rel = rel_pipeline.extract_features(single_run_df, fit=False)
                rel_prob = rel_model.predict_proba(X_rel)[0]
                rel_class = int(np.argmax(rel_prob))
                rel_conf = rel_prob[rel_class]
                
                # Semantic Similarity Score from BERT
                semantic_sim = df_rel["semantic_similarity"].iloc[0]

                try:
                    # Encode the reply text using the sentiment pipeline's BERT model
                    reply_emb = sent_pipeline.embedding_model.encode([reply_input], show_progress_bar=False)
                    sent_prob = sent_model.predict_proba(reply_emb)[0]
                    sent_class = int(np.argmax(sent_prob))
                    sent_conf = sent_prob[sent_class]
                except Exception as e:
                    # Fallback if model is not loaded
                    sent_class, sent_conf = 1, 0.00

            # Display Interface Layout
            st.markdown("---")
            st.subheader("AI Classification Findings")

            col1, col2 = st.columns(2)

            with col1:
                st.metric(
                    label="Relevance Prediction", 
                    value="Highly Relevant " if rel_class == 1 else "Off-Topic "
                )
                st.write(f"Confidence score: `{rel_conf * 100:.2f}%`")
                
            with col2:
                sent_labels = {0: "Negative ", 1: "Neutral ", 2: "Positive "}
                st.metric(label="Tone / Sentiment", value=sent_labels.get(sent_class, "Neutral "))
                st.write(f"Confidence score: `{sent_conf * 100:.2f}%`")

            # Additional Engineered Statistics Panel
            st.markdown("---")
            st.subheader("Deep Learning Metrics")
            
            metric_col1, metric_col2, metric_col3 = st.columns(3)
            with metric_col1:
                st.metric(label="BERT Semantic Similarity", value=f"{semantic_sim:.3f}")
                st.caption("Cosine distance between sentence meanings.")
            with metric_col2:
                st.metric(label="Prompt Length", value=str(len(prompt_input)))
            with metric_col3:
                st.metric(label="Response Length", value=str(len(reply_input)))