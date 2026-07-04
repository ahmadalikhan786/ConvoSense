import os
import numpy as np
import pandas as pd
from datasets import load_dataset
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

class ConvoDataPipeline:
    def __init__(self):
        # Load a lightweight, fast BERT model for semantic understanding
        self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')

    def load_real_data(self, num_samples=1500):
        """Loads real human conversations from a Customer Support dataset."""
        print("Downloading/Loading real Customer Support dataset...")
        # Using a highly reliable, ungated professional dataset
        dataset = load_dataset("bitext/Bitext-customer-support-llm-chatbot-training-dataset", split=f"train[:{num_samples}]")
        
        data = []
        instructions = dataset['instruction']
        responses = dataset['response']
        
        for i in range(len(instructions)):
            prompt = instructions[i].strip()
            reply = responses[i].strip()
            
            # Create a RELEVANT pair (Actual prompt and reply)
            data.append({"prompt": prompt, "reply": reply, "relevance": 1})
            
            # Create an IRRELEVANT pair (Prompt with a random reply from another conversation)
            random_idx = (i + 1) % len(instructions)
            bad_reply = responses[random_idx].strip()
            data.append({"prompt": prompt, "reply": bad_reply, "relevance": 0})
                
        return pd.DataFrame(data)

    def extract_features(self, df, fit=False):
        """Extracts deep semantic features using BERT embeddings."""
        print(f"Extracting features for {len(df)} pairs. This takes a moment...")
        df = df.copy()
        
        # 1. Structural Features
        df["prompt_len"] = df["prompt"].apply(len)
        df["reply_len"] = df["reply"].apply(len)
        df["len_ratio"] = df["reply_len"] / (df["prompt_len"] + 1)
        df["reply_has_question"] = df["reply"].apply(lambda x: 1 if "?" in x else 0)
        
        # 2. Semantic Features (BERT Embeddings)
        prompt_embeddings = self.embedding_model.encode(df["prompt"].tolist(), show_progress_bar=False)
        reply_embeddings = self.embedding_model.encode(df["reply"].tolist(), show_progress_bar=False)
        
        # Calculate Cosine Similarity (How close in meaning are the two sentences?)
        similarities = []
        for p_emb, r_emb in zip(prompt_embeddings, reply_embeddings):
            sim = cosine_similarity([p_emb], [r_emb])[0][0]
            similarities.append(sim)
            
        df["semantic_similarity"] = similarities
        
        # Combine features into our X matrix
        meta_features = df[["prompt_len", "reply_len", "len_ratio", "reply_has_question", "semantic_similarity"]].values
        
        # We also include the raw embeddings so the model can learn specific conversational patterns
        X_combined = df[["semantic_similarity"]].values
        
        return X_combined, df