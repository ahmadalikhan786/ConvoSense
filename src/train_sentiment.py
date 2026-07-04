import os
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score
from nltk.sentiment.vader import SentimentIntensityAnalyzer

from data_preprocessing import ConvoDataPipeline

def run_sentiment_experiments():
    print("--- Training Advanced Sentiment Classifier (Logistic Regression + BERT) ---")
    pipeline = ConvoDataPipeline()
    
    # Load real customer support data
    df_raw = pipeline.load_real_data(num_samples=1500)
    
    # Generate weak sentiment labels using VADER on the replies
    print("\nGenerating sentiment labels using VADER...")
    sia = SentimentIntensityAnalyzer()
    
    sentiments = []
    for reply in df_raw["reply"]:
        score = sia.polarity_scores(reply)["compound"]
        if score <= -0.05:
            sentiments.append(0) # Negative
        elif score >= 0.05:
            sentiments.append(2) # Positive
        else:
            sentiments.append(1) # Neutral
            
    df_raw["sentiment"] = sentiments
    y = df_raw["sentiment"].values
    
    # Extract BERT embeddings of the replies
    print("Extracting BERT embeddings for replies...")
    X = pipeline.embedding_model.encode(df_raw["reply"].tolist(), show_progress_bar=True)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print("\nTraining Logistic Regression on BERT Embeddings...")
    lr_model = LogisticRegression(max_iter=1000, random_state=42)
    lr_model.fit(X_train, y_train)
    lr_preds = lr_model.predict(X_test)
    
    print("\nSentiment Classifier Results:")
    print(classification_report(y_test, lr_preds, zero_division=0))
    print(f"Final Accuracy: {accuracy_score(y_test, lr_preds):.4f}")
    
    # Save models
    os.makedirs("models", exist_ok=True)
    joblib.dump(pipeline, "models/sentiment_pipeline.pkl")
    joblib.dump(lr_model, "models/sentiment_model.pkl")
    print("Successfully saved Sentiment Pipeline and Logistic Regression model to models/")

if __name__ == "__main__":
    run_sentiment_experiments()