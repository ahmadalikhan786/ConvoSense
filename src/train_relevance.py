import os
import joblib
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import xgboost as xgb

from data_preprocessing import ConvoDataPipeline

def train_relevance_models():
    print("--- Training Advanced Relevance Classifier (XGBoost + BERT) ---")
    pipeline = ConvoDataPipeline()
    
    # Load real data and extract deep features
    df_raw = pipeline.load_real_data(num_samples=1500) # Creates ~3000 pairs
    X, df_feat = pipeline.extract_features(df_raw)
    y = df_feat["relevance"].values

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    print("\nTraining XGBoost Model...")
    xgb_model = xgb.XGBClassifier(
        n_estimators=200, 
        learning_rate=0.1, 
        max_depth=5, 
        random_state=42,
        eval_metric='logloss'
    )
    
    xgb_model.fit(X_train, y_train)
    xgb_preds = xgb_model.predict(X_test)

    print("\nXGBoost Results on Real Data:")
    print(classification_report(y_test, xgb_preds))
    
    acc = accuracy_score(y_test, xgb_preds)
    print(f"Final Accuracy: {acc:.4f}")

    # Save the upgraded models
    os.makedirs("models", exist_ok=True)
    joblib.dump(pipeline, "models/relevance_pipeline.pkl")
    joblib.dump(xgb_model, "models/relevance_model.pkl")
    print("Successfully saved Advanced Pipeline and XGBoost model to models/")

if __name__ == "__main__":
    train_relevance_models()