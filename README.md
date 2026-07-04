# ConvoSense — Conversational Response Classifier & Analyzer

ConvoSense is a modular, self-contained machine learning utility constructed to run predictive analysis on conversational textual metadata. Rather than relying on singular classification schemas, ConvoSense evaluates conversations through a multi-dimensional lens:

1. **Response Relevance Classifier**: Identifies if a given reply is topically and contextualized to its primary prompt, or if it represents an off-topic divergence.
2. **Sentiment Classifier**: Analyzes the contextual vocabulary to label reply content as Negative, Neutral, or Positive.

---

## Code Architecture Layout

```text
convosense/
├── requirements.txt      # System configurations & external library constraints
├── README.md             # Theoretical specifications, metrics, and documentation
├── app.py                # Streamlit UI engine
├── src/
│   ├── __init__.py
│   ├── data_preprocessing.py # Text formatting, feature generators & synthetic pipeline
│   ├── train_relevance.py    # Random Forest vs. Neural Network training scripts
│   └── train_sentiment.py    # VADER Baseline vs. Logistic Regression classifiers
└── models/
    └── .gitkeep              # Destination for trained model artifacts