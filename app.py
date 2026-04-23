"""
app.py
------
Streamlit demo for the Complaint Analysis System.
Run: streamlit run app.py
"""

import os
import sys
import streamlit as st
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))

from src.data_loader        import clean_text
from src.sentiment_analysis import get_vader_sentiment, get_textblob_sentiment
from src.classifier         import load_model

# ── Page Config ──────────────────────────────────────────────
st.set_page_config(
    page_title="Complaint Analysis System",
    page_icon="📊",
    layout="centered",
)

# ── Load Model ───────────────────────────────────────────────
MODEL_PATH = os.path.join(os.path.dirname(__file__),
                          "models", "saved_models", "best_classifier.pkl")

@st.cache_resource
def load_pipeline():
    if not os.path.exists(MODEL_PATH):
        return None
    return load_model(MODEL_PATH)

pipeline = load_pipeline()

# ── Category Emoji Map ────────────────────────────────────────
EMOJI = {
    "billing":          "💳 Billing",
    "technical":        "🖥️ Technical",
    "shipping":         "📦 Shipping",
    "customer_service": "📞 Customer Service",
    "product_quality":  "🏷️ Product Quality",
}

SENTIMENT_COLOR = {
    "Positive": "🟢",
    "Neutral":  "🟡",
    "Negative": "🔴",
}

# ── Header ────────────────────────────────────────────────────
st.title("📊 Complaint Analysis System")
st.markdown(
    "> *Automatically classify customer complaints using NLP — "
    "powered by TF-IDF + Naive Bayes.*"
)
st.markdown("---")

# ── Model Status ──────────────────────────────────────────────
if pipeline is None:
    st.error("⚠️ No trained model found. Please run `python main.py` first to train the model.")
    st.stop()
else:
    st.success("✅ Model loaded successfully (Best: Naive Bayes — 75% accuracy)")

# ── Single Complaint Demo ─────────────────────────────────────
st.subheader("🔍 Predict a Single Complaint")

complaint_input = st.text_area(
    "Enter your complaint below:",
    placeholder="e.g. My order was delayed and not delivered after 2 weeks...",
    height=120,
)

if st.button("🚀 Analyse Complaint", use_container_width=True):
    if complaint_input.strip() == "":
        st.warning("Please enter a complaint to analyse.")
    else:
        cleaned   = clean_text(complaint_input)
        category  = pipeline.predict([cleaned])[0]
        vader     = get_vader_sentiment(complaint_input)
        textblob  = get_textblob_sentiment(complaint_input)

        col1, col2, col3 = st.columns(3)
        col1.metric("📂 Category",  EMOJI.get(category, category))
        col2.metric("😊 Sentiment", SENTIMENT_COLOR[vader["vader_sentiment"]] + " " + vader["vader_sentiment"])
        col3.metric("📈 VADER Score", vader["vader_compound"])

        st.markdown("#### 📋 Detailed Results")
        st.table(pd.DataFrame({
            "Field":  ["Original Text", "Cleaned Text", "Category",
                       "VADER Sentiment", "VADER Score",
                       "TextBlob Sentiment", "TextBlob Polarity"],
            "Value":  [complaint_input[:80] + "..." if len(complaint_input) > 80 else complaint_input,
                       cleaned[:80],
                       EMOJI.get(category, category),
                       vader["vader_sentiment"],
                       vader["vader_compound"],
                       textblob["tb_sentiment"],
                       textblob["tb_polarity"]],
        }))

st.markdown("---")

# ── Batch CSV Upload ──────────────────────────────────────────
st.subheader("📁 Batch Prediction from CSV")
uploaded = st.file_uploader("Upload a CSV with a `complaint_text` column:", type=["csv"])

if uploaded:
    df = pd.read_csv(uploaded)
    if "complaint_text" not in df.columns:
        st.error("CSV must have a `complaint_text` column.")
    else:
        df["cleaned_text"]       = df["complaint_text"].apply(clean_text)
        df["predicted_category"] = pipeline.predict(df["cleaned_text"].tolist())
        df["sentiment"]          = df["complaint_text"].apply(
            lambda t: get_vader_sentiment(t)["vader_sentiment"]
        )
        st.dataframe(df[["complaint_text", "predicted_category", "sentiment"]])
        csv_out = df.to_csv(index=False).encode("utf-8")
        st.download_button("⬇️ Download Results", csv_out,
                           "predictions.csv", "text/csv")

st.markdown("---")

# ── About ─────────────────────────────────────────────────────
st.subheader("ℹ️ About This System")
st.markdown("""
| Feature | Detail |
|---------|--------|
| **Dataset** | 40 complaints (demo) — designed to scale to real-world data |
| **NLP Technique** | TF-IDF for advanced feature representation |
| **Models Trained** | Logistic Regression, Naive Bayes, Linear SVM |
| **Best Model** | Naive Bayes (75% accuracy on test set) |
| **Sentiment** | VADER + TextBlob dual analysis |
| **Output** | Charts, text report, saved model |

> *"This system can help companies automatically analyze customer complaints,
> identify major issues, and improve customer satisfaction using NLP."*
""")
