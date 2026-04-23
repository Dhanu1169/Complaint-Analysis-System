"""
sentiment_analysis.py
---------------------
Performs sentiment analysis on complaint texts using VADER and TextBlob.
Labels each complaint as Positive, Neutral, or Negative.
"""

import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from textblob import TextBlob


# ─────────────────────────────────────────────
# VADER-based Sentiment
# ─────────────────────────────────────────────

def get_vader_sentiment(text: str) -> dict:
    """
    Returns VADER compound score and sentiment label for a text.
    Compound score: -1 (most negative) to +1 (most positive)
      >= 0.05  → Positive
      <= -0.05 → Negative
      else     → Neutral
    """
    analyzer = SentimentIntensityAnalyzer()
    scores = analyzer.polarity_scores(text)
    compound = scores["compound"]

    if compound >= 0.05:
        label = "Positive"
    elif compound <= -0.05:
        label = "Negative"
    else:
        label = "Neutral"

    return {
        "vader_compound": round(compound, 4),
        "vader_sentiment": label,
        "vader_pos": round(scores["pos"], 4),
        "vader_neu": round(scores["neu"], 4),
        "vader_neg": round(scores["neg"], 4),
    }


# ─────────────────────────────────────────────
# TextBlob-based Sentiment
# ─────────────────────────────────────────────

def get_textblob_sentiment(text: str) -> dict:
    """
    Returns TextBlob polarity and subjectivity scores.
    Polarity: -1 to +1
    Subjectivity: 0 (objective) to 1 (subjective)
    """
    blob = TextBlob(text)
    polarity = round(blob.sentiment.polarity, 4)
    subjectivity = round(blob.sentiment.subjectivity, 4)

    if polarity > 0.05:
        label = "Positive"
    elif polarity < -0.05:
        label = "Negative"
    else:
        label = "Neutral"

    return {
        "tb_polarity": polarity,
        "tb_subjectivity": subjectivity,
        "tb_sentiment": label,
    }


# ─────────────────────────────────────────────
# Apply to Full DataFrame
# ─────────────────────────────────────────────

def analyze_sentiment_dataframe(df: pd.DataFrame, text_col: str = "complaint_text") -> pd.DataFrame:
    """
    Applies VADER and TextBlob sentiment analysis to each row.
    Adds new columns for scores and labels.
    """
    df = df.copy()

    vader_results = df[text_col].apply(get_vader_sentiment).apply(pd.Series)
    tb_results    = df[text_col].apply(get_textblob_sentiment).apply(pd.Series)

    df = pd.concat([df, vader_results, tb_results], axis=1)

    # Final combined sentiment label (VADER takes priority)
    df["final_sentiment"] = df["vader_sentiment"]

    print("[INFO] Sentiment analysis complete.")
    print(df["final_sentiment"].value_counts())
    return df


# ─────────────────────────────────────────────
# Quick standalone test
# ─────────────────────────────────────────────

if __name__ == "__main__":
    samples = [
        "I am extremely angry! My order never arrived and no one is helping me.",
        "The package arrived on time and everything looks great!",
        "The product is okay, nothing special.",
    ]
    for s in samples:
        v = get_vader_sentiment(s)
        t = get_textblob_sentiment(s)
        print(f"\nText : {s[:60]}...")
        print(f"VADER: {v['vader_sentiment']} (compound={v['vader_compound']})")
        print(f"TextBlob: {t['tb_sentiment']} (polarity={t['tb_polarity']})")
