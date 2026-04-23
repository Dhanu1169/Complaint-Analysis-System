"""
test_all.py
-----------
Unit tests for the Complaint Analysis System.
Run: pytest tests/test_all.py -v
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
import pandas as pd
from src.data_loader       import clean_text, preprocess_dataframe
from src.sentiment_analysis import get_vader_sentiment, get_textblob_sentiment
from src.classifier        import build_pipelines, predict_category


# ────────────────────────────────────────
# Data Loader Tests
# ────────────────────────────────────────

class TestDataLoader:

    def test_clean_text_lowercase(self):
        assert clean_text("HELLO WORLD") == "hello world"

    def test_clean_text_removes_punctuation(self):
        result = clean_text("Hello, World! How's it going?")
        assert "," not in result and "!" not in result and "?" not in result

    def test_clean_text_removes_url(self):
        result = clean_text("Visit https://example.com for help")
        assert "http" not in result

    def test_clean_text_handles_empty(self):
        assert clean_text("") == ""

    def test_clean_text_handles_none(self):
        assert clean_text(None) == ""

    def test_preprocess_drops_duplicates(self):
        df = pd.DataFrame({
            "complaint_id":   [1, 2],
            "complaint_text": ["same text", "same text"],
            "category":       ["billing", "billing"],
            "date":           ["2024-01-01", "2024-01-02"],
        })
        result = preprocess_dataframe(df)
        assert len(result) == 1

    def test_preprocess_adds_cleaned_text(self):
        df = pd.DataFrame({
            "complaint_id":   [1],
            "complaint_text": ["I want a REFUND!"],
            "category":       ["billing"],
            "date":           ["2024-01-01"],
        })
        result = preprocess_dataframe(df)
        assert "cleaned_text" in result.columns
        assert result["cleaned_text"].iloc[0] == "i want a refund"


# ────────────────────────────────────────
# Sentiment Analysis Tests
# ────────────────────────────────────────

class TestSentimentAnalysis:

    def test_vader_negative_complaint(self):
        text = "This is absolutely terrible! I am furious and want a refund!"
        result = get_vader_sentiment(text)
        assert result["vader_sentiment"] == "Negative"
        assert result["vader_compound"] < 0

    def test_vader_positive_text(self):
        text = "Excellent service! Everything was perfect and I am very happy."
        result = get_vader_sentiment(text)
        assert result["vader_sentiment"] == "Positive"
        assert result["vader_compound"] > 0

    def test_vader_returns_required_keys(self):
        result = get_vader_sentiment("Some text here")
        assert all(k in result for k in
                   ["vader_compound", "vader_sentiment", "vader_pos", "vader_neu", "vader_neg"])

    def test_textblob_negative_complaint(self):
        text = "Horrible product. Absolutely awful quality. Very disappointed."
        result = get_textblob_sentiment(text)
        assert result["tb_sentiment"] == "Negative"

    def test_textblob_returns_required_keys(self):
        result = get_textblob_sentiment("Some text here")
        assert all(k in result for k in ["tb_polarity", "tb_subjectivity", "tb_sentiment"])

    def test_sentiment_score_range(self):
        result = get_vader_sentiment("I hate this product so much")
        assert -1.0 <= result["vader_compound"] <= 1.0


# ────────────────────────────────────────
# Classifier Tests
# ────────────────────────────────────────

class TestClassifier:

    @pytest.fixture
    def sample_df(self):
        """Minimal labelled dataset for training."""
        data = {
            "cleaned_text": [
                "credit card charged twice refund needed",
                "subscription charged without notice billing error",
                "app crashes every time cannot login",
                "website slow error checkout page",
                "package not arrived tracking number wrong",
                "wrong item shipped delivery damaged",
                "agent rude unhelpful customer service",
                "waited 45 minutes on hold no help",
                "product broken defective poor quality",
                "battery life terrible stopped working",
            ],
            "category": [
                "billing", "billing",
                "technical", "technical",
                "shipping", "shipping",
                "customer_service", "customer_service",
                "product_quality", "product_quality",
            ],
        }
        return pd.DataFrame(data)

    def test_build_pipelines_returns_three_models(self):
        pipelines = build_pipelines()
        assert len(pipelines) == 3

    def test_predict_category_returns_list(self, sample_df):
        pipeline = build_pipelines()["Logistic Regression"]
        pipeline.fit(sample_df["cleaned_text"], sample_df["category"])
        preds = predict_category(["my order never arrived"], pipeline)
        assert isinstance(preds, list)
        assert len(preds) == 1

    def test_predict_category_valid_label(self, sample_df):
        pipeline = build_pipelines()["Logistic Regression"]
        pipeline.fit(sample_df["cleaned_text"], sample_df["category"])
        valid_labels = {"billing", "technical", "shipping", "customer_service", "product_quality"}
        preds = predict_category(["app keeps crashing on my phone"], pipeline)
        assert preds[0] in valid_labels

    def test_all_pipelines_fit_without_error(self, sample_df):
        for name, pipeline in build_pipelines().items():
            try:
                pipeline.fit(sample_df["cleaned_text"], sample_df["category"])
            except Exception as e:
                pytest.fail(f"{name} raised an exception: {e}")
