"""
main.py
-------
Entry point for the Complaint Analysis System.
Orchestrates: data loading → preprocessing → sentiment analysis
              → keyword extraction → classification → report generation.
"""

import os
import sys
import io

# Force UTF-8 output so box-drawing chars work on Windows cp1252 terminals
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

# Make sure src/ is importable when running from project root
sys.path.insert(0, os.path.dirname(__file__))

from src.data_loader        import load_data, preprocess_dataframe, save_processed_data
from src.sentiment_analysis import analyze_sentiment_dataframe
from src.keyword_extractor  import (load_spacy_model,
                                     extract_tfidf_per_category,
                                     extract_spacy_keywords_dataframe,
                                     top_noun_phrases_overall)
from src.classifier         import (train_and_evaluate, get_best_model,
                                     save_model, predict_category)
from src.report_generator   import (plot_category_distribution,
                                     plot_sentiment_distribution,
                                     plot_sentiment_by_category,
                                     plot_confusion_matrix,
                                     plot_model_comparison,
                                     plot_keywords_per_category,
                                     generate_summary_report)

# ─────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────
BASE_DIR        = os.path.dirname(__file__)
RAW_DATA_PATH   = os.path.join(BASE_DIR, "data", "raw",       "complaints.csv")
PROC_DATA_PATH  = os.path.join(BASE_DIR, "data", "processed", "complaints_processed.csv")
MODEL_SAVE_PATH = os.path.join(BASE_DIR, "models", "saved_models", "best_classifier.pkl")


def main():
    print("\n" + "╔" + "═" * 58 + "╗")
    print("║        COMPLAINT ANALYSIS SYSTEM — STARTING          ║")
    print("╚" + "═" * 58 + "╝\n")

    # ── STEP 1: Load & Preprocess ────────────────────────────
    print("▶ STEP 1: Loading and preprocessing data...")
    df_raw   = load_data(RAW_DATA_PATH)
    df_clean = preprocess_dataframe(df_raw)
    save_processed_data(df_clean, PROC_DATA_PATH)

    # ── STEP 2: Sentiment Analysis ───────────────────────────
    print("\n▶ STEP 2: Running sentiment analysis...")
    df_sentiment = analyze_sentiment_dataframe(df_clean, text_col="complaint_text")

    # ── STEP 3: Keyword Extraction ───────────────────────────
    print("\n▶ STEP 3: Extracting keywords...")
    nlp = load_spacy_model("en_core_web_sm")
    df_full = extract_spacy_keywords_dataframe(df_sentiment, nlp, text_col="complaint_text")

    category_keywords = extract_tfidf_per_category(
        df_full, text_col="cleaned_text", category_col="category", top_n=8
    )

    print("\n  Top Noun Phrases (overall):")
    for phrase, freq in top_noun_phrases_overall(df_full, top_n=10):
        print(f"    '{phrase}'  →  {freq}x")

    # ── STEP 4: Classification ───────────────────────────────
    print("\n▶ STEP 4: Training & evaluating classifiers...")
    results = train_and_evaluate(df_full, text_col="cleaned_text", label_col="category")
    best_name, best_pipeline = get_best_model(results)
    save_model(best_pipeline, MODEL_SAVE_PATH)

    # Add predictions to full dataframe
    df_full["predicted_category"] = predict_category(
        df_full["cleaned_text"].tolist(), best_pipeline
    )

    # ── STEP 5: Report Generation ────────────────────────────
    print("\n▶ STEP 5: Generating charts and report...")
    plot_category_distribution(df_full)
    plot_sentiment_distribution(df_full)
    plot_sentiment_by_category(df_full)
    plot_model_comparison(results)
    plot_keywords_per_category(category_keywords)

    # Confusion matrix for the best model
    best_res = results[best_name]
    plot_confusion_matrix(
        best_res["y_test"], best_res["y_pred"],
        best_res["classes"], model_name=best_name
    )

    generate_summary_report(df_full, results, best_name, category_keywords)

    # ── STEP 6: Interactive Demo ─────────────────────────────
    print("\n▶ STEP 6: Interactive Prediction Demo")
    print("─" * 55)
    demo_complaints = [
        "I was charged twice on my credit card and need a refund immediately.",
        "The mobile app crashes every time I open it on my phone.",
        "My package never arrived. Tracking shows delivered but nothing received.",
        "The customer service agent was very rude and unhelpful.",
        "The product stopped working after just one week of use.",
    ]
    preds = predict_category(demo_complaints, best_pipeline)
    for complaint, pred in zip(demo_complaints, preds):
        print(f"  Complaint : {complaint[:60]}...")
        print(f"  Category  : {pred}\n")

    print("╔" + "═" * 58 + "╗")
    print("║          ANALYSIS COMPLETE — Check reports/ folder   ║")
    print("╚" + "═" * 58 + "╝\n")


if __name__ == "__main__":
    main()
