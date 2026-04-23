"""
exploration.py
--------------
Interactive exploration script — mirrors what a Jupyter notebook would do.
Run cell-by-cell by executing sections manually, or run the whole file.

Equivalent to: notebooks/complaint_analysis_exploration.ipynb
"""

# ═══════════════════════════════════════════════════════════════
# CELL 1 — Imports & Setup
# ═══════════════════════════════════════════════════════════════
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter

sns.set_theme(style="darkgrid", palette="deep")
print("✅ Imports OK")

# ═══════════════════════════════════════════════════════════════
# CELL 2 — Load Raw Data
# ═══════════════════════════════════════════════════════════════
from src.data_loader import load_data, preprocess_dataframe

RAW_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "raw", "complaints.csv")
df_raw   = load_data(RAW_PATH)

print(f"\nShape  : {df_raw.shape}")
print(f"Columns: {list(df_raw.columns)}")
print(f"\nFirst 3 rows:")
print(df_raw.head(3).to_string())

# ═══════════════════════════════════════════════════════════════
# CELL 3 — Preprocess
# ═══════════════════════════════════════════════════════════════
df = preprocess_dataframe(df_raw)
print("\nCategory counts:")
print(df["category"].value_counts())

# ═══════════════════════════════════════════════════════════════
# CELL 4 — Visualize Category Distribution
# ═══════════════════════════════════════════════════════════════
plt.figure(figsize=(8, 4))
df["category"].value_counts().plot(kind="bar", color=sns.color_palette("Set2", 5))
plt.title("Complaint Category Distribution")
plt.xlabel("Category")
plt.ylabel("Count")
plt.xticks(rotation=30, ha="right")
plt.tight_layout()
plt.savefig(os.path.join(os.path.dirname(__file__), "category_dist_notebook.png"), dpi=120)
plt.show()
print("✅ Chart saved")

# ═══════════════════════════════════════════════════════════════
# CELL 5 — Sentiment Analysis
# ═══════════════════════════════════════════════════════════════
from src.sentiment_analysis import analyze_sentiment_dataframe

df_sent = analyze_sentiment_dataframe(df, text_col="complaint_text")
print("\nSentiment distribution:")
print(df_sent["final_sentiment"].value_counts())
print("\nAverage VADER compound score per category:")
print(df_sent.groupby("category")["vader_compound"].mean().round(3))

# ═══════════════════════════════════════════════════════════════
# CELL 6 — Keyword Extraction (TF-IDF)
# ═══════════════════════════════════════════════════════════════
from src.keyword_extractor import extract_tfidf_per_category

print("\nTF-IDF Keywords per Category:")
cat_kws = extract_tfidf_per_category(df_sent, top_n=6)
for cat, kws in cat_kws.items():
    print(f"\n  [{cat}]")
    for word, score in kws.items():
        print(f"    {word:<25} {score}")

# ═══════════════════════════════════════════════════════════════
# CELL 7 — spaCy Named Entities
# ═══════════════════════════════════════════════════════════════
from src.keyword_extractor import load_spacy_model, extract_spacy_keywords_dataframe, top_noun_phrases_overall

nlp = load_spacy_model("en_core_web_sm")
df_spacy = extract_spacy_keywords_dataframe(df_sent, nlp)

print("\nTop 15 Noun Phrases Overall:")
for phrase, freq in top_noun_phrases_overall(df_spacy, top_n=15):
    print(f"  {phrase:<30} {freq}x")

# ═══════════════════════════════════════════════════════════════
# CELL 8 — Train Classifiers & Compare
# ═══════════════════════════════════════════════════════════════
from src.classifier import train_and_evaluate, get_best_model

results = train_and_evaluate(df_spacy, text_col="cleaned_text", label_col="category")
best_name, best_pipeline = get_best_model(results)

# Summary table
print("\nModel Comparison:")
print(f"{'Model':<22} {'Test Acc':>10} {'CV Mean':>10} {'CV Std':>10}")
print("─" * 55)
for name, r in results.items():
    marker = " ◄" if name == best_name else ""
    print(f"{name:<22} {r['test_acc']:>10.4f} {r['cv_mean']:>10.4f} {r['cv_std']:>10.4f}{marker}")

# ═══════════════════════════════════════════════════════════════
# CELL 9 — Confusion Matrix (Best Model)
# ═══════════════════════════════════════════════════════════════
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

best_res = results[best_name]
cm = confusion_matrix(best_res["y_test"], best_res["y_pred"], labels=best_res["classes"])

fig, ax = plt.subplots(figsize=(7, 5))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=best_res["classes"])
disp.plot(ax=ax, colorbar=False, cmap="Blues")
ax.set_title(f"Confusion Matrix — {best_name}")
plt.tight_layout()
plt.savefig(os.path.join(os.path.dirname(__file__), "confusion_matrix_notebook.png"), dpi=120)
plt.show()
print("✅ Confusion matrix saved")

# ═══════════════════════════════════════════════════════════════
# CELL 10 — Live Prediction Demo
# ═══════════════════════════════════════════════════════════════
from src.classifier import predict_category
from src.data_loader import clean_text as ct

test_cases = [
    "I was billed twice and need an urgent refund!",
    "The app crashes every time I try to open it.",
    "My package arrived broken and damaged.",
    "The support agent was extremely rude to me.",
    "The product quality is terrible, it broke in one day.",
]

print("\n🔍 Live Prediction Demo:")
print("─" * 55)
for complaint in test_cases:
    pred = predict_category([ct(complaint)], best_pipeline)[0]
    print(f"  Input : {complaint[:55]}...")
    print(f"  Label : {pred}\n")

print("✅ Exploration complete!")
