"""
predict.py
----------
Standalone prediction script — load a saved model and classify new complaints.

Usage:
    python predict.py "I was charged twice on my credit card and need a refund."
    python predict.py --file new_complaints.csv
"""

import sys
import os
import io
import argparse
import pandas as pd

# Force UTF-8 so emoji / Unicode chars work on Windows cp1252 terminals
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))

from src.classifier        import load_model, predict_category
from src.data_loader       import clean_text
from src.sentiment_analysis import get_vader_sentiment

MODEL_PATH = os.path.join(os.path.dirname(__file__),
                          "models", "saved_models", "best_classifier.pkl")

EMOJI_MAP = {
    "billing":          "💳",
    "technical":        "🖥️",
    "shipping":         "📦",
    "customer_service": "📞",
    "product_quality":  "🏷️",
}


def analyze_single(text: str, pipeline) -> None:
    cleaned   = clean_text(text)
    category  = predict_category([cleaned], pipeline)[0]
    sentiment = get_vader_sentiment(text)
    emoji     = EMOJI_MAP.get(category, "❓")

    print("\n" + "─" * 55)
    print(f"  Complaint : {text[:70]}{'...' if len(text) > 70 else ''}")
    print(f"  Category  : {emoji}  {category.replace('_', ' ').title()}")
    print(f"  Sentiment : {sentiment['vader_sentiment']} "
          f"(score: {sentiment['vader_compound']})")
    print("─" * 55)


def analyze_file(filepath: str, pipeline) -> None:
    if not os.path.exists(filepath):
        print(f"[ERROR] File not found: {filepath}")
        sys.exit(1)

    df = pd.read_csv(filepath)
    if "complaint_text" not in df.columns:
        print("[ERROR] CSV must contain a 'complaint_text' column.")
        sys.exit(1)

    df["cleaned_text"]        = df["complaint_text"].apply(clean_text)
    df["predicted_category"]  = predict_category(df["cleaned_text"].tolist(), pipeline)
    df["sentiment"]           = df["complaint_text"].apply(
        lambda t: get_vader_sentiment(t)["vader_sentiment"]
    )

    print("\n" + "=" * 65)
    print("  BATCH PREDICTION RESULTS")
    print("=" * 65)
    print(df[["complaint_text", "predicted_category", "sentiment"]].to_string(index=False))

    out_path = filepath.replace(".csv", "_predictions.csv")
    df.to_csv(out_path, index=False)
    print(f"\n[INFO] Results saved → {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Complaint Category Predictor")
    group  = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("complaint", nargs="?", help="Single complaint text (quoted string)")
    group.add_argument("--file", "-f",          help="Path to CSV file with 'complaint_text' column")
    args = parser.parse_args()

    if not os.path.exists(MODEL_PATH):
        print("[ERROR] No saved model found. Please run main.py first to train the model.")
        sys.exit(1)

    pipeline = load_model(MODEL_PATH)

    if args.file:
        analyze_file(args.file, pipeline)
    elif args.complaint:
        analyze_single(args.complaint, pipeline)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
