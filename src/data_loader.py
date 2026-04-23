"""
data_loader.py
--------------
Handles loading, cleaning, and preprocessing of customer complaint data.
"""

import pandas as pd
import numpy as np
import re
import string
import os


def load_data(filepath: str) -> pd.DataFrame:
    """Load complaint data from a CSV file."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Data file not found: {filepath}")
    df = pd.read_csv(filepath)
    print(f"[INFO] Loaded {len(df)} complaints from '{filepath}'")
    return df


def clean_text(text: str) -> str:
    """
    Clean a single complaint text string:
    - Lowercase
    - Remove URLs
    - Remove special characters / punctuation
    - Strip extra whitespace
    """
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)          # remove URLs
    text = re.sub(r"[^a-z0-9\s]", " ", text)            # remove punctuation
    text = re.sub(r"\s+", " ", text).strip()             # collapse whitespace
    return text


def preprocess_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply full preprocessing pipeline to the complaints DataFrame.
    Adds a 'cleaned_text' column alongside the original complaint_text.
    """
    df = df.copy()
    df.dropna(subset=["complaint_text"], inplace=True)
    df.drop_duplicates(subset=["complaint_text"], inplace=True)
    df["cleaned_text"] = df["complaint_text"].apply(clean_text)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    print(f"[INFO] Preprocessing done. {len(df)} complaints retained.")
    return df


def save_processed_data(df: pd.DataFrame, output_path: str) -> None:
    """Save the preprocessed DataFrame to CSV."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"[INFO] Processed data saved to '{output_path}'")


if __name__ == "__main__":
    RAW_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "raw", "complaints.csv")
    PROCESSED_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "processed", "complaints_processed.csv")
    df_raw = load_data(RAW_PATH)
    df_clean = preprocess_dataframe(df_raw)
    print(df_clean[["complaint_id", "cleaned_text", "category"]].head())
    save_processed_data(df_clean, PROCESSED_PATH)
