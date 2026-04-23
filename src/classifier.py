"""
classifier.py
-------------
Text classification for customer complaints.
Models: Logistic Regression, Naive Bayes, Linear SVM.
"""

import os
import pickle
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score


TFIDF_PARAMS = dict(max_features=5000, ngram_range=(1, 2),
                    sublinear_tf=True, stop_words="english")


def build_pipelines() -> dict:
    return {
        "Logistic Regression": Pipeline([
            ("tfidf", TfidfVectorizer(**TFIDF_PARAMS)),
            ("clf",   LogisticRegression(max_iter=1000, C=1.0, random_state=42)),
        ]),
        "Naive Bayes": Pipeline([
            ("tfidf", TfidfVectorizer(**TFIDF_PARAMS)),
            ("clf",   MultinomialNB(alpha=0.5)),
        ]),
        "Linear SVM": Pipeline([
            ("tfidf", TfidfVectorizer(**TFIDF_PARAMS)),
            ("clf",   LinearSVC(max_iter=2000, C=1.0, random_state=42)),
        ]),
    }


def train_and_evaluate(df: pd.DataFrame,
                       text_col: str = "cleaned_text",
                       label_col: str = "category",
                       test_size: float = 0.2) -> dict:
    """Train all models, run 5-fold CV, evaluate on held-out test set."""
    # Force plain numpy string arrays — newer pandas/pyarrow backend
    # returns ChunkedArray objects that break sklearn's indexing.
    X = df[text_col].to_numpy(dtype=str)
    y = df[label_col].to_numpy(dtype=str)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results = {}

    print("\n" + "=" * 60)
    print("MODEL TRAINING & EVALUATION")
    print("=" * 60)

    for name, pipeline in build_pipelines().items():
        print(f"\n[{name}]")
        cv_scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="accuracy")
        print(f"  CV Accuracy : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        print(f"  Test Accuracy: {acc:.4f}")
        print(classification_report(y_test, y_pred, zero_division=1))

        results[name] = {
            "pipeline":    pipeline,
            "cv_mean":     round(cv_scores.mean(), 4),
            "cv_std":      round(cv_scores.std(), 4),
            "test_acc":    round(acc, 4),
            "y_test":      y_test,
            "y_pred":      y_pred,
            "conf_matrix": confusion_matrix(y_test, y_pred),
            "report":      classification_report(y_test, y_pred, output_dict=True, zero_division=1),
            "classes":     list(pipeline.classes_),
        }

    return results


def get_best_model(results: dict) -> tuple:
    """Return (name, pipeline) with highest test accuracy."""
    best = max(results, key=lambda k: results[k]["test_acc"])
    print(f"\n[INFO] Best model: {best} (Acc={results[best]['test_acc']})")
    return best, results[best]["pipeline"]


def save_model(pipeline, model_path: str) -> None:
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    with open(model_path, "wb") as f:
        pickle.dump(pipeline, f)
    print(f"[INFO] Model saved → {model_path}")


def load_model(model_path: str):
    with open(model_path, "rb") as f:
        pipeline = pickle.load(f)
    print(f"[INFO] Model loaded ← {model_path}")
    return pipeline


def predict_category(texts: list, pipeline) -> list:
    """Predict issue category for a list of complaint strings."""
    return list(pipeline.predict(texts))


def predict_with_probabilities(texts: list, pipeline) -> pd.DataFrame:
    """Return DataFrame of per-class probabilities (LR/NB only)."""
    if not hasattr(pipeline.named_steps["clf"], "predict_proba"):
        raise ValueError("Model does not support predict_proba.")
    probs = pipeline.predict_proba(texts)
    df = pd.DataFrame(probs, columns=pipeline.classes_)
    df["predicted_category"] = df.idxmax(axis=1)
    return df


if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from src.data_loader import load_data, preprocess_dataframe

    RAW = os.path.join(os.path.dirname(__file__), "..", "data", "raw", "complaints.csv")
    MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models", "saved_models")

    df = preprocess_dataframe(load_data(RAW))
    results = train_and_evaluate(df)
    best_name, best_pipeline = get_best_model(results)
    save_model(best_pipeline, os.path.join(MODEL_DIR, "best_classifier.pkl"))
