"""
report_generator.py
-------------------
Generates visualizations and a summary report from analysis results.
Charts: category distribution, sentiment distribution, confusion matrix,
        model accuracy comparison, top keywords per category.
"""

import os
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")   # non-interactive backend for saving files
import seaborn as sns
from datetime import datetime

sns.set_theme(style="darkgrid", palette="deep")
CHART_DIR = os.path.join(os.path.dirname(__file__), "..", "reports", "charts")
REPORT_DIR = os.path.join(os.path.dirname(__file__), "..", "reports")


def _ensure_dirs():
    os.makedirs(CHART_DIR, exist_ok=True)
    os.makedirs(REPORT_DIR, exist_ok=True)


# ─────────────────────────────────────────────
# 1. Category Distribution
# ─────────────────────────────────────────────

def plot_category_distribution(df: pd.DataFrame, category_col: str = "category") -> str:
    _ensure_dirs()
    counts = df[category_col].value_counts()
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.barh(counts.index, counts.values,
                   color=sns.color_palette("Set2", len(counts)))
    ax.set_xlabel("Number of Complaints")
    ax.set_title("Complaint Distribution by Category", fontsize=14, fontweight="bold")
    for bar, val in zip(bars, counts.values):
        ax.text(val + 0.1, bar.get_y() + bar.get_height() / 2,
                str(val), va="center", fontsize=10)
    plt.tight_layout()
    path = os.path.join(CHART_DIR, "category_distribution.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[CHART] Saved → {path}")
    return path


# ─────────────────────────────────────────────
# 2. Sentiment Distribution
# ─────────────────────────────────────────────

def plot_sentiment_distribution(df: pd.DataFrame, sentiment_col: str = "final_sentiment") -> str:
    _ensure_dirs()
    counts = df[sentiment_col].value_counts()
    colors = {"Negative": "#e74c3c", "Neutral": "#f39c12", "Positive": "#2ecc71"}
    fig, ax = plt.subplots(figsize=(6, 6))
    wedges, texts, autotexts = ax.pie(
        counts.values,
        labels=counts.index,
        colors=[colors.get(c, "#95a5a6") for c in counts.index],
        autopct="%1.1f%%",
        startangle=140,
        explode=[0.05] * len(counts),
    )
    for t in autotexts:
        t.set_fontsize(11)
    ax.set_title("Overall Sentiment Distribution", fontsize=14, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(CHART_DIR, "sentiment_distribution.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[CHART] Saved → {path}")
    return path


# ─────────────────────────────────────────────
# 3. Sentiment per Category
# ─────────────────────────────────────────────

def plot_sentiment_by_category(df: pd.DataFrame,
                                category_col: str = "category",
                                sentiment_col: str = "final_sentiment") -> str:
    _ensure_dirs()
    pivot = (df.groupby([category_col, sentiment_col])
               .size()
               .unstack(fill_value=0))
    pivot.plot(kind="bar", figsize=(10, 5),
               color=["#2ecc71", "#f39c12", "#e74c3c"][:len(pivot.columns)])
    plt.xlabel("Category")
    plt.ylabel("Count")
    plt.title("Sentiment Breakdown per Issue Category", fontsize=13, fontweight="bold")
    plt.xticks(rotation=30, ha="right")
    plt.legend(title="Sentiment")
    plt.tight_layout()
    path = os.path.join(CHART_DIR, "sentiment_by_category.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"[CHART] Saved → {path}")
    return path


# ─────────────────────────────────────────────
# 4. Confusion Matrix
# ─────────────────────────────────────────────

def plot_confusion_matrix(y_test, y_pred, classes: list, model_name: str = "model") -> str:
    _ensure_dirs()
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y_test, y_pred, labels=classes)
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=classes, yticklabels=classes, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix — {model_name}", fontsize=13, fontweight="bold")
    plt.tight_layout()
    safe_name = model_name.lower().replace(" ", "_")
    path = os.path.join(CHART_DIR, f"confusion_matrix_{safe_name}.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[CHART] Saved → {path}")
    return path


# ─────────────────────────────────────────────
# 5. Model Accuracy Comparison
# ─────────────────────────────────────────────

def plot_model_comparison(results: dict) -> str:
    _ensure_dirs()
    names      = list(results.keys())
    test_accs  = [results[n]["test_acc"] for n in names]
    cv_means   = [results[n]["cv_mean"]  for n in names]

    x = np.arange(len(names))
    width = 0.35
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(x - width / 2, test_accs, width, label="Test Accuracy", color="#3498db")
    ax.bar(x + width / 2, cv_means,  width, label="CV Accuracy",   color="#e67e22")

    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Accuracy")
    ax.set_title("Model Performance Comparison", fontsize=13, fontweight="bold")
    ax.legend()
    for xi, (ta, cv) in enumerate(zip(test_accs, cv_means)):
        ax.text(xi - width / 2, ta + 0.02, f"{ta:.2f}", ha="center", fontsize=9)
        ax.text(xi + width / 2, cv + 0.02, f"{cv:.2f}", ha="center", fontsize=9)
    plt.tight_layout()
    path = os.path.join(CHART_DIR, "model_comparison.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[CHART] Saved → {path}")
    return path


# ─────────────────────────────────────────────
# 6. Top TF-IDF Keywords per Category
# ─────────────────────────────────────────────

def plot_keywords_per_category(category_keywords: dict, top_n: int = 6) -> str:
    _ensure_dirs()
    categories = list(category_keywords.keys())
    n_cats = len(categories)
    fig, axes = plt.subplots(1, n_cats, figsize=(4 * n_cats, 5))
    if n_cats == 1:
        axes = [axes]

    for ax, cat in zip(axes, categories):
        kw_dict = dict(list(category_keywords[cat].items())[:top_n])
        words  = list(kw_dict.keys())
        scores = list(kw_dict.values())
        ax.barh(words[::-1], scores[::-1], color=sns.color_palette("Set1", top_n))
        ax.set_title(cat.replace("_", " ").title(), fontsize=11, fontweight="bold")
        ax.set_xlabel("TF-IDF Score")

    fig.suptitle("Top Keywords per Issue Category", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    path = os.path.join(CHART_DIR, "keywords_per_category.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[CHART] Saved → {path}")
    return path


# ─────────────────────────────────────────────
# 7. Summary Text Report
# ─────────────────────────────────────────────

def generate_summary_report(df: pd.DataFrame,
                             results: dict,
                             best_model_name: str,
                             category_keywords: dict) -> str:
    _ensure_dirs()
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    total = len(df)
    cat_counts = df["category"].value_counts().to_dict()
    sentiment_counts = df["final_sentiment"].value_counts().to_dict()

    lines = [
        "=" * 65,
        "       CUSTOMER COMPLAINT ANALYSIS — SUMMARY REPORT",
        "=" * 65,
        f"Generated : {timestamp}",
        f"Total Complaints Analyzed : {total}",
        "",
        "─" * 65,
        "ISSUE CATEGORY BREAKDOWN",
        "─" * 65,
    ]
    for cat, cnt in sorted(cat_counts.items(), key=lambda x: -x[1]):
        pct = cnt / total * 100
        lines.append(f"  {cat:<25} {cnt:>4} complaints  ({pct:.1f}%)")

    lines += [
        "",
        "─" * 65,
        "OVERALL SENTIMENT DISTRIBUTION",
        "─" * 65,
    ]
    for sent, cnt in sorted(sentiment_counts.items(), key=lambda x: -x[1]):
        pct = cnt / total * 100
        lines.append(f"  {sent:<15} {cnt:>4}  ({pct:.1f}%)")

    lines += [
        "",
        "─" * 65,
        "MODEL PERFORMANCE",
        "─" * 65,
    ]
    for name, res in results.items():
        marker = " ◄ BEST" if name == best_model_name else ""
        lines.append(
            f"  {name:<22} Test={res['test_acc']:.4f}  CV={res['cv_mean']:.4f} ± {res['cv_std']:.4f}{marker}"
        )

    lines += [
        "",
        "─" * 65,
        "TOP KEYWORDS PER CATEGORY",
        "─" * 65,
    ]
    for cat, kws in category_keywords.items():
        top_words = ", ".join(list(kws.keys())[:5])
        lines.append(f"  {cat:<25} → {top_words}")

    lines += ["", "=" * 65, "END OF REPORT", "=" * 65]

    report_text = "\n".join(lines)
    path = os.path.join(REPORT_DIR, "analysis_report.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write(report_text)
    print(f"\n[REPORT] Saved → {path}")
    print(report_text)
    return path
