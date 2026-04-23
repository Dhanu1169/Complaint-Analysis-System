"""
keyword_extractor.py
--------------------
Extracts important keywords from complaint texts using:
  1. TF-IDF (scikit-learn)
  2. NLTK NLP (POS-tag chunking for noun phrases + named-entity recognition)

NOTE: spaCy was removed because it is incompatible with Python 3.14 (beta)
      due to a pydantic/typing conflict.  NLTK provides equivalent
      noun-phrase chunking with zero extra dependencies.
"""

import re
import pandas as pd
import numpy as np
import nltk
from nltk import pos_tag, word_tokenize
from nltk.tree import Tree

from sklearn.feature_extraction.text import TfidfVectorizer
from collections import Counter


# ─────────────────────────────────────────────
# Ensure Required NLTK Data
# ─────────────────────────────────────────────

def _download_nltk_data():
    """Download required NLTK corpora silently if not already present."""
    packages = [
        ("tokenizers/punkt",            "punkt"),
        ("tokenizers/punkt_tab",        "punkt_tab"),
        ("taggers/averaged_perceptron_tagger", "averaged_perceptron_tagger"),
        ("taggers/averaged_perceptron_tagger_eng", "averaged_perceptron_tagger_eng"),
        ("corpora/stopwords",           "stopwords"),
    ]
    for path, pkg in packages:
        try:
            nltk.data.find(path)
        except LookupError:
            print(f"[INFO] Downloading NLTK data: {pkg}")
            nltk.download(pkg, quiet=True)


_download_nltk_data()


# ─────────────────────────────────────────────
# Compatibility shim — keep main.py unchanged
# ─────────────────────────────────────────────

def load_spacy_model(model_name: str = "en_core_web_sm"):
    """
    Compatibility stub — returns a sentinel value.
    The 'nlp' object is now unused; NLTK is used internally.
    """
    print("[INFO] NLTK-based extractor active (spaCy replaced for Python 3.14 compat).")
    return "nltk"   # sentinel; passed through but never called directly


# ─────────────────────────────────────────────
# TF-IDF Keyword Extraction
# ─────────────────────────────────────────────

def extract_tfidf_keywords(texts: list, top_n: int = 10,
                            ngram_range: tuple = (1, 2)) -> dict:
    """
    Extract top-N TF-IDF keywords/phrases from a corpus.

    Parameters
    ----------
    texts      : list of cleaned complaint strings
    top_n      : number of top keywords to return
    ngram_range: unigrams + bigrams by default

    Returns
    -------
    dict mapping keyword → average TF-IDF score
    """
    vectorizer = TfidfVectorizer(
        max_features=500,
        stop_words="english",
        ngram_range=ngram_range,
        sublinear_tf=True,
    )
    tfidf_matrix = vectorizer.fit_transform(texts)
    feature_names = vectorizer.get_feature_names_out()
    mean_scores = np.asarray(tfidf_matrix.mean(axis=0)).flatten()

    sorted_idx = mean_scores.argsort()[::-1][:top_n]
    keywords = {feature_names[i]: round(float(mean_scores[i]), 4)
                for i in sorted_idx}
    return keywords


def extract_tfidf_per_category(df: pd.DataFrame,
                                text_col: str = "cleaned_text",
                                category_col: str = "category",
                                top_n: int = 8) -> dict:
    """Extract TF-IDF keywords per issue category."""
    category_keywords = {}
    for category in df[category_col].unique():
        subset = df[df[category_col] == category][text_col].tolist()
        if len(subset) < 2:
            continue
        keywords = extract_tfidf_keywords(subset, top_n=top_n)
        category_keywords[category] = keywords
        print(f"  [{category}] top keywords: {list(keywords.keys())[:5]}")
    return category_keywords


# ─────────────────────────────────────────────
# NLTK NLP Extraction (Noun Chunks + NE)
# ─────────────────────────────────────────────

def _extract_noun_phrases_nltk(text: str) -> list:
    """
    Extract noun phrases using a simple POS-tag grammar rule.
    Grammar: NP → {<DT>?<JJ>*<NN.*>+}
    """
    grammar = r"NP: {<DT>?<JJ>*<NN.*>+}"
    cp = nltk.RegexpParser(grammar)
    tokens = word_tokenize(text)
    tagged  = pos_tag(tokens)
    tree    = cp.parse(tagged)

    phrases = []
    for subtree in tree:
        if isinstance(subtree, Tree) and subtree.label() == "NP":
            phrase = " ".join(word for word, tag in subtree.leaves())
            if len(phrase) > 2:
                phrases.append(phrase.lower())
    return phrases


def _extract_entities_nltk(text: str) -> dict:
    """
    Lightweight regex-based entity extractor — no heavy model needed.
    Detects MONEY, DATE, and CAPITALIZED (proper noun) patterns.
    """
    entities: dict = {}

    # Money amounts: $10, $10.99, USD 50
    money = re.findall(r'\$\d+(?:\.\d{1,2})?|\b\d+(?:\.\d{1,2})?\s*(?:USD|EUR|GBP)\b', text)
    if money:
        entities["MONEY"] = money

    # Dates: Jan 5, 2024 / 01/05/2024 / 2024-01-05
    dates = re.findall(
        r'\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,2},?\s+\d{4}\b'
        r'|\b\d{1,2}[/\-]\d{1,2}[/\-]\d{2,4}\b'
        r'|\b\d{4}[/\-]\d{2}[/\-]\d{2}\b',
        text
    )
    if dates:
        entities["DATE"] = dates

    # Capitalized proper-noun sequences (likely names / orgs)
    proper = re.findall(r'\b(?:[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)\b', text)
    if proper:
        entities["PERSON_ORG"] = proper

    return entities


def extract_spacy_keywords(text: str, nlp) -> dict:
    """
    Drop-in replacement for the original spaCy-based extractor.
    Uses NLTK internally; the 'nlp' argument is ignored.

    Returns
    -------
    dict with 'entities' and 'noun_phrases' — identical schema to before.
    """
    noun_phrases = _extract_noun_phrases_nltk(text)
    entities     = _extract_entities_nltk(text)
    return {"entities": entities, "noun_phrases": noun_phrases}


def extract_spacy_keywords_dataframe(df: pd.DataFrame,
                                     nlp,
                                     text_col: str = "complaint_text") -> pd.DataFrame:
    """
    Apply NLTK-based extraction to the full DataFrame.
    Adds 'entities' and 'noun_phrases' columns (same as before).
    """
    df = df.copy()
    results = df[text_col].apply(lambda t: extract_spacy_keywords(t, nlp))
    df["entities"]     = results.apply(lambda r: r["entities"])
    df["noun_phrases"] = results.apply(lambda r: r["noun_phrases"])
    print("[INFO] NLTK keyword extraction complete.")
    return df


def top_noun_phrases_overall(df: pd.DataFrame, top_n: int = 20) -> list:
    """Return the most frequent noun phrases across all complaints."""
    all_phrases = [phrase for phrases in df["noun_phrases"] for phrase in phrases]
    counter = Counter(all_phrases)
    return counter.most_common(top_n)


# ─────────────────────────────────────────────
# Quick Standalone Test
# ─────────────────────────────────────────────

if __name__ == "__main__":
    nlp = load_spacy_model()

    sample = ("My credit card was charged twice. "
              "I called customer service but they refused to refund me.")
    result = extract_spacy_keywords(sample, nlp)
    print("\nEntities   :", result["entities"])
    print("Noun Chunks:", result["noun_phrases"])

    corpus = [
        "credit card charged twice refund not processed",
        "app crash login issue technical error",
        "shipping delayed package not received tracking number",
        "rude customer service agent no resolution",
        "product quality poor broken defective",
    ]
    print("\nTF-IDF Keywords (corpus-level):")
    keywords = extract_tfidf_keywords(corpus, top_n=10)
    for kw, score in keywords.items():
        print(f"  {kw}: {score}")
