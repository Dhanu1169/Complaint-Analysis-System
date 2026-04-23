# 📊 Complaint Analysis System

An end-to-end NLP project that automatically analyzes customer complaints,
classifies them into issue categories, performs sentiment analysis, and
extracts key themes — then generates a visual report.

---

## 🗂️ Project Structure

```
complaint_analysis_system/
├── data/
│   ├── raw/                   # Original complaint CSV
│   └── processed/             # Cleaned/preprocessed CSV
├── models/
│   └── saved_models/          # Trained model pickle files
├── notebooks/                 # Jupyter exploration notebook
├── reports/
│   ├── charts/                # PNG charts
│   └── analysis_report.txt    # Generated text report
├── src/
│   ├── __init__.py
│   ├── data_loader.py         # Load & clean data
│   ├── sentiment_analysis.py  # VADER + TextBlob sentiment
│   ├── keyword_extractor.py   # TF-IDF + spaCy keywords
│   ├── classifier.py          # LR / NaiveBayes / SVM models
│   └── report_generator.py    # Charts + summary report
├── tests/
│   └── test_all.py            # Pytest unit tests
├── main.py                    # ← Run this entry point
└── requirements.txt
```

---

## ⚙️ Setup & Installation

### 1. Create a virtual environment (recommended)
```bash
python -m venv venv
venv\Scripts\activate        # Windows
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Download spaCy model
```bash
python -m spacy download en_core_web_sm
```

### 4. Download NLTK / TextBlob data
```bash
python -c "import nltk; nltk.download('punkt')"
python -c "from textblob import download_corpora; download_corpora()"
```

---

## 🚀 Running the Project

```bash
cd complaint_analysis_system
python main.py
```

This will run the full pipeline:

| Step | Task |
|------|------|
| 1 | Load & preprocess `data/raw/complaints.csv` |
| 2 | Sentiment analysis (VADER + TextBlob) |
| 3 | Keyword extraction (TF-IDF + spaCy) |
| 4 | Train & evaluate 3 classifiers (LR, NB, SVM) |
| 5 | Generate charts + text report in `reports/` |
| 6 | Interactive prediction demo |

---

## 🧪 Running Tests

```bash
pytest tests/test_all.py -v
```

---

## 📈 Output

After running `main.py`, check the `reports/` folder:

- `analysis_report.txt` — Full text summary
- `charts/category_distribution.png`
- `charts/sentiment_distribution.png`
- `charts/sentiment_by_category.png`
- `charts/model_comparison.png`
- `charts/keywords_per_category.png`
- `charts/confusion_matrix_<model>.png`

---

## 🧠 NLP Techniques Used

| Technique | Library | Purpose |
|-----------|---------|---------|
| Text Preprocessing | Python (regex) | Clean raw complaint text |
| Sentiment Analysis | VADER, TextBlob | Positive / Neutral / Negative labelling |
| Keyword Extraction | TF-IDF (scikit-learn) | Most important words per category |
| Named Entity Recognition | spaCy | Entities (money, dates, orgs) |
| Text Classification | scikit-learn | Auto-categorize complaints |

---

## 📋 Issue Categories

| Category | Description |
|----------|-------------|
| `billing` | Payment, refund, overcharge issues |
| `technical` | App crashes, login errors, website bugs |
| `shipping` | Delivery delays, lost/wrong packages |
| `customer_service` | Agent behavior, wait times, no resolution |
| `product_quality` | Defective, misleading, or poor quality products |

---

## 📦 Tools & Libraries

- **Python 3.8+**
- **scikit-learn** — TF-IDF vectorization, classifiers
- **spaCy** — NLP pipeline, NER, noun chunks
- **VADER** — Rule-based sentiment scoring
- **TextBlob** — Lexicon-based sentiment & polarity
- **pandas / numpy** — Data handling
- **matplotlib / seaborn** — Visualization
- **pytest** — Unit testing
