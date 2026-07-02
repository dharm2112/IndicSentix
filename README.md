# IndicSentix — Indic Language Sentiment Analysis

IndicSentix is a robust multilingual NLP system fine-tuned for Indian language sentiment analysis. It benchmarks four transformer models — **IndicBERT v2**, **MuRIL**, **mBERT**, and **XLM-R** — on the `ai4bharat/IndicSentiment` dataset covering **13 Indian languages**.

The fine-tuned IndicBERT v2 model achieves **93.24% accuracy** on the held-out multilingual test set.

---

## 📁 Project Structure

```
IndicSentix/
│
├── data/
│   ├── raw/                        # Raw dataset files (JSON)
│   └── processed/                  # Preprocessed / tokenized data
│
├── notebooks/
│   ├── data_analysis.ipynb         # EDA and dataset exploration
│   ├── baseline_model.ipynb        # TF-IDF + Logistic Regression experiments
│   ├── transformer_model.ipynb     # IndicBERT fine-tuning experiments
│   └── Week5_Multilingual_CodeMixed.ipynb  # Code-mixed & multilingual analysis
│
├── src/
│   ├── __init__.py
│   ├── preprocessing.py            # Text cleaning and label mapping utilities
│   ├── dataset.py                  # Dataset loading and tokenization helpers
│   ├── utils.py                    # Metrics, inference timing, report generation
│   ├── train_baseline.py           # Train TF-IDF + Logistic Regression baseline
│   ├── train_indicbert.py          # Fine-tune IndicBERT v2 for sentiment
│   └── compare_models.py           # Benchmark all 4 transformer models
│
├── models/
│   ├── baseline/                   # saved_model.pkl + vectorizer.pkl
│   ├── indicbert/                  # Fine-tuned IndicBERT v2 weights
│   ├── muril/                      # Fine-tuned MuRIL weights
│   ├── mbert/                      # Fine-tuned mBERT weights
│   └── xlmr/                       # Fine-tuned XLM-R weights
│
├── results/
│   ├── baseline/                   # Baseline evaluation outputs
│   ├── indicbert/                  # IndicBERT training checkpoints & logs
│   ├── muril/                      # MuRIL training logs
│   ├── mbert/                      # mBERT training logs
│   └── xlmr/                       # XLM-R training logs
│
├── app/
│   └── app.py                      # Streamlit web app (IndicBERT inference)
│
├── reports/
│   ├── model_comparison.md         # Full 4-model benchmark comparison table
│   ├── model_comparison.csv        # Raw benchmark metrics (CSV)
│   ├── Final_Report.md             # Project final report
│   └── Presentation.md             # Slide deck outline
│
├── screenshots/                    # App screenshots and demo images
│
├── README.md
├── requirements.txt
├── .gitignore
└── LICENSE
```

---

## 🚀 Getting Started

### 1. Installation

```bash
pip install -r requirements.txt
```

### 2. Train the Models

**Baseline (TF-IDF + Logistic Regression):**
```bash
python src/train_baseline.py
```
Saves model to `models/baseline/`.

**IndicBERT v2 (multilingual fine-tune):**
```bash
python src/train_indicbert.py
```
Saves model to `models/indicbert/`.

**Full 4-model benchmark (IndicBERT + MuRIL + mBERT + XLM-R):**
```bash
python src/compare_models.py
```
Trains all models sequentially. Saves weights to `models/<name>/` and reports to `reports/`.

---

## 🌐 Running the Web App

```bash
streamlit run app/app.py
```

Open [http://localhost:8501](http://localhost:8501). Select one of 13 supported Indian languages and enter a review to get real-time sentiment prediction powered by IndicBERT v2.

> **Note:** The app runs inference on CPU to preserve GPU VRAM.

---

## 📊 Model Comparison Results

Evaluated on 2,028 held-out test samples across all 13 Indic languages:

| Model | Accuracy | F1-score (W) | Infer Time | Size |
|---|---|---|---|---|
| 🥇 **IndicBERT v2** | **93.24%** | **93.25%** | **10.74 ms** | ~530 MB |
| **MuRIL** | 91.52% | 91.52% | 21.49 ms | 453 MB |
| **XLM-R** | 90.29% | 90.29% | 15.10 ms | 530 MB |
| **mBERT** | 81.51% | 81.51% | 20.88 ms | 339 MB |

See [`reports/model_comparison.md`](reports/model_comparison.md) for the full analysis.

---

## 🧠 Architecture

- **IndicBERT v2** (`ai4bharat/IndicBERTv2-MLM-only`) — ALBERT-based, pre-trained on 13 Indian languages
- **MuRIL** (`google/muril-base-cased`) — BERT-based, pre-trained on 17 Indian languages including code-mixed data
- **mBERT** (`google-bert/bert-base-multilingual-cased`) — 104-language multilingual BERT
- **XLM-R** (`FacebookAI/xlm-roberta-base`) — RoBERTa-based, trained on CommonCrawl (100 languages)

All models fine-tuned with: `lr=2e-5`, `batch=16`, `3 epochs`, `fp16`, `AdamW`

---

## 📋 Supported Languages

| Code | Language | Code | Language |
|---|---|---|---|
| as | Assamese | ml | Malayalam |
| bn | Bengali | mr | Marathi |
| bd | Bodo | or | Odia |
| gu | Gujarati | pa | Punjabi |
| hi | Hindi | ta | Tamil |
| kn | Kannada | te | Telugu |
| ur | Urdu | | |

---

## 📄 License

[MIT License](LICENSE)
