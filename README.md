# IndicSentix — Indic Language Sentiment Analysis

IndicSentix is a robust natural language processing (NLP) sentiment analysis system fine-tuned for Indian languages. It uses **IndicBERTv2** (a multilingual ALBERT/BERT model pre-trained on 13 Indian languages) to classify text reviews into **Positive** or **Negative** sentiments.

The system is trained multilingually on all 13 configurations of the `ai4bharat/IndicSentiment` dataset, achieving **93.20% accuracy** on the held-out test set across all languages.

---

## 📁 Directory Structure

The repository is structured following standard Machine Learning project guidelines:

```text
IndicSentix/
├── data/                       # Raw and processed datasets
│   ├── train/                  # Validation split JSONs (156 samples/lang)
│   └── test/                   # Test split JSONs (1000 samples/lang)
├── notebooks/                  # Experimental Jupyter Notebooks
│   ├── data_analysis.ipynb
│   ├── baseline_model.ipynb
│   ├── transformer_model.ipynb
│   └── Week5_Multilingual_CodeMixed.ipynb
├── reports/                    # Reports, presentations, and documentation
│   ├── Final_Report.md
│   └── Presentation.md
├── saved_models/               # Serialized models and weights
│   ├── baseline/               # Baseline TF-IDF + Logistic Regression (.pkl files)
│   │   ├── saved_model.pkl
│   │   └── vectorizer.pkl
│   └── indicbert/              # Fine-tuned IndicBERT classification model
│       ├── config.json
│       ├── pytorch_model.bin
│       └── tokenizer files
├── src/                        # Source code for pipelines
│   ├── __init__.py
│   ├── train_baseline.py       # Baseline training script
│   └── train_indicbert.py      # IndicBERT fine-tuning script
├── app.py                      # Interactive Streamlit Web App
├── requirements.txt            # Python dependencies
└── README.md                   # Project documentation (this file)
```

---

## 🚀 Getting Started

### 1. Installation
Ensure you have Python 3.9+ and run:
```bash
pip install -r requirements.txt
```

### 2. Training the Models

*   **To train the baseline model (TF-IDF + Logistic Regression):**
    ```bash
    python src/train_baseline.py
    ```
    This script will train the baseline model using trigram TF-IDF features and save the outputs to `saved_models/baseline/`.

*   **To train the multilingual IndicBERT model:**
    ```bash
    python src/train_indicbert.py
    ```
    This script will load the Hugging Face dataset for all 13 languages, tokenize the reviews, fine-tune IndicBERT, and save the final model weights/configuration to `saved_models/indicbert/`.

---

## 🌐 Running the Web App

The Streamlit web application allows you to enter sentences in any of the 13 supported Indian languages to classify sentiment in real time.

Start the app locally:
```bash
streamlit run app.py
```
Open [http://localhost:8501](http://localhost:8501) in your browser.

> **Note:** The Streamlit app loads the fine-tuned model on **CPU** for inference. This ensures fast response times for single sentences while saving GPU VRAM.

---

## 📊 Model Performance

Evaluated on the full held-out multilingual test set of 2,028 examples (across all 13 Indic languages):

*   **Overall Test Accuracy:** **93.20%**
*   **F1-Score (Positive Class):** **0.93**
*   **F1-Score (Negative Class):** **0.93**

### Test Classification Report

```text
              precision    recall  f1-score   support

    Negative       0.94      0.93      0.93      1053
    Positive       0.92      0.94      0.93       975

    accuracy                           0.93      2028
   macro avg       0.93      0.93      0.93      2028
weighted avg       0.93      0.93      0.93      2028
```
