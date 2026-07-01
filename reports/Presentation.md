---
title: Indic Language Sentiment Analysis
author: [Your Name]
date: [Date]
---

# Slide 1: Title
## Indic Language Sentiment Analysis
- Building a multilingual text classification model
- Using Machine Learning and Streamlit

---

# Slide 2: Problem Statement
- **Goal**: Classify text reviews in various Indian languages into Positive, Negative, or Neutral sentiments.
- **Challenges**: Diversity of languages, morphological richness, and lack of extensive structured datasets.

---

# Slide 3: Dataset & Preprocessing
- **Data Source**: Custom dataset covering multiple Indic languages (Hindi, Bengali, Tamil, etc.).
- **Preprocessing**: 
  - Extracted `INDIC REVIEW` text and `LABEL` sentiment.
  - Removed missing values and standardized text.
  - Implemented a custom cleaning function to strip non-alphabetic characters.

---

# Slide 4: Modeling Approach
- **Feature Extraction**: TF-IDF Vectorization with N-grams (Unigrams & Bigrams).
- **Models Evaluated**: Logistic Regression, Linear SVM, Random Forest.
- **Best Model**: Logistic Regression (high accuracy, reliable confidence scores, fast inference).

---

# Slide 5: The Streamlit Application
- **Interactive UI**: Users can choose a language and enter text dynamically.
- **Workflow**:
  1. Captures text input.
  2. Cleans text.
  3. Predicts sentiment.
  4. Outputs sentiment and probability (confidence score).
- **Ease of Use**: Deployed seamlessly for rapid prototyping.

---

# Slide 6: Conclusion & Future Scope
- **Conclusion**: We successfully built and deployed a robust baseline model capable of handling multiple Indic languages.
- **Future Scope**:
  - Implement Deep Learning architectures (e.g., mBERT, XLM-RoBERTa) for better context awareness.
  - Expand the dataset to include code-mixed data.

---
