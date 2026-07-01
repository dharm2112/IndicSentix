# Indic Language Sentiment Analysis - Final Report

## 1. Project Overview
The **Indic Language Sentiment Analysis** project aims to classify text sentiment across various Indian languages (such as Hindi, Bengali, Tamil, etc.). Using natural language processing (NLP) and machine learning, the project identifies whether a given review or sentence expresses a positive, negative, or neutral sentiment.

## 2. Dataset Description
The data consists of JSON files for multiple Indian languages located in the `Dataset/` directory.
Key features included:
- `INDIC REVIEW`: The raw text to be analyzed.
- `LABEL`: The target variable (`Positive`, `Negative`, `Neutral`).
Data was preprocessed by removing null values, treating missing labels as "neutral", and combining multiple languages into a unified training dataset.

## 3. Modeling Approach
The text features were extracted using a **TF-IDF Vectorizer** with n-gram features (unigrams and bigrams).
Various machine learning algorithms were evaluated:
- **Logistic Regression**: Chosen for its robust performance on sparse TF-IDF matrices and its ability to output prediction probabilities (confidence scores).
- **Support Vector Machine (SVM)**: Showed comparable accuracy.
- **Random Forest**: Underperformed compared to linear models on high-dimensional sparse text data.

The final model used in production is **Logistic Regression** combined with TF-IDF, serialized using `joblib`.

## 4. Web Application (Streamlit)
A Streamlit web application (`app.py`) was developed to showcase the model.
Features of the app:
- **Language Selection**: Users can select the language they are testing.
- **Text Cleaning**: The app automatically cleans input text (removing special characters) before inference.
- **Real-time Prediction**: It predicts the sentiment and displays the confidence score as a percentage.

## 5. Conclusion
The project successfully created an end-to-end pipeline for Indic sentiment analysis. The final model is fast, interpretable, and easily deployed using Streamlit. Future work could involve deep learning (Transformer models) for improved accuracy on complex, context-heavy sentences.
