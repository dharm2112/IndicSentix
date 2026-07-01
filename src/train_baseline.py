import pandas as pd
import glob
import os
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

print("Loading dataset...")
# Load all json files from data/train
path = 'data/train/*.json'
files = glob.glob(path)

dfs = []
for f in files:
    try:
        df = pd.read_json(f, lines=True)
        dfs.append(df)
    except Exception as e:
        print(f"Error loading {f}: {e}")

if not dfs:
    print("No data found!")
    exit(1)

data = pd.concat(dfs, ignore_index=True)

# Clean/prepare data
# Based on baseline_model.py: LABEL column, clean_text column
if 'LABEL' not in data.columns:
    data['LABEL'] = data.get('label', 'neutral')
if 'clean_text' not in data.columns:
    data['clean_text'] = data.get('INDIC REVIEW', '')

data['LABEL'] = data['LABEL'].fillna("neutral")

# Drop any rows where clean_text is missing
data = data.dropna(subset=['clean_text'])

X = data['clean_text']
y = data['LABEL']

print(f"Total samples: {len(data)}")

# Split data (just for printing accuracy)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print("Training vectorizer...")
tfidf_improved = TfidfVectorizer(
    ngram_range=(1,2),     
    max_features=10000,     
    min_df=2,               
    sublinear_tf=True       
)

X_train_vec = tfidf_improved.fit_transform(X_train)
X_test_vec = tfidf_improved.transform(X_test)

print("Training Logistic Regression model...")
# Using Logistic Regression because it easily provides probability scores for confidence
lr_model = LogisticRegression(max_iter=1000)
lr_model.fit(X_train_vec, y_train)

y_pred = lr_model.predict(X_test_vec)
acc = accuracy_score(y_test, y_pred)
print(f"Model Accuracy on Test Set: {acc:.4f}")

print("Saving model and vectorizer...")
os.makedirs('saved_models/baseline', exist_ok=True)
pickle.dump(lr_model, open('saved_models/baseline/saved_model.pkl', 'wb'))
pickle.dump(tfidf_improved, open('saved_models/baseline/vectorizer.pkl', 'wb'))

print("Done! Model saved to saved_models/baseline/ folder.")
