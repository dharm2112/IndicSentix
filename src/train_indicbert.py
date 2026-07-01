"""
Train and save IndicBERT model for Indic Sentiment Analysis.
Mirrors the logic from transformer_model.ipynb — Task 22.
Saves the fine-tuned model to Best_IndicBERT_Model/
"""

import numpy as np
import pandas as pd
import torch
import gc
import time
import os

# Fix CUDA memory fragmentation on RTX 3050 6GB
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

from datasets import load_dataset, Dataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

# -----------------------------------------------
# 1. Load Dataset (multilingual)
# -----------------------------------------------
MAX_LENGTH = 64

print("\nLoading dataset from Hugging Face...")
configs = [
    'translation-as', 'translation-bn', 'translation-bd', 'translation-gu',
    'translation-hi', 'translation-kn', 'translation-ml', 'translation-mr',
    'translation-or', 'translation-pa', 'translation-ta', 'translation-te',
    'translation-ur'
]

trainval_dfs = []
holdout_dfs = []

for config in configs:
    try:
        print(f"Loading {config}...")
        raw = load_dataset("ai4bharat/IndicSentiment", config, trust_remote_code=True)
        
        trainval_dfs.append(raw["test"].to_pandas())
        holdout_dfs.append(raw["validation"].to_pandas())
    except Exception as e:
        print(f"Error loading {config}: {e}")

if not trainval_dfs:
    raise ValueError("No configs could be loaded!")

trainval_source_df = pd.concat(trainval_dfs, ignore_index=True)
holdout_test_df = pd.concat(holdout_dfs, ignore_index=True)

trainval_source_df = trainval_source_df[["INDIC REVIEW", "LABEL"]].dropna()
holdout_test_df = holdout_test_df[["INDIC REVIEW", "LABEL"]].dropna()

trainval_source_df["INDIC REVIEW"] = trainval_source_df["INDIC REVIEW"].str.strip()
holdout_test_df["INDIC REVIEW"] = holdout_test_df["INDIC REVIEW"].str.strip()

print("Train/val source (all languages):", trainval_source_df.shape)
print("Held-out test set (all languages):", holdout_test_df.shape)

# -----------------------------------------------
# 2. Train/Val/Test Split
# -----------------------------------------------
train_df, val_df = train_test_split(
    trainval_source_df,
    test_size=0.2,
    random_state=42,
    stratify=trainval_source_df["LABEL"]
)
test_df = holdout_test_df.copy()

label_map = {"Negative": 0, "Positive": 1}

for df in [train_df, val_df, test_df]:
    df.rename(columns={"INDIC REVIEW": "text", "LABEL": "label_str"}, inplace=True)
    df["labels"] = df["label_str"].map(label_map)

train_df = train_df[["text", "labels"]].reset_index(drop=True)
val_df = val_df[["text", "labels"]].reset_index(drop=True)
test_df = test_df[["text", "labels"]].reset_index(drop=True)

print(f"Train: {train_df.shape}, Val: {val_df.shape}, Test: {test_df.shape}")

train_dataset = Dataset.from_pandas(train_df)
val_dataset = Dataset.from_pandas(val_df)
test_dataset = Dataset.from_pandas(test_df)


# -----------------------------------------------
# 3. Fine-tune IndicBERT
# -----------------------------------------------
MODEL_NAME = "ai4bharat/IndicBERTv2-MLM-only"
SAVE_DIR = "saved_models/indicbert"

print(f"\nLoading tokenizer and model: {MODEL_NAME}")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)
model.to(device)

def tokenize_function(example):
    return tokenizer(example["text"], padding="max_length", truncation=True, max_length=MAX_LENGTH)

tr_ds = train_dataset.map(tokenize_function, batched=True)
va_ds = val_dataset.map(tokenize_function, batched=True)
te_ds = test_dataset.map(tokenize_function, batched=True)

cols = ["input_ids", "attention_mask", "labels"]
tr_ds.set_format(type="torch", columns=cols)
va_ds.set_format(type="torch", columns=cols)
te_ds.set_format(type="torch", columns=cols)

def compute_metrics(pred):
    labels = pred.label_ids
    predictions = np.argmax(pred.predictions, axis=1)
    accuracy = accuracy_score(labels, predictions)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, predictions, average="weighted")
    return {"accuracy": accuracy, "precision": precision, "recall": recall, "f1": f1}

# Enable gradient checkpointing to save VRAM on RTX 3050 6GB
model.gradient_checkpointing_enable()

training_args = TrainingArguments(
    output_dir="saved_models/results_IndicBERT",
    learning_rate=2e-5,
    per_device_train_batch_size=16,      # larger batch size for faster GPU training
    per_device_eval_batch_size=16,
    gradient_accumulation_steps=1,       # effective batch = 16x1 = 16
    num_train_epochs=3,
    weight_decay=0.01,
    evaluation_strategy="epoch",
    save_strategy="no",
    logging_strategy="epoch",
    report_to="none",
    fp16=True,
    optim="adamw_torch_fused",           # fused optimizer uses less VRAM
    dataloader_pin_memory=False,         # avoids extra VRAM pinning
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tr_ds,
    eval_dataset=va_ds,
    compute_metrics=compute_metrics
)

print("\nTraining IndicBERT...")
start = time.time()
trainer.train()
elapsed = time.time() - start
print(f"Training complete in {elapsed:.1f}s")

# -----------------------------------------------
# 4. Evaluate on test set
# -----------------------------------------------
test_results = trainer.predict(te_ds)
test_preds = np.argmax(test_results.predictions, axis=1)
test_labels = test_results.label_ids

acc = accuracy_score(test_labels, test_preds)
print(f"\nTest Accuracy: {acc:.4f}")
print(classification_report(test_labels, test_preds, target_names=["Negative", "Positive"]))

# -----------------------------------------------
# 5. Save model and tokenizer (fp16 to halve disk usage & CPU RAM usage)
# -----------------------------------------------
os.makedirs(SAVE_DIR, exist_ok=True)

model = trainer.model

# Set config properties correctly
model.config.architectures = ["BertForSequenceClassification"]
model.config.num_labels = 2
model.config.id2label = {0: "Negative", 1: "Positive"}
model.config.label2id = {"Negative": 0, "Positive": 1}

# Convert to fp16 before saving to reduce disk space
model = model.half()
torch.cuda.empty_cache()
gc.collect()

print("\nSaving model config, weights, and tokenizer...")
model.save_pretrained(SAVE_DIR)
tokenizer.save_pretrained(SAVE_DIR)
print(f"Model and tokenizer saved to: {SAVE_DIR}/")

# Cleanup
del model, trainer
gc.collect()
torch.cuda.empty_cache()

