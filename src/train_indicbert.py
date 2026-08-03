"""
train_indicbert.py
------------------
Train and save IndicBERT model for Indic Sentiment Analysis.
Mirrors the logic from transformer_model.ipynb — Task 22.
Saves the fine-tuned model to models/indicbert/
"""

import gc
import os
import sys
import time
import logging

import numpy as np
import pandas as pd
import torch

# Fix CUDA memory fragmentation on RTX 3050 6GB
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

from datasets import load_dataset, Dataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
)
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

# ── Config ─────────────────────────────────────────────────────────────────────
MAX_LENGTH = 64
MODEL_NAME = "ai4bharat/IndicBERTv2-MLM-only"
SAVE_DIR   = "models/indicbert"
LABEL_MAP  = {"Negative": 0, "Positive": 1}

CONFIGS = [
    "translation-as", "translation-bn", "translation-bd", "translation-gu",
    "translation-hi", "translation-kn", "translation-ml", "translation-mr",
    "translation-or", "translation-pa", "translation-ta", "translation-te",
    "translation-ur",
]

# ── 1. Load Dataset ─────────────────────────────────────────────────────────────
print("\nLoading dataset from Hugging Face...")
trainval_dfs, holdout_dfs = [], []

for config in CONFIGS:
    try:
        print(f"  Loading {config}...")
        raw = load_dataset("ai4bharat/IndicSentiment", config, trust_remote_code=True)

        # Guard: check split keys exist before accessing
        if "test" not in raw or "validation" not in raw:
            logger.warning("Config '%s' missing expected splits — skipping.", config)
            continue

        trainval_dfs.append(raw["test"].to_pandas())
        holdout_dfs.append(raw["validation"].to_pandas())

    except Exception as exc:
        logger.warning("Failed to load config '%s': %s", config, exc)

# Guard: at least one config must succeed
if not trainval_dfs:
    logger.error("No configs loaded — cannot continue training.")
    sys.exit(1)

trainval_source_df = pd.concat(trainval_dfs, ignore_index=True)
holdout_test_df    = pd.concat(holdout_dfs,  ignore_index=True)

# Guard: required columns must exist (schema check)
for df_name, df in [("trainval", trainval_source_df), ("holdout", holdout_test_df)]:
    for col in ["INDIC REVIEW", "LABEL"]:
        if col not in df.columns:
            logger.error("Column '%s' missing in %s DataFrame.", col, df_name)
            sys.exit(1)

trainval_source_df = trainval_source_df[["INDIC REVIEW", "LABEL"]].dropna()
holdout_test_df    = holdout_test_df[["INDIC REVIEW", "LABEL"]].dropna()

trainval_source_df["INDIC REVIEW"] = trainval_source_df["INDIC REVIEW"].str.strip()
holdout_test_df["INDIC REVIEW"]    = holdout_test_df["INDIC REVIEW"].str.strip()

print("Train/val source (all languages):", trainval_source_df.shape)
print("Held-out test set (all languages):", holdout_test_df.shape)

# ── 2. Train/Val/Test Split ─────────────────────────────────────────────────────
try:
    train_df, val_df = train_test_split(
        trainval_source_df,
        test_size=0.2,
        random_state=42,
        stratify=trainval_source_df["LABEL"],
    )
except ValueError as exc:
    # Fallback: non-stratified split if class distribution prevents stratification
    logger.warning("Stratified split failed (%s) — using random split.", exc)
    train_df, val_df = train_test_split(
        trainval_source_df, test_size=0.2, random_state=42
    )

test_df = holdout_test_df.copy()

for df in [train_df, val_df, test_df]:
    df.rename(columns={"INDIC REVIEW": "text", "LABEL": "label_str"}, inplace=True)
    df["labels"] = df["label_str"].map(LABEL_MAP)

train_df = train_df[["text", "labels"]].reset_index(drop=True)
val_df   = val_df[["text", "labels"]].reset_index(drop=True)
test_df  = test_df[["text", "labels"]].reset_index(drop=True)

# Guard: drop rows where label mapping produced NaN (unknown label strings)
for split_name, df in [("train", train_df), ("val", val_df), ("test", test_df)]:
    nan_count = df["labels"].isna().sum()
    if nan_count > 0:
        logger.warning(
            "Split '%s': dropping %d row(s) with unknown labels.", split_name, nan_count
        )
        df.dropna(subset=["labels"], inplace=True)

    # Guard: convert labels to int after NaN drop (NaN makes dtype float)
    df["labels"] = df["labels"].astype(int)

print(f"Train: {train_df.shape}, Val: {val_df.shape}, Test: {test_df.shape}")

# ── 3. Tokenize ─────────────────────────────────────────────────────────────────
train_dataset = Dataset.from_pandas(train_df)
val_dataset   = Dataset.from_pandas(val_df)
test_dataset  = Dataset.from_pandas(test_df)

print(f"\nLoading tokenizer and model: {MODEL_NAME}")
try:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model     = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)
    model.to(device)
except Exception as exc:
    logger.error("Failed to load model '%s': %s", MODEL_NAME, exc)
    sys.exit(1)


def tokenize_function(example):
    return tokenizer(
        example["text"],
        padding="max_length",
        truncation=True,
        max_length=MAX_LENGTH,
    )


cols = ["input_ids", "attention_mask", "labels"]

try:
    tr_ds = train_dataset.map(tokenize_function, batched=True)
    va_ds = val_dataset.map(tokenize_function, batched=True)
    te_ds = test_dataset.map(tokenize_function, batched=True)
except Exception as exc:
    logger.error("Tokenization failed: %s", exc)
    sys.exit(1)

tr_ds.set_format(type="torch", columns=cols)
va_ds.set_format(type="torch", columns=cols)
te_ds.set_format(type="torch", columns=cols)


def compute_metrics(pred):
    labels      = pred.label_ids
    predictions = np.argmax(pred.predictions, axis=1)
    accuracy    = accuracy_score(labels, predictions)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average="weighted", zero_division=0
    )
    return {"accuracy": accuracy, "precision": precision, "recall": recall, "f1": f1}


# ── 4. Fine-tune ─────────────────────────────────────────────────────────────────
# Enable gradient checkpointing to save VRAM on RTX 3050 6GB
model.gradient_checkpointing_enable()

training_args = TrainingArguments(
    output_dir="results/indicbert",
    learning_rate=2e-5,
    per_device_train_batch_size=16,       # larger batch for faster GPU training
    per_device_eval_batch_size=16,
    gradient_accumulation_steps=1,        # effective batch = 16x1 = 16
    num_train_epochs=3,
    weight_decay=0.01,
    evaluation_strategy="epoch",
    save_strategy="no",
    logging_strategy="epoch",
    report_to="none",
    fp16=True,
    optim="adamw_torch_fused",            # fused optimizer uses less VRAM
    dataloader_pin_memory=False,          # avoids extra VRAM pinning
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tr_ds,
    eval_dataset=va_ds,
    compute_metrics=compute_metrics,
)

print("\nTraining IndicBERT...")
try:
    start   = time.time()
    trainer.train()
    elapsed = time.time() - start
    print(f"Training complete in {elapsed:.1f}s")
except torch.cuda.OutOfMemoryError:
    logger.error(
        "CUDA out of memory during training. "
        "Try reducing per_device_train_batch_size or enabling gradient checkpointing."
    )
    gc.collect()
    torch.cuda.empty_cache()
    sys.exit(1)
except Exception as exc:
    logger.error("Training failed: %s", exc)
    sys.exit(1)

# ── 5. Evaluate on test set ─────────────────────────────────────────────────────
try:
    test_results = trainer.predict(te_ds)
    test_preds   = np.argmax(test_results.predictions, axis=1)
    test_labels  = test_results.label_ids

    acc = accuracy_score(test_labels, test_preds)
    print(f"\nTest Accuracy: {acc:.4f}")
    print(classification_report(test_labels, test_preds, target_names=["Negative", "Positive"]))
except Exception as exc:
    logger.error("Evaluation failed: %s", exc)

# ── 6. Save model and tokenizer ─────────────────────────────────────────────────
os.makedirs(SAVE_DIR, exist_ok=True)

model = trainer.model

model.config.architectures = ["BertForSequenceClassification"]
model.config.num_labels     = 2
model.config.id2label       = {0: "Negative", 1: "Positive"}
model.config.label2id       = {"Negative": 0, "Positive": 1}

# Guard: only convert to fp16 when CUDA is available — CPU fp16 is not beneficial
if device.type == "cuda":
    model = model.half()
    torch.cuda.empty_cache()

gc.collect()

print("\nSaving model config, weights, and tokenizer...")
try:
    model.save_pretrained(SAVE_DIR)
    tokenizer.save_pretrained(SAVE_DIR)
    print(f"Model and tokenizer saved to: {SAVE_DIR}/")
except Exception as exc:
    logger.error("Failed to save model to '%s': %s", SAVE_DIR, exc)

# Cleanup
del model, trainer
gc.collect()
torch.cuda.empty_cache()
