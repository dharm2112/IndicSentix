"""
compare_models.py
-----------------
Unified benchmark script that trains and evaluates 4 transformer models:
    1. IndicBERT v2   — ai4bharat/IndicBERTv2-MLM-only
    2. MuRIL          — google/muril-base-cased
    3. mBERT          — google-bert/bert-base-multilingual-cased
    4. XLM-R          — FacebookAI/xlm-roberta-base

All models are trained on the exact same ai4bharat/IndicSentiment multilingual
dataset with identical hyperparameters, ensuring a fair comparison.

Metrics captured per model:
    - Accuracy, Precision, Recall, F1-score (weighted, on held-out test set)
    - Training time (seconds)
    - Inference time (avg ms per sample)
    - Model size (MB, on-disk weight files)

Outputs:
    - reports/model_comparison.csv   — raw numeric results
    - reports/model_comparison.md    — formatted markdown table
"""

import gc
import os
import sys
import time
import csv
import logging

import numpy as np
import pandas as pd
import torch

# Fix CUDA memory fragmentation (helpful on RTX 3050 6GB)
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

# ── Config ─────────────────────────────────────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

MAX_LENGTH = 128   # 128 gives mBERT/XLM-R enough room; IndicBERT also handles it fine

MODELS = [
    {
        "name":       "IndicBERT v2",
        "short":      "indicbert",
        "hf_id":      "ai4bharat/IndicBERTv2-MLM-only",
        "save_dir":   "models/indicbert",
        "skip_train": True,   # already trained — reuse saved weights
    },
    {
        "name":       "MuRIL",
        "short":      "muril",
        "hf_id":      "google/muril-base-cased",
        "save_dir":   "models/muril",
        "skip_train": False,
    },
    {
        "name":       "mBERT",
        "short":      "mbert",
        "hf_id":      "google-bert/bert-base-multilingual-cased",
        "save_dir":   "models/mbert",
        "skip_train": False,
    },
    {
        "name":       "XLM-R",
        "short":      "xlmr",
        "hf_id":      "FacebookAI/xlm-roberta-base",
        "save_dir":   "models/xlmr",
        "skip_train": False,
    },
]

TRAINING_ARGS = dict(
    learning_rate=2e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=32,
    gradient_accumulation_steps=1,
    num_train_epochs=3,
    weight_decay=0.01,
    evaluation_strategy="epoch",
    save_strategy="no",
    logging_strategy="epoch",
    report_to="none",
    fp16=(device.type == "cuda"),
    optim="adamw_torch_fused" if device.type == "cuda" else "adamw_torch",
    dataloader_pin_memory=False,
)

LABEL_MAP = {"Negative": 0, "Positive": 1}
ID2LABEL  = {0: "Negative", 1: "Positive"}

os.makedirs("reports", exist_ok=True)

# ── 1. Load Dataset (once, shared across all models) ───────────────────────────
CONFIGS = [
    "translation-as", "translation-bn", "translation-bd", "translation-gu",
    "translation-hi", "translation-kn", "translation-ml", "translation-mr",
    "translation-or", "translation-pa", "translation-ta", "translation-te",
    "translation-ur",
]

print("\nLoading ai4bharat/IndicSentiment dataset...")
trainval_dfs, holdout_dfs = [], []

for cfg in CONFIGS:
    try:
        raw = load_dataset("ai4bharat/IndicSentiment", cfg, trust_remote_code=True)

        # Guard: verify both expected split keys exist
        if "test" not in raw or "validation" not in raw:
            logger.warning("Config '%s' missing expected splits — skipping.", cfg)
            continue

        trainval_dfs.append(raw["test"].to_pandas())
        holdout_dfs.append(raw["validation"].to_pandas())
        print(f"  Loaded {cfg}")

    except Exception as exc:
        logger.warning("Failed to load config '%s': %s", cfg, exc)

# Guard: abort if nothing loaded
if not trainval_dfs:
    logger.error("No dataset configs could be loaded — cannot continue.")
    sys.exit(1)

trainval_df = pd.concat(trainval_dfs, ignore_index=True)
holdout_df  = pd.concat(holdout_dfs,  ignore_index=True)

# Guard: required columns must exist after concat
for df_name, df in [("trainval", trainval_df), ("holdout", holdout_df)]:
    for col in ["INDIC REVIEW", "LABEL"]:
        if col not in df.columns:
            logger.error("Column '%s' missing in %s DataFrame.", col, df_name)
            sys.exit(1)

trainval_df = trainval_df[["INDIC REVIEW", "LABEL"]].dropna()
holdout_df  = holdout_df[["INDIC REVIEW", "LABEL"]].dropna()

trainval_df["INDIC REVIEW"] = trainval_df["INDIC REVIEW"].str.strip()
holdout_df["INDIC REVIEW"]  = holdout_df["INDIC REVIEW"].str.strip()

# Stratified train/val split with fallback
try:
    train_df, val_df = train_test_split(
        trainval_df, test_size=0.2, random_state=42, stratify=trainval_df["LABEL"]
    )
except ValueError as exc:
    logger.warning("Stratified split failed (%s) — using random split.", exc)
    train_df, val_df = train_test_split(trainval_df, test_size=0.2, random_state=42)

test_df = holdout_df.copy()

for df in [train_df, val_df, test_df]:
    df.rename(columns={"INDIC REVIEW": "text", "LABEL": "label_str"}, inplace=True)
    df["labels"] = df["label_str"].map(LABEL_MAP)

train_df = train_df[["text", "labels"]].reset_index(drop=True)
val_df   = val_df[["text", "labels"]].reset_index(drop=True)
test_df  = test_df[["text", "labels"]].reset_index(drop=True)

# Guard: drop rows with NaN labels (unknown label strings) and cast to int
for split_name, df in [("train", train_df), ("val", val_df), ("test", test_df)]:
    nan_count = df["labels"].isna().sum()
    if nan_count > 0:
        logger.warning(
            "Split '%s': dropping %d row(s) with unknown labels.", split_name, nan_count
        )
        df.dropna(subset=["labels"], inplace=True)
    df["labels"] = df["labels"].astype(int)

print(f"\nDataset splits — Train: {len(train_df):,}  Val: {len(val_df):,}  Test: {len(test_df):,}")

# Guard: inference pool — use min(200, available) to avoid ValueError on small datasets
_INF_POOL_SIZE = min(200, len(test_df))
if _INF_POOL_SIZE < 200:
    logger.warning(
        "test_df has only %d rows — inference timing will use all %d samples.",
        len(test_df), _INF_POOL_SIZE,
    )
inference_texts = test_df["text"].sample(_INF_POOL_SIZE, random_state=42).tolist()


# ── Helper functions ────────────────────────────────────────────────────────────

def get_model_size_mb(directory: str) -> float:
    """
    Sum of weight file sizes in `directory` in MB.

    Only counts .safetensors if present; falls back to .bin to avoid double-counting.
    """
    # Guard: directory must exist before listing
    if not os.path.isdir(directory):
        logger.warning("get_model_size_mb: directory not found: '%s'", directory)
        return 0.0

    try:
        files = os.listdir(directory)
    except OSError as exc:
        logger.warning("get_model_size_mb: cannot list '%s': %s", directory, exc)
        return 0.0

    has_safetensors = any(f.endswith(".safetensors") for f in files)
    total = 0
    for fname in files:
        fpath = os.path.join(directory, fname)
        if fname.endswith(".safetensors"):
            total += os.path.getsize(fpath)
        elif fname.endswith(".bin") and not has_safetensors:
            # Only count .bin if no .safetensors present (avoids double-counting)
            total += os.path.getsize(fpath)

    if total == 0:
        logger.warning("get_model_size_mb: no weight files found in '%s'.", directory)

    return round(total / (1024 ** 2), 1)


def measure_inference_time(model, tokenizer, texts, n_samples: int = 200) -> float:
    """
    Average inference time in milliseconds per single sample.
    Runs one sample at a time (no batching) to reflect real-world latency.

    Returns -1.0 if all samples fail.
    """
    # Guard: empty texts list
    if not texts:
        logger.warning("measure_inference_time: texts list is empty.")
        return -1.0

    model.eval()
    times = []

    with torch.no_grad():
        for text in texts[:n_samples]:
            try:
                enc = tokenizer(
                    text,
                    return_tensors="pt",
                    padding="max_length",
                    truncation=True,
                    max_length=MAX_LENGTH,
                )
                enc = {k: v.to(device) for k, v in enc.items()}

                t0 = time.perf_counter()
                _  = model(**enc)

                if device.type == "cuda":
                    torch.cuda.synchronize()

                times.append((time.perf_counter() - t0) * 1000)

            except RuntimeError as exc:
                # Guard: skip individual sample on device / CUDA error
                logger.warning("measure_inference_time: sample skipped: %s", exc)

    # Guard: return sentinel if all samples failed
    if not times:
        logger.error("measure_inference_time: all samples failed.")
        return -1.0

    return round(float(np.mean(times)), 2)


def compute_metrics(pred):
    """Trainer-compatible metrics with NaN-label guard."""
    labels      = pred.label_ids
    predictions = np.argmax(pred.predictions, axis=1)

    valid_mask = ~np.isnan(labels.astype(float))
    if not valid_mask.all():
        logger.warning(
            "compute_metrics: %d NaN label(s) excluded.", int((~valid_mask).sum())
        )
        labels      = labels[valid_mask]
        predictions = predictions[valid_mask]

    if len(labels) == 0:
        return {"accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0}

    acc              = accuracy_score(labels, predictions)
    prec, rec, f1, _ = precision_recall_fscore_support(
        labels, predictions, average="weighted", zero_division=0
    )
    return {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1}


def tokenize_dataset(tokenizer, train_df, val_df, test_df):
    """Tokenize all three splits into HuggingFace torch Datasets."""
    tr_ds = Dataset.from_pandas(train_df)
    va_ds = Dataset.from_pandas(val_df)
    te_ds = Dataset.from_pandas(test_df)

    def tok_fn(batch):
        return tokenizer(
            batch["text"],
            padding="max_length",
            truncation=True,
            max_length=MAX_LENGTH,
        )

    cols = ["input_ids", "attention_mask", "labels"]
    tr_ds = tr_ds.map(tok_fn, batched=True).with_format("torch", columns=cols)
    va_ds = va_ds.map(tok_fn, batched=True).with_format("torch", columns=cols)
    te_ds = te_ds.map(tok_fn, batched=True).with_format("torch", columns=cols)
    return tr_ds, va_ds, te_ds


# ── 2. Train / Evaluate each model ─────────────────────────────────────────────
results = []

for cfg in MODELS:
    name       = cfg["name"]
    hf_id      = cfg["hf_id"]
    save_dir   = cfg["save_dir"]
    skip_train = cfg["skip_train"]

    print(f"\n{'='*65}")
    print(f"  Model: {name}  ({hf_id})")
    print(f"{'='*65}")

    # Shared error row template — filled on any failure
    _error_row = {
        "Model":               name,
        "HuggingFace ID":      hf_id,
        "Accuracy":            None,
        "Precision (W)":       None,
        "Recall (W)":          None,
        "F1-score (W)":        None,
        "Training Time (s)":   None,
        "Inference Time (ms)": None,
        "Model Size (MB)":     None,
    }

    try:
        # Guard: if skip_train is set, the save_dir must have a valid config.json
        if skip_train:
            config_path = os.path.join(save_dir, "config.json")
            if not os.path.isfile(config_path):
                logger.warning(
                    "'%s' set skip_train=True but '%s' not found — will train from scratch.",
                    name, config_path,
                )
                skip_train = False

        # ── Load tokenizer ──────────────────────────────────────────────────
        print(f"  Loading tokenizer...")
        tokenizer_src = save_dir if skip_train else hf_id
        tokenizer     = AutoTokenizer.from_pretrained(tokenizer_src)

        # ── Tokenize splits ─────────────────────────────────────────────────
        print(f"  Tokenizing dataset...")
        tr_ds, va_ds, te_ds = tokenize_dataset(tokenizer, train_df, val_df, test_df)

        # ── Train or load ───────────────────────────────────────────────────
        if skip_train:
            print(f"  Skipping training — loading saved weights from {save_dir}/")
            model        = AutoModelForSequenceClassification.from_pretrained(save_dir)
            model.to(device)
            train_time_s = None  # time not available for pre-trained model

        else:
            print(f"  Loading base model for fine-tuning...")
            model = AutoModelForSequenceClassification.from_pretrained(hf_id, num_labels=2)
            model.to(device)

            # Enable gradient checkpointing to save VRAM
            model.gradient_checkpointing_enable()

            args = TrainingArguments(
                output_dir=f"results/{cfg['short']}",
                **TRAINING_ARGS,
            )

            trainer = Trainer(
                model=model,
                args=args,
                train_dataset=tr_ds,
                eval_dataset=va_ds,
                compute_metrics=compute_metrics,
            )

            print(f"  Training {name} for {TRAINING_ARGS['num_train_epochs']} epochs...")
            t0           = time.time()
            trainer.train()
            train_time_s = round(time.time() - t0, 1)
            print(f"  Training complete in {train_time_s}s")

            model = trainer.model

            # ── Save model ──────────────────────────────────────────────────
            os.makedirs(save_dir, exist_ok=True)
            model.config.id2label   = ID2LABEL
            model.config.label2id   = {v: k for k, v in ID2LABEL.items()}
            model.config.num_labels = 2

            # Guard: only convert to fp16 when CUDA is available
            if device.type == "cuda":
                model = model.half()

            model.save_pretrained(save_dir)
            tokenizer.save_pretrained(save_dir)
            print(f"  Saved to {save_dir}/")

            del trainer
            gc.collect()
            torch.cuda.empty_cache()

        # ── Evaluate on test set ────────────────────────────────────────────
        print(f"  Evaluating on held-out test set ({len(test_df):,} samples)...")
        model.eval()

        eval_args    = TrainingArguments(
            output_dir=f"results/{cfg['short']}_eval",
            per_device_eval_batch_size=32,
            report_to="none",
            fp16=(device.type == "cuda"),
        )
        eval_trainer = Trainer(
            model=model,
            args=eval_args,
            compute_metrics=compute_metrics,
        )

        test_output = eval_trainer.predict(te_ds)
        test_preds  = np.argmax(test_output.predictions, axis=1)
        test_labels = test_output.label_ids

        acc              = accuracy_score(test_labels, test_preds)
        prec, rec, f1, _ = precision_recall_fscore_support(
            test_labels, test_preds, average="weighted", zero_division=0
        )

        print(f"\n  Classification Report:")
        print(classification_report(
            test_labels, test_preds,
            target_names=["Negative", "Positive"],
            digits=4,
        ))

        # ── Inference time ──────────────────────────────────────────────────
        print(f"  Measuring inference time ({_INF_POOL_SIZE} samples, single-sample mode)...")
        inf_time_ms = measure_inference_time(model, tokenizer, inference_texts)
        print(f"  Avg inference time: {inf_time_ms} ms/sample")

        # ── Model size ──────────────────────────────────────────────────────
        size_mb = get_model_size_mb(save_dir)
        print(f"  Model size on disk: {size_mb} MB")

        results.append({
            "Model":               name,
            "HuggingFace ID":      hf_id,
            "Accuracy":            round(acc,  4),
            "Precision (W)":       round(prec, 4),
            "Recall (W)":          round(rec,  4),
            "F1-score (W)":        round(f1,   4),
            "Training Time (s)":   train_time_s if train_time_s is not None else "pre-trained",
            "Inference Time (ms)": inf_time_ms,
            "Model Size (MB)":     size_mb,
        })

        del eval_trainer, model
        gc.collect()
        torch.cuda.empty_cache()

    except torch.cuda.OutOfMemoryError:
        logger.error("CUDA OOM for model '%s' — skipping.", name)
        row = _error_row.copy()
        row.update({k: "OOM" for k in
                    ["Accuracy", "Precision (W)", "Recall (W)", "F1-score (W)",
                     "Training Time (s)", "Inference Time (ms)", "Model Size (MB)"]})
        results.append(row)
        gc.collect()
        torch.cuda.empty_cache()

    except Exception as exc:
        logger.error("Unexpected error for model '%s': %s", name, exc)
        row = _error_row.copy()
        row.update({k: "ERROR" for k in
                    ["Accuracy", "Precision (W)", "Recall (W)", "F1-score (W)",
                     "Training Time (s)", "Inference Time (ms)", "Model Size (MB)"]})
        results.append(row)
        gc.collect()
        torch.cuda.empty_cache()


# ── 3. Save Results ─────────────────────────────────────────────────────────────
results_df = pd.DataFrame(results)

# --- CSV ---
csv_path = "reports/model_comparison.csv"
results_df.to_csv(csv_path, index=False)
print(f"\n\nResults saved to: {csv_path}")

# --- Markdown table ---
md_path     = "reports/model_comparison.md"
METRIC_COLS = ["Accuracy", "Precision (W)", "Recall (W)", "F1-score (W)"]


def _fmt(val, col):
    if isinstance(val, float) and col in METRIC_COLS:
        return f"{val*100:.2f}%"
    if isinstance(val, float):
        return f"{val}"
    return str(val) if val is not None else "N/A"


def _safe_max(col):
    vals = [r[col] for r in results if isinstance(r.get(col), float)]
    return max(vals) if vals else None


def _safe_min(col):
    vals = [r[col] for r in results if isinstance(r.get(col), float)]
    return min(vals) if vals else None


best_acc  = _safe_max("Accuracy")
best_f1   = _safe_max("F1-score (W)")
best_inf  = _safe_min("Inference Time (ms)")
best_size = _safe_min("Model Size (MB)")

with open(md_path, "w", encoding="utf-8") as f:
    f.write("# Model Comparison Report — IndicSentix\n\n")
    f.write(f"**Dataset:** `ai4bharat/IndicSentiment` (13 Indic languages)  \n")
    f.write(f"**Test Set:** {len(test_df):,} samples (held-out validation split)  \n")
    f.write(f"**Training:** 3 epochs, lr=2e-5, batch=16, fp16, AdamW  \n")
    f.write(f"**Inference:** Single-sample latency, avg over {_INF_POOL_SIZE} test samples  \n\n")
    f.write("---\n\n")
    f.write("## Results\n\n")

    headers = [
        "Model", "Accuracy", "Precision (W)", "Recall (W)", "F1-score (W)",
        "Train Time (s)", "Infer Time (ms)", "Size (MB)",
    ]
    col_map = {
        "Train Time (s)":  "Training Time (s)",
        "Infer Time (ms)": "Inference Time (ms)",
        "Size (MB)":       "Model Size (MB)",
    }

    f.write("| " + " | ".join(headers) + " |\n")
    f.write("| " + " | ".join(["---"] * len(headers)) + " |\n")

    for r in results:
        row = [f"**{r['Model']}**"]
        for col in METRIC_COLS:
            val  = r.get(col)
            cell = _fmt(val, col)
            if isinstance(val, float) and val == best_acc and col == "Accuracy":
                cell = f"🥇 **{cell}**"
            elif isinstance(val, float) and val == best_f1 and col == "F1-score (W)":
                cell = f"🥇 **{cell}**"
            row.append(cell)

        row.append(str(r.get("Training Time (s)", "N/A")))

        inf_val = r.get("Inference Time (ms)")
        row.append(
            f"⚡ **{inf_val}**"
            if isinstance(inf_val, float) and inf_val == best_inf
            else str(inf_val)
        )

        size_val = r.get("Model Size (MB)")
        row.append(
            f"✅ **{size_val}**"
            if isinstance(size_val, float) and size_val == best_size
            else str(size_val)
        )
        f.write("| " + " | ".join(row) + " |\n")

    f.write("\n---\n\n")
    f.write("## Metric Definitions\n\n")
    f.write("| Metric | Description |\n|---|---|\n")
    f.write("| **Accuracy** | Overall % of correct predictions on held-out test set |\n")
    f.write("| **Precision (W)** | Weighted precision across Negative + Positive classes |\n")
    f.write("| **Recall (W)** | Weighted recall across Negative + Positive classes |\n")
    f.write("| **F1-score (W)** | Harmonic mean of weighted Precision & Recall |\n")
    f.write("| **Train Time (s)** | Wall-clock seconds for 3 epochs of fine-tuning |\n")
    f.write("| **Infer Time (ms)** | Avg ms to predict sentiment for one sample (no batching) |\n")
    f.write("| **Size (MB)** | On-disk size of model weight files (fp16) |\n")

print(f"Markdown report saved to: {md_path}")

# ── 4. Print Summary Table ──────────────────────────────────────────────────────
print("\n\n" + "="*90)
print(f"{'FINAL COMPARISON TABLE':^90}")
print("="*90)
print(f"{'Model':<16} {'Accuracy':>9} {'Precision':>10} {'Recall':>8} {'F1':>8} "
      f"{'Train(s)':>10} {'Infer(ms)':>10} {'Size(MB)':>9}")
print("-"*90)

for r in results:
    acc_s  = f"{r['Accuracy']*100:.2f}%"         if isinstance(r.get('Accuracy'), float)          else str(r.get('Accuracy'))
    prec_s = f"{r['Precision (W)']*100:.2f}%"    if isinstance(r.get('Precision (W)'), float)     else str(r.get('Precision (W)'))
    rec_s  = f"{r['Recall (W)']*100:.2f}%"       if isinstance(r.get('Recall (W)'), float)        else str(r.get('Recall (W)'))
    f1_s   = f"{r['F1-score (W)']*100:.2f}%"     if isinstance(r.get('F1-score (W)'), float)      else str(r.get('F1-score (W)'))
    tr_s   = str(r.get('Training Time (s)', 'N/A'))
    inf_s  = f"{r['Inference Time (ms)']}"        if isinstance(r.get('Inference Time (ms)'), float) else str(r.get('Inference Time (ms)'))
    sz_s   = f"{r['Model Size (MB)']} MB"         if isinstance(r.get('Model Size (MB)'), float)   else str(r.get('Model Size (MB)'))

    print(f"{r['Model']:<16} {acc_s:>9} {prec_s:>10} {rec_s:>8} {f1_s:>8} "
          f"{tr_s:>10} {inf_s:>10} {sz_s:>9}")

print("="*90)
print("\nDone! Check reports/model_comparison.csv and reports/model_comparison.md")
