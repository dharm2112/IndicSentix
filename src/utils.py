"""
utils.py
--------
Shared evaluation and I/O utilities for IndicSentix.

Provides:
    - compute_metrics()        : HuggingFace Trainer-compatible metrics function
    - get_model_size_mb()      : On-disk weight file size in MB
    - measure_inference_time() : Avg single-sample inference latency in ms
    - save_results_csv()       : Persist a list of result dicts to CSV
    - generate_markdown_report(): Write a formatted comparison table to .md
"""

import os
import time
import csv

import numpy as np
import torch

from sklearn.metrics import accuracy_score, precision_recall_fscore_support


# ── Training Metrics ────────────────────────────────────────────────────────────

def compute_metrics(pred):
    """
    HuggingFace Trainer ``compute_metrics`` callback.

    Returns accuracy, weighted precision, recall and F1 for binary
    Negative / Positive classification.
    """
    labels      = pred.label_ids
    predictions = np.argmax(pred.predictions, axis=1)
    acc         = accuracy_score(labels, predictions)
    prec, rec, f1, _ = precision_recall_fscore_support(
        labels, predictions, average="weighted"
    )
    return {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1}


# ── Model Utilities ─────────────────────────────────────────────────────────────

def get_model_size_mb(directory: str) -> float:
    """
    Return the total size (in MB) of all weight files inside `directory`.

    Only `.bin` and `.safetensors` files are counted.  When both formats
    are present (legacy + new), only `.safetensors` is counted to avoid
    double-counting.

    Parameters
    ----------
    directory : str
        Path to the saved model directory.

    Returns
    -------
    float
        Size in megabytes, rounded to 1 decimal place.
    """
    files = os.listdir(directory)
    has_safetensors = any(f.endswith(".safetensors") for f in files)

    total = 0
    for fname in files:
        if fname.endswith(".safetensors"):
            total += os.path.getsize(os.path.join(directory, fname))
        elif fname.endswith(".bin") and not has_safetensors:
            # Only count .bin if no .safetensors is present
            total += os.path.getsize(os.path.join(directory, fname))

    return round(total / (1024 ** 2), 1)


def measure_inference_time(
    model,
    tokenizer,
    texts,
    n_samples: int = 200,
    max_length: int = 128,
    device=None,
) -> float:
    """
    Measure average single-sample inference latency in milliseconds.

    Runs one sample at a time (no batching) to reflect real-world app latency.

    Parameters
    ----------
    model : transformers model
        Fine-tuned classification model in eval mode.
    tokenizer : transformers tokenizer
    texts : list of str
        Pool of texts to sample from.
    n_samples : int
        Number of samples to average over.
    max_length : int
        Tokenizer max sequence length.
    device : torch.device, optional
        Defaults to the device the model is already on.

    Returns
    -------
    float
        Average inference time in ms per sample.
    """
    if device is None:
        device = next(model.parameters()).device

    model.eval()
    times = []

    with torch.no_grad():
        for text in texts[:n_samples]:
            enc = tokenizer(
                text,
                return_tensors="pt",
                padding="max_length",
                truncation=True,
                max_length=max_length,
            )
            enc = {k: v.to(device) for k, v in enc.items()}

            t0 = time.perf_counter()
            _ = model(**enc)
            if device.type == "cuda":
                torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000)

    return round(float(np.mean(times)), 2)


# ── Results I/O ─────────────────────────────────────────────────────────────────

def save_results_csv(results: list, path: str) -> None:
    """
    Write a list of result dicts to a CSV file.

    Parameters
    ----------
    results : list of dict
        Each dict is one model's metrics row.
    path : str
        Output CSV file path.
    """
    if not results:
        return
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    print(f"Results saved to: {path}")


def generate_markdown_report(results: list, path: str, test_size: int) -> None:
    """
    Write a formatted markdown comparison table to `path`.

    Parameters
    ----------
    results : list of dict
        Each dict must contain Model, Accuracy, Precision (W), Recall (W),
        F1-score (W), Training Time (s), Inference Time (ms), Model Size (MB).
    path : str
        Output markdown file path.
    test_size : int
        Number of test samples evaluated.
    """
    METRIC_COLS = ["Accuracy", "Precision (W)", "Recall (W)", "F1-score (W)"]

    def _fmt(val, col):
        if isinstance(val, float) and col in METRIC_COLS:
            return f"{val * 100:.2f}%"
        return str(val)

    def _safe_max(col):
        vals = [r[col] for r in results if isinstance(r[col], float)]
        return max(vals) if vals else None

    def _safe_min(col):
        vals = [r[col] for r in results if isinstance(r[col], float)]
        return min(vals) if vals else None

    best_acc  = _safe_max("Accuracy")
    best_f1   = _safe_max("F1-score (W)")
    best_inf  = _safe_min("Inference Time (ms)")
    best_size = _safe_min("Model Size (MB)")

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("# Model Comparison Report — IndicSentix\n\n")
        f.write(f"**Dataset:** `ai4bharat/IndicSentiment` (13 Indic languages)  \n")
        f.write(f"**Test Set:** {test_size:,} samples  \n")
        f.write(f"**Training:** 3 epochs, lr=2e-5, batch=16, fp16, AdamW  \n")
        f.write(f"**Inference:** Single-sample latency, avg over 200 samples  \n\n")
        f.write("---\n\n## Results\n\n")

        headers = [
            "Model", "Accuracy", "Precision (W)", "Recall (W)", "F1-score (W)",
            "Train Time (s)", "Infer Time (ms)", "Size (MB)",
        ]
        f.write("| " + " | ".join(headers) + " |\n")
        f.write("| " + " | ".join(["---"] * len(headers)) + " |\n")

        for r in results:
            row = [f"**{r['Model']}**"]
            for col in METRIC_COLS:
                val  = r[col]
                cell = _fmt(val, col)
                if isinstance(val, float) and val == best_acc and col == "Accuracy":
                    cell = f"🥇 **{cell}**"
                elif isinstance(val, float) and val == best_f1 and col == "F1-score (W)":
                    cell = f"🥇 **{cell}**"
                row.append(cell)

            row.append(str(r["Training Time (s)"]))

            inf_val = r["Inference Time (ms)"]
            row.append(
                f"⚡ **{inf_val}**"
                if isinstance(inf_val, float) and inf_val == best_inf
                else str(inf_val)
            )

            size_val = r["Model Size (MB)"]
            row.append(
                f"✅ **{size_val}**"
                if isinstance(size_val, float) and size_val == best_size
                else str(size_val)
            )
            f.write("| " + " | ".join(row) + " |\n")

    print(f"Markdown report saved to: {path}")
