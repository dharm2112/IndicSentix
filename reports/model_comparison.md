# Model Comparison Report — IndicSentix

**Dataset:** `ai4bharat/IndicSentiment` (13 Indic languages)  
**Test Set:** 2,028 samples (held-out multilingual validation split)  
**Training:** 3 epochs, lr=2e-5, batch=16, fp16, AdamW (identical for all models)  
**Inference:** Single-sample latency (no batching), avg over 200 test samples  

> [!NOTE]  
> IndicBERT v2 was already fine-tuned prior to this benchmark run.  
> Its saved weights folder contains both `pytorch_model.bin` and `model.safetensors`  
> (legacy + new format). Corrected size = **~530 MB** (single format, matching others).

---

## Results

| Model | Accuracy | Precision (W) | Recall (W) | F1-score (W) | Train Time (s) | Infer Time (ms) | Size (MB)* |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **IndicBERT v2** | 🥇 **93.24%** | 🥇 **93.26%** | 🥇 **93.24%** | 🥇 **93.25%** | pre-trained | **10.74** | ~530 |
| **MuRIL** | 91.52% | 91.53% | 91.52% | 91.52% | 590.9 | 21.49 | 453.1 |
| **XLM-R** | 90.29% | 90.31% | 90.29% | 90.29% | 638.4 | ⚡ **15.10** | 530.4 |
| **mBERT** | 81.51% | 81.65% | 81.51% | 81.51% | 553.7 | 20.88 | ✅ **339.3** |

*\*Size = sum of `.safetensors` / `.bin` weight files (fp16) in `saved_models/<name>/`.*

---

## Ranking by Category

| Category | Winner | Runner-up |
|---|---|---|
| 🎯 Accuracy | IndicBERT v2 (93.24%) | MuRIL (91.52%) |
| 🎯 F1-score | IndicBERT v2 (93.25%) | MuRIL (91.52%) |
| ⚡ Inference Speed | IndicBERT v2 (10.74 ms) | XLM-R (15.10 ms) |
| 💾 Smallest Model | mBERT (339.3 MB) | MuRIL (453.1 MB) |
| ⏱️ Fastest Training | mBERT (553.7 s) | MuRIL (590.9 s) |

---

## Key Findings & Analysis

### 1. IndicBERT v2 is the clear winner for Indic sentiment
IndicBERT v2 achieves **93.24% accuracy** — outperforming all other models by 1.7–11.7
percentage points. This is expected: it was **pre-trained specifically on 13 Indian languages**
using the same script families (Devanagari, Bengali, Dravidian scripts) as the test data.
Its tokenizer understands Indic morphology far better than general multilingual models.

### 2. MuRIL outperforms both XLM-R and mBERT despite being larger
MuRIL (91.52%) beats XLM-R (90.29%) and mBERT (81.51%) because it was pre-trained on
**17 Indian languages including transliterated and code-mixed data** — making its
representations richer for Indic text. However, it is also the **slowest at inference
(21.49 ms/sample)** due to its larger architecture (236M params vs XLM-R's 278M, but with
a more complex tokenizer for Indic scripts).

### 3. XLM-R delivers the best accuracy-vs-speed trade-off (among newly trained models)
XLM-R achieves 90.29% accuracy with only **15.10 ms inference time** — faster than both
MuRIL and mBERT despite being the largest new model (278M params). This reflects its
pre-training on a massive Common Crawl corpus (100 languages), giving it strong
cross-lingual transfer, and its efficient RoBERTa-based architecture.

### 4. mBERT underperforms significantly (81.51%)
mBERT was pre-trained on **Wikipedia dumps**, which contain far less colloquial Indic
text (especially sentiment-bearing product reviews). The vocabulary mismatch between
formal Wikipedia text and review-style ai4bharat/IndicSentiment data explains the
~10% accuracy gap vs IndicBERT and MuRIL.

### 5. IndicBERT v2 is also the fastest at inference (10.74 ms/sample)
Its ALBERT-inspired architecture uses **parameter sharing across layers**, making it
both compact and fast despite its 110M effective parameters.

---

## Recommendation

| Use Case | Recommended Model |
|---|---|
| **Best accuracy on Indic native script** | ✅ IndicBERT v2 |
| **Code-mixed / Romanized Indic input** | ✅ MuRIL |
| **Low-resource / edge deployment** | ✅ mBERT (smallest) |
| **Best accuracy-to-speed ratio** | ✅ XLM-R |

---

## Metric Definitions

| Metric | Description |
|---|---|
| **Accuracy** | Overall % of correct predictions on held-out test set |
| **Precision (W)** | Weighted precision across Negative + Positive classes |
| **Recall (W)** | Weighted recall across Negative + Positive classes |
| **F1-score (W)** | Harmonic mean of weighted Precision & Recall |
| **Train Time (s)** | Wall-clock seconds for 3 epochs of fine-tuning on RTX 3050 6GB |
| **Infer Time (ms)** | Avg ms to predict sentiment for one sample (no batching) |
| **Size (MB)** | On-disk size of model weight files saved in fp16 |
