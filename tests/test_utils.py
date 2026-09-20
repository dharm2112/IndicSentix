"""
test_utils.py
-------------
Unit tests for src/utils.py

Covers:
    - compute_metrics()         : accuracy/precision/recall/F1, NaN labels
    - get_model_size_mb()       : directory missing, .safetensors vs .bin
    - measure_inference_time()  : empty texts raises ValueError
    - save_results_csv()        : CSV written, empty list no-op
    - generate_markdown_report(): markdown headers written, empty list no-op
"""

import os
import csv
import tempfile
import pytest
import numpy as np
from unittest.mock import MagicMock, patch

from src.utils import (
    compute_metrics,
    get_model_size_mb,
    measure_inference_time,
    save_results_csv,
    generate_markdown_report,
)


# ── Helpers ────────────────────────────────────────────────────────────────────

def _make_pred(labels, logits):
    """Build a mock EvalPrediction object."""
    pred = MagicMock()
    pred.label_ids  = np.array(labels)
    pred.predictions = np.array(logits)
    return pred


# ── compute_metrics ────────────────────────────────────────────────────────────

class TestComputeMetrics:

    def test_perfect_predictions(self):
        pred = _make_pred(
            labels=[0, 1, 0, 1],
            logits=[[1, 0], [0, 1], [1, 0], [0, 1]],
        )
        m = compute_metrics(pred)
        assert m["accuracy"] == pytest.approx(1.0)
        assert m["f1"]       == pytest.approx(1.0)

    def test_all_wrong_predictions(self):
        pred = _make_pred(
            labels=[0, 0, 0],
            logits=[[0, 1], [0, 1], [0, 1]],   # predicts 1 for all
        )
        m = compute_metrics(pred)
        assert m["accuracy"] == pytest.approx(0.0)

    def test_mixed_predictions(self):
        # preds=[0,0,0,1], labels=[0,1,0,1] → correct: rows 0,2,3 → 3/4 = 0.75
        pred = _make_pred(
            labels=[0, 1, 0, 1],
            logits=[[1, 0], [1, 0], [1, 0], [0, 1]],
        )
        m = compute_metrics(pred)
        assert m["accuracy"] == pytest.approx(0.75)

    def test_returns_all_keys(self):
        pred = _make_pred([0, 1], [[1, 0], [0, 1]])
        m = compute_metrics(pred)
        assert set(m.keys()) == {"accuracy", "precision", "recall", "f1"}

    def test_values_are_between_0_and_1(self):
        pred = _make_pred([0, 1, 1, 0], [[1, 0], [0, 1], [1, 0], [1, 0]])
        m = compute_metrics(pred)
        for key, val in m.items():
            assert 0.0 <= val <= 1.0, f"{key} = {val} out of range"

    def test_nan_labels_excluded(self):
        """Guard: NaN label rows should be dropped gracefully."""
        pred = _make_pred(
            labels=[0, 1, np.nan],
            logits=[[1, 0], [0, 1], [1, 0]],
        )
        m = compute_metrics(pred)
        # Only 2 valid rows; both correct → accuracy 1.0
        assert m["accuracy"] == pytest.approx(1.0)

    def test_all_nan_labels_returns_zeros(self):
        """Guard: if ALL labels are NaN, return zero metrics."""
        pred = _make_pred(
            labels=[np.nan, np.nan],
            logits=[[1, 0], [0, 1]],
        )
        m = compute_metrics(pred)
        assert m["accuracy"] == 0.0
        assert m["f1"]       == 0.0

    def test_single_sample_correct(self):
        pred = _make_pred([1], [[0, 1]])
        m = compute_metrics(pred)
        assert m["accuracy"] == 1.0

    def test_single_sample_incorrect(self):
        pred = _make_pred([0], [[0, 1]])   # predicts 1, true is 0
        m = compute_metrics(pred)
        assert m["accuracy"] == 0.0


# ── get_model_size_mb ──────────────────────────────────────────────────────────

class TestGetModelSizeMb:

    def test_missing_directory_raises_filenotfounderror(self):
        with pytest.raises(FileNotFoundError):
            get_model_size_mb("/nonexistent/path/to/model")

    def test_empty_directory_returns_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            size = get_model_size_mb(tmp)
            assert size == 0.0

    def test_safetensors_counted(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Write a fake .safetensors file of known size
            fpath = os.path.join(tmp, "model.safetensors")
            data  = b"X" * (1024 * 1024)    # 1 MB
            with open(fpath, "wb") as f:
                f.write(data)
            size = get_model_size_mb(tmp)
            assert size == pytest.approx(1.0, abs=0.1)

    def test_bin_counted_when_no_safetensors(self):
        with tempfile.TemporaryDirectory() as tmp:
            fpath = os.path.join(tmp, "pytorch_model.bin")
            data  = b"X" * (2 * 1024 * 1024)   # 2 MB
            with open(fpath, "wb") as f:
                f.write(data)
            size = get_model_size_mb(tmp)
            assert size == pytest.approx(2.0, abs=0.1)

    def test_bin_ignored_when_safetensors_present(self):
        """Guard: .bin should NOT be counted when .safetensors exists."""
        with tempfile.TemporaryDirectory() as tmp:
            # 1 MB safetensors + 1 MB bin → should only count safetensors
            sf  = os.path.join(tmp, "model.safetensors")
            bn  = os.path.join(tmp, "pytorch_model.bin")
            for p in [sf, bn]:
                with open(p, "wb") as f:
                    f.write(b"X" * 1024 * 1024)

            size = get_model_size_mb(tmp)
            assert size == pytest.approx(1.0, abs=0.1)

    def test_non_weight_files_not_counted(self):
        """config.json and tokenizer files should not be summed."""
        with tempfile.TemporaryDirectory() as tmp:
            cfg = os.path.join(tmp, "config.json")
            with open(cfg, "w") as f:
                f.write('{"model_type": "bert"}' * 1000)
            size = get_model_size_mb(tmp)
            assert size == 0.0

    def test_multiple_safetensors_files_summed(self):
        with tempfile.TemporaryDirectory() as tmp:
            for i in range(3):
                fpath = os.path.join(tmp, f"model-{i:05d}.safetensors")
                with open(fpath, "wb") as f:
                    f.write(b"X" * 1024 * 1024)   # 1 MB each
            size = get_model_size_mb(tmp)
            assert size == pytest.approx(3.0, abs=0.1)


# ── measure_inference_time ─────────────────────────────────────────────────────

class TestMeasureInferenceTime:

    def test_empty_texts_raises_valueerror(self):
        mock_model     = MagicMock()
        mock_tokenizer = MagicMock()
        with pytest.raises(ValueError, match="empty"):
            measure_inference_time(mock_model, mock_tokenizer, [])

    def test_returns_float(self):
        """Verify the function returns a float with a mock model."""
        import torch

        mock_tokenizer = MagicMock()
        mock_tokenizer.return_value = {
            "input_ids":      torch.zeros((1, 10), dtype=torch.long),
            "attention_mask": torch.ones((1, 10),  dtype=torch.long),
        }

        mock_output = MagicMock()
        mock_model  = MagicMock()
        mock_model.return_value = mock_output
        mock_model.parameters.return_value = iter([torch.zeros(1)])  # CPU device

        result = measure_inference_time(mock_model, mock_tokenizer, ["test text"], n_samples=1)
        assert isinstance(result, float)

    def test_result_is_non_negative(self):
        """Timing must be >= 0."""
        import torch

        mock_tokenizer = MagicMock()
        mock_tokenizer.return_value = {
            "input_ids":      torch.zeros((1, 10), dtype=torch.long),
            "attention_mask": torch.ones((1, 10),  dtype=torch.long),
        }
        mock_model = MagicMock()
        mock_model.parameters.return_value = iter([torch.zeros(1)])

        result = measure_inference_time(mock_model, mock_tokenizer, ["sample"], n_samples=1)
        assert result >= 0.0


# ── save_results_csv ───────────────────────────────────────────────────────────

class TestSaveResultsCsv:

    def test_csv_created(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "results.csv")
            save_results_csv([{"Model": "IndicBERT", "Accuracy": 0.92}], path)
            assert os.path.isfile(path)

    def test_csv_contains_header_and_row(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "results.csv")
            save_results_csv([{"Model": "MuRIL", "F1": 0.88}], path)
            with open(path, newline="", encoding="utf-8") as f:
                reader = list(csv.DictReader(f))
            assert len(reader) == 1
            assert reader[0]["Model"] == "MuRIL"

    def test_multiple_rows_written(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "results.csv")
            data = [
                {"Model": "A", "Acc": 0.90},
                {"Model": "B", "Acc": 0.85},
                {"Model": "C", "Acc": 0.88},
            ]
            save_results_csv(data, path)
            with open(path, newline="", encoding="utf-8") as f:
                reader = list(csv.DictReader(f))
            assert len(reader) == 3

    def test_empty_results_no_file_written(self, caplog):
        """Guard: empty results list should log a warning but not crash."""
        import logging
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "empty.csv")
            with caplog.at_level(logging.WARNING):
                save_results_csv([], path)
            assert not os.path.isfile(path)

    def test_directory_created_if_missing(self):
        """Output directory should be created automatically."""
        with tempfile.TemporaryDirectory() as tmp:
            nested = os.path.join(tmp, "subdir", "deep", "results.csv")
            save_results_csv([{"Model": "X", "Acc": 0.9}], nested)
            assert os.path.isfile(nested)


# ── generate_markdown_report ───────────────────────────────────────────────────

class TestGenerateMarkdownReport:

    _RESULTS = [
        {
            "Model":               "IndicBERT v2",
            "Accuracy":            0.92,
            "Precision (W)":       0.91,
            "Recall (W)":          0.92,
            "F1-score (W)":        0.915,
            "Training Time (s)":   "pre-trained",
            "Inference Time (ms)": 12.5,
            "Model Size (MB)":     400.0,
        },
        {
            "Model":               "MuRIL",
            "Accuracy":            0.89,
            "Precision (W)":       0.88,
            "Recall (W)":          0.89,
            "F1-score (W)":        0.885,
            "Training Time (s)":   3600,
            "Inference Time (ms)": 10.0,
            "Model Size (MB)":     350.0,
        },
    ]

    def test_file_created(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "report.md")
            generate_markdown_report(self._RESULTS, path, test_size=1000)
            assert os.path.isfile(path)

    def test_header_present(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "report.md")
            generate_markdown_report(self._RESULTS, path, test_size=1000)
            content = open(path, encoding="utf-8").read()
            assert "# Model Comparison Report" in content

    def test_model_names_in_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "report.md")
            generate_markdown_report(self._RESULTS, path, test_size=1000)
            content = open(path, encoding="utf-8").read()
            assert "IndicBERT v2" in content
            assert "MuRIL" in content

    def test_best_accuracy_marked(self):
        """Best Accuracy row should include the 🥇 trophy emoji."""
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "report.md")
            generate_markdown_report(self._RESULTS, path, test_size=1000)
            content = open(path, encoding="utf-8").read()
            assert "🥇" in content

    def test_empty_results_no_file(self, caplog):
        """Guard: empty results list should log a warning and skip writing."""
        import logging
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "empty.md")
            with caplog.at_level(logging.WARNING):
                generate_markdown_report([], path, test_size=0)
            assert not os.path.isfile(path)

    def test_test_size_in_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "report.md")
            generate_markdown_report(self._RESULTS, path, test_size=42_000)
            content = open(path, encoding="utf-8").read()
            assert "42,000" in content

    def test_directory_created_if_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "nested", "dir", "report.md")
            generate_markdown_report(self._RESULTS, path, test_size=100)
            assert os.path.isfile(path)
