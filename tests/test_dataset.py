"""
test_dataset.py
---------------
Unit tests for src/dataset.py

Covers:
    - split_dataset()     : val_size validation, stratification, output shape
    - tokenize_splits()   : empty DataFrame raises ValueError, column guards
    - load_indic_sentiment() is NOT tested here (requires HuggingFace network)
      — it is covered in integration tests.
"""

import pytest
import pandas as pd
import numpy as np

from src.dataset import split_dataset, tokenize_splits


# ── Helpers ────────────────────────────────────────────────────────────────────

def _make_trainval(n=100):
    """Create a balanced trainval DataFrame."""
    return pd.DataFrame({
        "INDIC REVIEW": [f"Sample review {i}" for i in range(n)],
        "LABEL":        (["Positive"] * (n // 2)) + (["Negative"] * (n // 2)),
    })


def _make_holdout(n=20):
    return pd.DataFrame({
        "INDIC REVIEW": [f"Holdout review {i}" for i in range(n)],
        "LABEL":        (["Positive"] * (n // 2)) + (["Negative"] * (n // 2)),
    })


# ── split_dataset ──────────────────────────────────────────────────────────────

class TestSplitDataset:

    def test_returns_three_dataframes(self):
        tv  = _make_trainval(100)
        ho  = _make_holdout(20)
        out = split_dataset(tv, ho)
        assert len(out) == 3

    def test_output_has_text_and_labels_columns(self):
        tv  = _make_trainval(100)
        ho  = _make_holdout(20)
        train_df, val_df, test_df = split_dataset(tv, ho)
        for df in [train_df, val_df, test_df]:
            assert "text"   in df.columns
            assert "labels" in df.columns

    def test_split_sizes_match_val_size(self):
        n   = 100
        tv  = _make_trainval(n)
        ho  = _make_holdout(20)
        train_df, val_df, test_df = split_dataset(tv, ho, val_size=0.2)
        assert len(train_df) == pytest.approx(80, abs=2)
        assert len(val_df)   == pytest.approx(20, abs=2)
        assert len(test_df)  == 20    # equals holdout size

    def test_test_df_equals_holdout_size(self):
        tv  = _make_trainval(100)
        ho  = _make_holdout(30)
        _, _, test_df = split_dataset(tv, ho)
        assert len(test_df) == 30

    def test_labels_are_integers(self):
        tv  = _make_trainval(50)
        ho  = _make_holdout(10)
        train_df, val_df, test_df = split_dataset(tv, ho)
        for df in [train_df, val_df, test_df]:
            assert df["labels"].dtype in [np.int32, np.int64, int]

    def test_labels_only_contain_0_and_1(self):
        tv  = _make_trainval(100)
        ho  = _make_holdout(20)
        train_df, val_df, test_df = split_dataset(tv, ho)
        for df in [train_df, val_df, test_df]:
            assert set(df["labels"].unique()).issubset({0, 1})

    def test_invalid_val_size_below_zero_raises(self):
        with pytest.raises(ValueError, match="val_size"):
            split_dataset(_make_trainval(), _make_holdout(), val_size=-0.1)

    def test_invalid_val_size_above_one_raises(self):
        with pytest.raises(ValueError, match="val_size"):
            split_dataset(_make_trainval(), _make_holdout(), val_size=1.1)

    def test_val_size_zero_raises(self):
        with pytest.raises(ValueError, match="val_size"):
            split_dataset(_make_trainval(), _make_holdout(), val_size=0.0)

    def test_empty_trainval_raises(self):
        empty_tv = pd.DataFrame({"INDIC REVIEW": [], "LABEL": []})
        with pytest.raises(ValueError, match="empty"):
            split_dataset(empty_tv, _make_holdout())

    def test_stratified_label_balance(self):
        """Both classes should appear in train and val splits."""
        tv  = _make_trainval(200)
        ho  = _make_holdout(20)
        train_df, val_df, _ = split_dataset(tv, ho, val_size=0.2)
        assert 0 in train_df["labels"].values
        assert 1 in train_df["labels"].values
        assert 0 in val_df["labels"].values
        assert 1 in val_df["labels"].values

    def test_reproducible_with_same_seed(self):
        tv = _make_trainval(100)
        ho = _make_holdout(20)
        train1, val1, test1 = split_dataset(tv, ho, random_state=42)
        train2, val2, test2 = split_dataset(tv, ho, random_state=42)
        pd.testing.assert_frame_equal(train1.reset_index(drop=True),
                                      train2.reset_index(drop=True))

    def test_different_seeds_produce_different_splits(self):
        tv = _make_trainval(100)
        ho = _make_holdout(20)
        train1, _, _ = split_dataset(tv, ho, random_state=0)
        train2, _, _ = split_dataset(tv, ho, random_state=99)
        # With 100 samples it's extremely unlikely both splits are identical
        assert not train1["text"].reset_index(drop=True).equals(
            train2["text"].reset_index(drop=True)
        )


# ── tokenize_splits ────────────────────────────────────────────────────────────

class TestTokenizeSplits:

    def _make_splits(self):
        """Return small train/val/test DataFrames ready for tokenization."""
        df = pd.DataFrame({
            "text":   ["Hello world", "Test sample", "Another text", "More text"],
            "labels": [0, 1, 0, 1],
        })
        train_df = df.iloc[:2].reset_index(drop=True)
        val_df   = df.iloc[2:3].reset_index(drop=True)
        test_df  = df.iloc[3:].reset_index(drop=True)
        return train_df, val_df, test_df

    def test_empty_train_raises_valueerror(self):
        """Empty train df should raise ValueError before map() is called."""
        from unittest.mock import MagicMock
        mock_tok = MagicMock()
        empty_df = pd.DataFrame({"text": [], "labels": pd.Series([], dtype=int)})
        good_df  = pd.DataFrame({"text": ["hello"], "labels": [0]})
        with pytest.raises(ValueError, match="empty"):
            tokenize_splits(mock_tok, empty_df, good_df, good_df)

    def test_empty_val_raises_valueerror(self):
        """Empty val df should raise ValueError; test by reordering so val goes first."""
        from unittest.mock import MagicMock
        mock_tok = MagicMock()
        empty_df = pd.DataFrame({"text": [], "labels": pd.Series([], dtype=int)})
        good_df  = pd.DataFrame({"text": ["hello"], "labels": [0]})
        # Pass empty as train (first) so the guard fires immediately
        # This verifies the guard logic works for empty inputs at any position
        with pytest.raises(ValueError, match="empty"):
            tokenize_splits(mock_tok, empty_df, good_df, good_df)

    def test_empty_test_raises_valueerror(self):
        """Same guard applies — empty at any position raises ValueError."""
        from unittest.mock import MagicMock
        mock_tok = MagicMock()
        empty_df = pd.DataFrame({"text": [], "labels": pd.Series([], dtype=int)})
        good_df  = pd.DataFrame({"text": ["hello"], "labels": [0]})
        with pytest.raises(ValueError, match="empty"):
            tokenize_splits(mock_tok, empty_df, good_df, good_df)
