"""
dataset.py
----------
Dataset loading and splitting utilities for IndicSentix.

Provides:
    - load_indic_sentiment()  : Download all 13 ai4bharat/IndicSentiment configs
    - split_dataset()         : Create stratified train / val / test splits
    - tokenize_splits()       : Tokenize HuggingFace Dataset splits
"""

import logging

import pandas as pd
from typing import Tuple, List, Optional
from sklearn.model_selection import train_test_split
from datasets import load_dataset, Dataset

from src.preprocessing import build_label_map, clean_text

logger = logging.getLogger(__name__)

# All 13 language configs in ai4bharat/IndicSentiment
ALL_CONFIGS: List[str] = [
    "translation-as", "translation-bn", "translation-bd", "translation-gu",
    "translation-hi", "translation-kn", "translation-ml", "translation-mr",
    "translation-or", "translation-pa", "translation-ta", "translation-te",
    "translation-ur",
]

# Required columns expected from the HuggingFace dataset schema
_REQUIRED_COLS = ["INDIC REVIEW", "LABEL"]


def load_indic_sentiment(
    configs: Optional[List[str]] = None,
    verbose: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Download and concatenate the ai4bharat/IndicSentiment dataset.

    Parameters
    ----------
    configs : list of str, optional
        Language config keys to load. Defaults to all 13 languages.
    verbose : bool
        Print progress messages.

    Returns
    -------
    trainval_df : pd.DataFrame
        Concatenated ``test`` splits (used as train+val source).
    holdout_df : pd.DataFrame
        Concatenated ``validation`` splits (held-out test set).

    Raises
    ------
    ValueError
        If no configs loaded successfully, or required columns are missing.
    """
    if configs is None:
        configs = ALL_CONFIGS

    trainval_dfs, holdout_dfs = [], []

    for cfg in configs:
        try:
            raw = load_dataset("ai4bharat/IndicSentiment", cfg, trust_remote_code=True)

            # Guard: check both expected split keys exist
            if "test" not in raw:
                logger.warning("Config '%s' has no 'test' split — skipping.", cfg)
                continue
            if "validation" not in raw:
                logger.warning("Config '%s' has no 'validation' split — skipping.", cfg)
                continue

            trainval_dfs.append(raw["test"].to_pandas())
            holdout_dfs.append(raw["validation"].to_pandas())

            if verbose:
                print(f"  Loaded {cfg}")

        except Exception as exc:
            # Log individual config failure and continue loading others
            if verbose:
                print(f"  Error loading {cfg}: {exc}")
            logger.warning("Failed to load config '%s': %s", cfg, exc)

    # Guard: at least one config must have loaded
    if not trainval_dfs:
        raise ValueError(
            "No configs could be loaded from ai4bharat/IndicSentiment. "
            "Check your network connection or the config names."
        )

    trainval_df = pd.concat(trainval_dfs, ignore_index=True)
    holdout_df  = pd.concat(holdout_dfs,  ignore_index=True)

    # Guard: required columns must exist after concat (schema may change upstream)
    for df_name, df in [("trainval", trainval_df), ("holdout", holdout_df)]:
        missing = [c for c in _REQUIRED_COLS if c not in df.columns]
        if missing:
            raise ValueError(
                f"{df_name} DataFrame is missing expected columns: {missing}. "
                f"Got: {list(df.columns)}"
            )

    trainval_df = trainval_df[_REQUIRED_COLS].dropna()
    holdout_df  = holdout_df[_REQUIRED_COLS].dropna()

    trainval_df["INDIC REVIEW"] = trainval_df["INDIC REVIEW"].str.strip()
    holdout_df["INDIC REVIEW"]  = holdout_df["INDIC REVIEW"].str.strip()

    # Guard: warn if either split ended up empty after dropna
    if trainval_df.empty:
        raise ValueError("trainval DataFrame is empty after removing NaN rows.")
    if holdout_df.empty:
        logger.warning("holdout DataFrame is empty after removing NaN rows.")

    return trainval_df, holdout_df


def split_dataset(
    trainval_df: pd.DataFrame,
    holdout_df: pd.DataFrame,
    val_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Create stratified train / val / test DataFrames.

    Parameters
    ----------
    trainval_df : pd.DataFrame
        Source DataFrame with ``INDIC REVIEW`` and ``LABEL`` columns.
    holdout_df : pd.DataFrame
        Held-out test DataFrame with the same columns.
    val_size : float
        Fraction of ``trainval_df`` to use as validation set. Must be in (0, 1).
    random_state : int
        Random seed for reproducibility.

    Returns
    -------
    train_df, val_df, test_df : pd.DataFrame
        Each with ``text`` and ``labels`` columns ready for tokenization.

    Raises
    ------
    ValueError
        If inputs are empty or val_size is out of range.
    """
    # Guard: validate val_size range
    if not (0.0 < val_size < 1.0):
        raise ValueError(
            f"val_size must be in (0.0, 1.0), got {val_size}."
        )

    # Guard: trainval_df must not be empty
    if trainval_df.empty:
        raise ValueError("trainval_df is empty — cannot split.")

    # Stratified split — fall back to non-stratified if only 1 class present
    unique_labels = trainval_df["LABEL"].nunique()
    try:
        if unique_labels < 2:
            logger.warning(
                "Only %d unique label(s) in trainval_df — falling back to "
                "non-stratified split.", unique_labels
            )
            train_src, val_src = train_test_split(
                trainval_df, test_size=val_size, random_state=random_state
            )
        else:
            train_src, val_src = train_test_split(
                trainval_df,
                test_size=val_size,
                random_state=random_state,
                stratify=trainval_df["LABEL"],
            )
    except ValueError as exc:
        # Fallback if stratify still fails (e.g., class too small for split ratio)
        logger.warning(
            "Stratified split failed (%s) — falling back to random split.", exc
        )
        train_src, val_src = train_test_split(
            trainval_df, test_size=val_size, random_state=random_state
        )

    test_src = holdout_df.copy()

    result = []
    for df in [train_src, val_src, test_src]:
        # Guard: skip renaming if columns already have target names
        rename_map = {}
        if "INDIC REVIEW" in df.columns:
            rename_map["INDIC REVIEW"] = "text"
        if "LABEL" in df.columns:
            rename_map["LABEL"] = "label_str"

        df = df.rename(columns=rename_map)
        df = build_label_map(df, label_col="label_str")
        result.append(df[["text", "labels"]].reset_index(drop=True))

    return tuple(result)  # train_df, val_df, test_df


def tokenize_splits(tokenizer, train_df, val_df, test_df, max_length: int = 128):
    """
    Convert pandas DataFrames to tokenized HuggingFace Datasets.

    Parameters
    ----------
    tokenizer : transformers tokenizer
        Loaded tokenizer instance.
    train_df, val_df, test_df : pd.DataFrame
        DataFrames with ``text`` and ``labels`` columns.
    max_length : int
        Tokenizer max sequence length.

    Returns
    -------
    tr_ds, va_ds, te_ds : datasets.Dataset
        Tokenized and formatted for PyTorch training.

    Raises
    ------
    ValueError
        If any input DataFrame is empty.
    """
    def _tok(batch):
        return tokenizer(
            batch["text"],
            padding="max_length",
            truncation=True,
            max_length=max_length,
        )

    datasets_out = []
    split_names  = ["train", "val", "test"]

    for name, df in zip(split_names, [train_df, val_df, test_df]):
        # Guard: empty DataFrame would produce an unusable Dataset
        if df.empty:
            raise ValueError(
                f"The '{name}' DataFrame is empty — cannot tokenize."
            )

        ds = Dataset.from_pandas(df)
        ds = ds.map(_tok, batched=True)

        # Guard: check tokenizer produced the expected columns before formatting
        missing_cols = [c for c in ["input_ids", "attention_mask"] if c not in ds.column_names]
        if missing_cols:
            raise ValueError(
                f"Tokenizer did not produce expected columns for split '{name}': "
                f"missing {missing_cols}. Got: {ds.column_names}"
            )

        # Use only columns that actually exist (token_type_ids may or may not be present)
        fmt_cols = [c for c in ["input_ids", "attention_mask", "token_type_ids", "labels"]
                    if c in ds.column_names]

        ds = ds.with_format("torch", columns=fmt_cols)
        datasets_out.append(ds)

    return tuple(datasets_out)  # tr_ds, va_ds, te_ds
