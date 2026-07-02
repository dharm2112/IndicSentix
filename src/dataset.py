"""
dataset.py
----------
Dataset loading and splitting utilities for IndicSentix.

Provides:
    - load_indic_sentiment()  : Download all 13 ai4bharat/IndicSentiment configs
    - split_dataset()         : Create stratified train / val / test splits
    - tokenize_splits()       : Tokenize HuggingFace Dataset splits
"""

import pandas as pd
from typing import Tuple, List, Optional
from sklearn.model_selection import train_test_split
from datasets import load_dataset, Dataset

from src.preprocessing import build_label_map, clean_text

# All 13 language configs in ai4bharat/IndicSentiment
ALL_CONFIGS: List[str] = [
    "translation-as", "translation-bn", "translation-bd", "translation-gu",
    "translation-hi", "translation-kn", "translation-ml", "translation-mr",
    "translation-or", "translation-pa", "translation-ta", "translation-te",
    "translation-ur",
]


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
    """
    if configs is None:
        configs = ALL_CONFIGS

    trainval_dfs, holdout_dfs = [], []

    for cfg in configs:
        try:
            raw = load_dataset("ai4bharat/IndicSentiment", cfg, trust_remote_code=True)
            trainval_dfs.append(raw["test"].to_pandas())
            holdout_dfs.append(raw["validation"].to_pandas())
            if verbose:
                print(f"  Loaded {cfg}")
        except Exception as e:
            if verbose:
                print(f"  Error loading {cfg}: {e}")

    if not trainval_dfs:
        raise ValueError("No configs could be loaded!")

    trainval_df = (
        pd.concat(trainval_dfs, ignore_index=True)[["INDIC REVIEW", "LABEL"]]
        .dropna()
    )
    holdout_df = (
        pd.concat(holdout_dfs, ignore_index=True)[["INDIC REVIEW", "LABEL"]]
        .dropna()
    )

    trainval_df["INDIC REVIEW"] = trainval_df["INDIC REVIEW"].str.strip()
    holdout_df["INDIC REVIEW"]  = holdout_df["INDIC REVIEW"].str.strip()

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
        Fraction of ``trainval_df`` to use as validation set.
    random_state : int
        Random seed for reproducibility.

    Returns
    -------
    train_df, val_df, test_df : pd.DataFrame
        Each with ``text`` and ``labels`` columns ready for tokenization.
    """
    train_src, val_src = train_test_split(
        trainval_df,
        test_size=val_size,
        random_state=random_state,
        stratify=trainval_df["LABEL"],
    )
    test_src = holdout_df.copy()

    result = []
    for df in [train_src, val_src, test_src]:
        df = df.rename(columns={"INDIC REVIEW": "text", "LABEL": "label_str"})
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
    """
    def _tok(batch):
        return tokenizer(
            batch["text"],
            padding="max_length",
            truncation=True,
            max_length=max_length,
        )

    cols = ["input_ids", "attention_mask", "labels"]
    datasets = []
    for df in [train_df, val_df, test_df]:
        ds = Dataset.from_pandas(df)
        ds = ds.map(_tok, batched=True)
        ds = ds.with_format("torch", columns=cols)
        datasets.append(ds)

    return tuple(datasets)  # tr_ds, va_ds, te_ds
