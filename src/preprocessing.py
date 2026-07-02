"""
preprocessing.py
----------------
Text preprocessing utilities for IndicSentix.

Provides:
    - clean_text()         : Normalize whitespace in raw Indic text
    - is_romanized()       : Detect Latin-script (Romanized) input
    - build_label_map()    : Convert LABEL strings to integer ids
"""

import re
import pandas as pd

# ── Label mapping ──────────────────────────────────────────────────────────────
LABEL_MAP = {"Negative": 0, "Positive": 1}
ID2LABEL   = {0: "Negative", 1: "Positive"}

# Fraction of ASCII alphabetic chars above which text is deemed Romanized
ROMANIZED_THRESHOLD = 0.55


def clean_text(text: str) -> str:
    """
    Normalize whitespace in `text`.

    IndicBERT's SentencePiece tokenizer handles punctuation natively,
    so we deliberately keep all punctuation to preserve sentiment signals.

    Parameters
    ----------
    text : str
        Raw input string.

    Returns
    -------
    str
        Whitespace-normalized string.
    """
    return re.sub(r"\s+", " ", text).strip()


def is_romanized(text: str) -> bool:
    """
    Return True if the majority of alphabetic characters in `text`
    are ASCII (Latin-script), indicating Romanized / transliterated input.

    Parameters
    ----------
    text : str
        Input text.

    Returns
    -------
    bool
    """
    alpha_chars = [c for c in text if c.isalpha()]
    if not alpha_chars:
        return False
    ascii_alpha = sum(1 for c in alpha_chars if ord(c) < 128)
    return (ascii_alpha / len(alpha_chars)) >= ROMANIZED_THRESHOLD


def build_label_map(df: pd.DataFrame, label_col: str = "LABEL") -> pd.DataFrame:
    """
    Add an integer ``labels`` column to `df` by mapping LABEL strings.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing a string label column.
    label_col : str
        Name of the label column (default: ``"LABEL"``).

    Returns
    -------
    pd.DataFrame
        Copy of `df` with an added ``labels`` column (0 = Negative, 1 = Positive).
    """
    out = df.copy()
    out["labels"] = out[label_col].map(LABEL_MAP)
    return out
