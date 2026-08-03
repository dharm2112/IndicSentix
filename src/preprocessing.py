"""
preprocessing.py
----------------
Text preprocessing utilities for IndicSentix.

Provides:
    - clean_text()         : Normalize whitespace and strip control chars
    - is_romanized()       : Detect Latin-script (Romanized) input
    - build_label_map()    : Convert LABEL strings to integer ids
"""

import re
import logging

import pandas as pd

logger = logging.getLogger(__name__)

# ── Label mapping ──────────────────────────────────────────────────────────────
LABEL_MAP = {"Negative": 0, "Positive": 1}
ID2LABEL   = {0: "Negative", 1: "Positive"}

# Fraction of ASCII alphabetic chars above which text is deemed Romanized
ROMANIZED_THRESHOLD = 0.55

# Unicode control / invisible characters to strip from user input
# Covers: RTL mark, LTR mark, zero-width space, zero-width non-joiner, etc.
_CONTROL_CHAR_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060-\u2064\ufeff]")


def clean_text(text) -> str:
    """
    Normalize whitespace and strip invisible Unicode control characters.

    IndicBERT's SentencePiece tokenizer handles punctuation natively,
    so we keep all punctuation to preserve sentiment signals.

    Parameters
    ----------
    text : any
        Raw input. Non-string values are coerced to str safely.

    Returns
    -------
    str
        Cleaned, whitespace-normalized string.
    """
    try:
        # Guard: coerce None or non-string to empty string
        if text is None:
            return ""
        if not isinstance(text, str):
            text = str(text)

        # Strip invisible Unicode control characters (RTL marks, zero-width, etc.)
        text = _CONTROL_CHAR_RE.sub("", text)

        # Normalize all whitespace (tabs, newlines, multiple spaces) to single space
        return re.sub(r"\s+", " ", text).strip()

    except Exception as exc:
        logger.warning("clean_text failed on input type %s: %s", type(text), exc)
        return ""


def is_romanized(text) -> bool:
    """
    Return True if the majority of alphabetic characters in `text`
    are ASCII (Latin-script), indicating Romanized / transliterated input.

    Parameters
    ----------
    text : any
        Input text. Non-string values are coerced to str safely.

    Returns
    -------
    bool
    """
    try:
        # Guard: coerce None or non-string
        if text is None:
            return False
        if not isinstance(text, str):
            text = str(text)

        alpha_chars = [c for c in text if c.isalpha()]

        # Guard: no alphabetic characters at all
        if not alpha_chars:
            return False

        ascii_alpha = sum(1 for c in alpha_chars if ord(c) < 128)
        return (ascii_alpha / len(alpha_chars)) >= ROMANIZED_THRESHOLD

    except Exception as exc:
        logger.warning("is_romanized failed: %s", exc)
        return False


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

    Raises
    ------
    KeyError
        If `label_col` is not present in `df`.
    ValueError
        If any rows contain label values not in LABEL_MAP.
    """
    # Guard: column must exist
    if label_col not in df.columns:
        raise KeyError(
            f"Label column '{label_col}' not found in DataFrame. "
            f"Available columns: {list(df.columns)}"
        )

    out = df.copy()
    out["labels"] = out[label_col].map(LABEL_MAP)

    # Guard: unknown label strings silently become NaN — catch and raise clearly
    unknown_mask = out["labels"].isna()
    if unknown_mask.any():
        unknown_vals = out.loc[unknown_mask, label_col].unique().tolist()
        raise ValueError(
            f"Unknown label value(s) found in column '{label_col}': {unknown_vals}. "
            f"Expected one of: {list(LABEL_MAP.keys())}"
        )

    return out
