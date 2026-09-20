"""
test_preprocessing.py
---------------------
Unit tests for src/preprocessing.py

Covers:
    - clean_text()      : whitespace normalization, control chars, None input
    - is_romanized()    : ASCII-dominant vs Devanagari/Indic text detection
    - build_label_map() : correct label mapping, missing column, unknown labels
"""

import pytest
import pandas as pd

from src.preprocessing import clean_text, is_romanized, build_label_map, LABEL_MAP


# ── clean_text ─────────────────────────────────────────────────────────────────

class TestCleanText:

    def test_basic_whitespace_normalization(self):
        """Multiple spaces and tabs collapse to single space."""
        assert clean_text("hello   world\t!") == "hello world !"

    def test_leading_trailing_whitespace_stripped(self):
        assert clean_text("  hello  ") == "hello"

    def test_newlines_normalized(self):
        assert clean_text("line1\nline2\r\nline3") == "line1 line2 line3"

    def test_none_returns_empty_string(self):
        """Guard: None input should return empty string, not raise."""
        assert clean_text(None) == ""

    def test_non_string_coerced(self):
        """Guard: integers and floats coerced to str."""
        assert clean_text(42) == "42"
        assert clean_text(3.14) == "3.14"

    def test_control_chars_stripped(self):
        """Invisible Unicode control characters should be removed."""
        text_with_zwsp = "hello\u200bworld"   # zero-width space
        assert clean_text(text_with_zwsp) == "helloworld"

    def test_rtl_mark_stripped(self):
        """RTL mark (U+200F) should be removed."""
        assert clean_text("abc\u200fdef") == "abcdef"

    def test_empty_string_returns_empty(self):
        assert clean_text("") == ""

    def test_already_clean_unchanged(self):
        text = "This is a clean sentence."
        assert clean_text(text) == text

    def test_indic_text_preserved(self):
        """Hindi text should not be altered beyond whitespace normalization."""
        hindi = "यह एक परीक्षण है"
        assert clean_text(hindi) == hindi

    def test_bom_stripped(self):
        """BOM character (U+FEFF) should be stripped."""
        assert clean_text("\ufeffhello") == "hello"


# ── is_romanized ───────────────────────────────────────────────────────────────

class TestIsRomanized:

    def test_pure_english_is_romanized(self):
        assert is_romanized("This is a great product!") is True

    def test_pure_hindi_is_not_romanized(self):
        assert is_romanized("यह एक अच्छा उत्पाद है") is False

    def test_pure_tamil_is_not_romanized(self):
        assert is_romanized("இது ஒரு நல்ல தயாரிப்பு") is False

    def test_none_returns_false(self):
        """Guard: None input should return False, not raise."""
        assert is_romanized(None) is False

    def test_empty_string_returns_false(self):
        """Guard: no alphabetic chars → False."""
        assert is_romanized("") is False

    def test_only_digits_returns_false(self):
        """Digits are not alphabetic — no alpha chars → False."""
        assert is_romanized("12345 !@#") is False

    def test_mostly_ascii_above_threshold(self):
        """>= 55% ASCII alpha → True."""
        # 'abc' (3 ASCII) + 'य' (1 non-ASCII) → 3/4 = 75% → True
        assert is_romanized("abcय") is True

    def test_mostly_non_ascii_below_threshold(self):
        """< 55% ASCII alpha → False."""
        # 'a' (1 ASCII) + 'यहब' (3 non-ASCII) → 1/4 = 25% → False
        assert is_romanized("aयहब") is False

    def test_non_string_coerced(self):
        """Non-string values are coerced to str."""
        result = is_romanized(12345)
        # "12345" has no alpha chars → False
        assert result is False

    def test_mixed_romanized_text(self):
        """Mixed sentence where English dominates."""
        assert is_romanized("This is a mix with एक Hindi word") is True


# ── build_label_map ────────────────────────────────────────────────────────────

class TestBuildLabelMap:

    def _make_df(self, labels, col="LABEL"):
        return pd.DataFrame({col: labels})

    def test_positive_negative_mapping(self):
        df  = self._make_df(["Positive", "Negative", "Positive"])
        out = build_label_map(df)
        assert list(out["labels"]) == [1, 0, 1]

    def test_original_df_not_mutated(self):
        """build_label_map should return a copy, not mutate in place."""
        df  = self._make_df(["Positive", "Negative"])
        _   = build_label_map(df)
        assert "labels" not in df.columns

    def test_label_col_not_found_raises_keyerror(self):
        df = pd.DataFrame({"wrong_col": ["Positive"]})
        with pytest.raises(KeyError):
            build_label_map(df, label_col="LABEL")

    def test_unknown_label_raises_valueerror(self):
        df = self._make_df(["Positive", "Unknown", "Negative"])
        with pytest.raises(ValueError, match="Unknown label value"):
            build_label_map(df)

    def test_custom_label_col(self):
        df  = pd.DataFrame({"MY_LABEL": ["Positive", "Negative"]})
        out = build_label_map(df, label_col="MY_LABEL")
        assert list(out["labels"]) == [1, 0]

    def test_all_positive(self):
        df  = self._make_df(["Positive"] * 5)
        out = build_label_map(df)
        assert list(out["labels"]) == [1, 1, 1, 1, 1]

    def test_all_negative(self):
        df  = self._make_df(["Negative"] * 3)
        out = build_label_map(df)
        assert list(out["labels"]) == [0, 0, 0]

    def test_label_map_constants_correct(self):
        """LABEL_MAP should map Negative→0, Positive→1."""
        assert LABEL_MAP["Negative"] == 0
        assert LABEL_MAP["Positive"] == 1
        assert len(LABEL_MAP) == 2

    def test_single_row_positive(self):
        df  = self._make_df(["Positive"])
        out = build_label_map(df)
        assert out["labels"].iloc[0] == 1

    def test_single_row_negative(self):
        df  = self._make_df(["Negative"])
        out = build_label_map(df)
        assert out["labels"].iloc[0] == 0
