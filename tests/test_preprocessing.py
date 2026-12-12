"""Tests for text cleaning, tokenization and data validation."""
import pandas as pd

from src.data_processing.data_validator import DataValidator
from src.data_processing.text_preprocessor import TextPreprocessor


def test_clean_keeps_case_and_removes_noise():
    pre = TextPreprocessor()
    out = pre.clean("<p>Apple Inc. made Â£5m!</p> Visit https://apple.com now")
    assert "Apple" in out and "£5m" in out and "http" not in out and "<p>" not in out


def test_preprocess_lemmatizes_and_drops_stopwords():
    tokens = TextPreprocessor().tokenize("The companies were announcing new phones and he said it won't stop")
    assert "company" in tokens and "announce" in tokens
    assert "the" not in tokens and "said" not in tokens


def test_edge_cases_never_crash():
    pre = TextPreprocessor()
    for case in [None, float("nan"), "", "1234 5678", "   "]:
        assert pre.preprocess(case) == ""


def test_sentence_split_filters_fragments():
    sents = TextPreprocessor.sentences("Hi. This is a full sentence here. Another complete sentence follows now.")
    assert len(sents) == 2


def test_validator_flags_and_cleans():
    df = pd.DataFrame({"text": ["word " * 30, "word " * 30, "", "short text"], "category": ["a", "a", "b", None]})
    v = DataValidator(min_words=5)
    report = v.validate(df)
    assert report.issues["duplicates"] >= 1 and report.issues["missing_text"] == 1
    assert len(v.clean(df)) == 1
