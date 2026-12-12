"""Feature extraction: TF-IDF, distinctive terms, engineered linguistic features and embeddings."""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from ..utils.helpers import ensure_nltk


class FeatureExtractor:
    """Wraps a TF-IDF vectorizer and adds category level term analysis and meta features."""

    def __init__(self, max_features: int = 15000, ngram_range=(1, 2), min_df: int = 2,
                 max_df: float = 0.8, sublinear_tf: bool = True):
        self.vectorizer = TfidfVectorizer(max_features=max_features, ngram_range=tuple(ngram_range),
                                          min_df=min_df, max_df=max_df, sublinear_tf=sublinear_tf)
        self.matrix = None

    def fit_transform(self, processed_texts: Sequence[str]):
        self.matrix = self.vectorizer.fit_transform(processed_texts)
        return self.matrix

    def transform(self, processed_texts: Sequence[str]):
        return self.vectorizer.transform(processed_texts)

    @property
    def vocabulary(self) -> np.ndarray:
        return self.vectorizer.get_feature_names_out()

    def top_terms_by_group(self, labels: Sequence[str], n: int = 10, distinctive: bool = True) -> Dict[str, List]:
        """Top terms per label; distinctive=True ranks by lift over the other labels."""
        if self.matrix is None:
            raise RuntimeError("call fit_transform first")
        labels = np.asarray(labels)
        vocab = self.vocabulary
        out = {}
        for lab in pd.unique(labels):
            mask = labels == lab
            inside = np.asarray(self.matrix[mask].mean(axis=0)).ravel()
            score = inside - np.asarray(self.matrix[~mask].mean(axis=0)).ravel() if distinctive else inside
            idx = np.argsort(score)[::-1][:n]
            out[lab] = [(vocab[i], float(score[i])) for i in idx]
        return out

    @staticmethod
    def meta_features(texts: Sequence[str]) -> pd.DataFrame:
        """Length, punctuation, number and quotation features that describe writing style."""
        ensure_nltk()
        from nltk.sentiment import SentimentIntensityAnalyzer
        sia = SentimentIntensityAnalyzer()
        rows = []
        for t in texts:
            t = str(t)
            words = t.split()
            n = max(len(words), 1)
            rows.append({
                "n_words": len(words),
                "avg_word_len": float(np.mean([len(w) for w in words])) if words else 0.0,
                "digit_ratio": sum(c.isdigit() for c in t) / max(len(t), 1),
                "quote_count": t.count('"'),
                "capital_ratio": sum(w[:1].isupper() for w in words) / n,
                "vader_compound": sia.polarity_scores(t[:5000])["compound"],
            })
        return pd.DataFrame(rows)
