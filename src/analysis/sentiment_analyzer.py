"""
Advanced sentiment analysis with emotions, aspects, temporal tracking and anomaly detection.

* Article level score = mean VADER compound over sentences (whole article VADER saturates
  near +1/-1 on long texts, which the midterm showed).
* Confidence = agreement of sentence polarities plus distance from the neutral band.
* Emotions = seven emotion lexicon (from the midterm), per 1,000 words.
* Aspect sentiment = sentiment of sentences mentioning each entity or aspect term.
* Optional transformer model (DistilBERT SST-2) as a second opinion.
* Temporal tracking = sentiment per period and category; anomalies = rolling z-score spikes.
"""
from __future__ import annotations

import re
from collections import Counter
from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

from ..data_processing.text_preprocessor import TextPreprocessor
from ..utils.helpers import ensure_nltk, get_logger, device_index

log = get_logger("newsbot.sentiment")

EMOTION_LEXICON: Dict[str, set] = {
    "joy": {"win", "won", "celebrate", "happy", "delight", "success", "triumph", "love", "enjoy", "glory",
            "award", "praise", "cheer", "pleased", "thrill", "victory", "fun", "laugh", "proud", "best",
            "great", "excellent", "boost"},
    "trust": {"agree", "agreement", "support", "confidence", "confident", "reliable", "trust", "secure",
              "promise", "ally", "partner", "partnership", "endorse", "loyal", "honest", "stable",
              "guarantee", "commit", "commitment", "deal", "protect"},
    "anticipation": {"expect", "plan", "future", "forecast", "upcoming", "prepare", "launch", "soon",
                     "await", "predict", "hope", "aim", "target", "next", "prospect", "propose", "schedule"},
    "surprise": {"surprise", "shock", "unexpected", "sudden", "suddenly", "stun", "stunning", "astonish",
                 "remarkable", "dramatic", "unprecedented", "shocking", "amazing"},
    "fear": {"fear", "threat", "threaten", "risk", "warn", "warning", "danger", "dangerous", "crisis",
             "worry", "concern", "terror", "terrorism", "panic", "alarm", "uncertainty", "vulnerable",
             "scare", "afraid", "anxiety", "virus", "pandemic"},
    "anger": {"anger", "angry", "row", "fury", "furious", "outrage", "protest", "criticise", "criticize",
              "criticism", "condemn", "accuse", "blame", "clash", "dispute", "hostile", "slam", "rage",
              "fight", "attack", "ban", "sue", "lawsuit"},
    "sadness": {"loss", "lose", "lost", "death", "die", "died", "decline", "sad", "tragic", "mourn",
                "fail", "failure", "unemployment", "poor", "suffer", "collapse", "struggle",
                "disappointing", "disappoint", "grief", "victim"},
}
# Domain correction found in the midterm: these are routine sports vocabulary, not sadness
SPORTS_NEUTRAL = {"miss", "defeat", "injury", "injured", "beat", "lose", "lost"}

DEFAULT_ASPECTS = {
    "economy": ["economy", "economic", "inflation", "jobs", "growth", "market", "prices"],
    "government": ["government", "minister", "president", "parliament", "congress", "policy"],
    "technology": ["technology", "software", "internet", "phone", "ai", "computer", "digital"],
    "health": ["health", "hospital", "doctor", "vaccine", "virus", "patients"],
}


class SentimentAnalyzer:
    """Multi dimensional sentiment analysis for news text."""

    def __init__(self, pos_threshold: float = 0.05, neg_threshold: float = -0.05,
                 use_transformer: bool = False, transformer_model: Optional[str] = None):
        ensure_nltk()
        from nltk.sentiment import SentimentIntensityAnalyzer
        self.vader = SentimentIntensityAnalyzer()
        self.pos_t, self.neg_t = pos_threshold, neg_threshold
        self._lemmatizer = None
        self.transformer = None
        if use_transformer:
            self.transformer = self._load_transformer(transformer_model)

    @staticmethod
    def _load_transformer(model_name):
        try:
            from transformers import pipeline
            return pipeline("text-classification", model=model_name, device=device_index(), truncation=True)
        except Exception as exc:  # noqa: BLE001
            log.warning("Transformer sentiment unavailable (%s); VADER only", exc)
            return None

    # ------------------------------------------------------------------ helpers
    def label(self, score: float) -> str:
        if score >= self.pos_t:
            return "positive"
        if score <= self.neg_t:
            return "negative"
        return "neutral"

    def _lemmas(self, text: str) -> List[str]:
        if self._lemmatizer is None:
            from nltk.stem import WordNetLemmatizer
            self._lemmatizer = WordNetLemmatizer()
        words = re.findall(r"[a-z]+", str(text).lower())
        return [self._lemmatizer.lemmatize(self._lemmatizer.lemmatize(w), pos="v") for w in words]

    # ------------------------------------------------------------------ article level
    def emotions(self, text: str, category: Optional[str] = None) -> Dict[str, float]:
        """Emotion words per 1,000 words, with the sports vocabulary correction."""
        lemmas = self._lemmas(text)
        counts = Counter(lemmas)
        n = max(len(lemmas), 1)
        out = {}
        for emo, words in EMOTION_LEXICON.items():
            if category == "Sports" and emo in {"sadness", "anger"}:
                words = words - SPORTS_NEUTRAL
            out[emo] = 1000 * sum(counts[w] for w in words) / n
        return out

    def analyze_sentiment(self, article_text: str, category: Optional[str] = None,
                          aspects: Optional[Dict[str, List[str]]] = None) -> Dict:
        """Overall label, score, confidence, emotions, subjectivity, aspects and key phrases."""
        sentences = TextPreprocessor.sentences(article_text) or [str(article_text)]
        scores = np.array([self.vader.polarity_scores(s)["compound"] for s in sentences])
        mean = float(scores.mean()) if scores.size else 0.0
        label = self.label(mean)
        polar = scores[np.abs(scores) >= 0.05]
        agreement = float((np.sign(polar) == np.sign(mean)).mean()) if polar.size and label != "neutral" else 0.5
        confidence = float(np.clip(0.5 * agreement + 0.5 * min(abs(mean) / 0.5, 1.0), 0, 1))
        subjectivity = float((np.abs(scores) >= 0.3).mean()) if scores.size else 0.0
        order = np.argsort(scores)
        key_phrases = {
            "most_positive": sentences[order[-1]] if scores.size and scores[order[-1]] > 0.3 else None,
            "most_negative": sentences[order[0]] if scores.size and scores[order[0]] < -0.3 else None,
        }
        result = {
            "label": label, "score": round(mean, 4), "confidence": round(confidence, 3),
            "whole_text_compound": self.vader.polarity_scores(str(article_text)[:20000])["compound"],
            "subjectivity": round(subjectivity, 3), "volatility": round(float(scores.std()), 3),
            "emotions": self.emotions(article_text, category),
            "aspects": self.aspect_sentiment(sentences, aspects or DEFAULT_ASPECTS),
            "key_phrases": key_phrases, "n_sentences": len(sentences),
        }
        if self.transformer is not None:
            out = self.transformer(str(article_text)[:2000])[0]
            result["transformer"] = {"label": out["label"].lower(), "score": round(float(out["score"]), 3)}
        return result

    def aspect_sentiment(self, sentences: List[str], aspects: Dict[str, List[str]]) -> Dict[str, Dict]:
        """Average sentiment of the sentences that mention each aspect (or entity)."""
        out = {}
        for aspect, terms in aspects.items():
            pattern = re.compile(r"\b(" + "|".join(re.escape(t) for t in terms) + r")\b", re.IGNORECASE)
            hits = [self.vader.polarity_scores(s)["compound"] for s in sentences if pattern.search(s)]
            if hits:
                out[aspect] = {"score": round(float(np.mean(hits)), 3), "mentions": len(hits),
                               "label": self.label(float(np.mean(hits)))}
        return out

    def score_many(self, texts: Iterable[str]) -> pd.DataFrame:
        """Fast article level scores for a collection (sentence mean VADER)."""
        rows = []
        for t in texts:
            sents = TextPreprocessor.sentences(t) or [str(t)]
            s = float(np.mean([self.vader.polarity_scores(x)["compound"] for x in sents]))
            rows.append({"sentiment": s, "label": self.label(s)})
        return pd.DataFrame(rows)

    # ------------------------------------------------------------------ over time
    def track_sentiment_over_time(self, df: pd.DataFrame, date_col: str = "date", text_col: str = "text",
                                  group_col: Optional[str] = None, freq: str = "QE") -> pd.DataFrame:
        """Mean sentiment, share positive/negative and article count per period (and group)."""
        data = df.copy()
        if "sentiment" not in data.columns:
            data["sentiment"] = self.score_many(data[text_col])["sentiment"].values
        data[date_col] = pd.to_datetime(data[date_col])
        keys = [pd.Grouper(key=date_col, freq=freq)] + ([group_col] if group_col else [])
        grouped = data.groupby(keys)["sentiment"]
        out = pd.DataFrame({
            "mean_sentiment": grouped.mean(),
            "pct_positive": grouped.apply(lambda s: (s >= self.pos_t).mean()),
            "pct_negative": grouped.apply(lambda s: (s <= self.neg_t).mean()),
            "n_articles": grouped.size(),
        }).reset_index()
        return out[out["n_articles"] > 0]

    @staticmethod
    def detect_sentiment_anomalies(timeline: pd.DataFrame, value_col: str = "mean_sentiment",
                                   window: int = 4, z_threshold: float = 2.0,
                                   group_col: Optional[str] = None) -> pd.DataFrame:
        """Flag periods whose sentiment departs from the rolling baseline by more than z_threshold SDs."""
        def _flag(g):
            g = g.copy()
            base = g[value_col].rolling(window, min_periods=2).mean().shift(1)
            spread = g[value_col].rolling(window, min_periods=2).std().shift(1)
            overall = g[value_col].std() or 1e-9
            spread = spread.fillna(overall).replace(0, overall)
            g["z_score"] = (g[value_col] - base.fillna(g[value_col].mean())) / spread
            g["anomaly"] = g["z_score"].abs() >= z_threshold
            return g
        if group_col:
            return pd.concat([_flag(g) for _, g in timeline.groupby(group_col)], ignore_index=True)
        return _flag(timeline)
