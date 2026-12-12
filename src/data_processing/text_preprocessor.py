"""
Text preprocessing (enhanced from the midterm NewsBot).

Two kinds of output are produced on purpose:
* ``clean`` keeps sentences, case and punctuation for NER, parsing, sentiment and
  summarization (those models need the original structure).
* ``preprocess`` returns lowercase, lemmatized content words for bag of words models
  (TF-IDF, topic models).
"""
from __future__ import annotations

import html
import re
import unicodedata
from typing import Iterable, List, Optional

from ..utils.helpers import ensure_nltk

NEWS_STOPWORDS = {
    "said", "say", "says", "mr", "mrs", "ms", "also", "would", "could", "year", "years",
    "one", "two", "new", "told", "bbc", "news", "people", "time", "last", "first", "get",
    "make", "made", "like", "just", "many", "much", "well", "still", "way", "may", "us",
    "use", "including", "according", "week", "day", "back", "take", "going", "set", "huffpost", "newsbrief",
}

CONTRACTIONS = {
    "won't": "will not", "can't": "cannot", "n't": " not", "'re": " are", "'s": "",
    "'d": " would", "'ll": " will", "'ve": " have", "'m": " am",
}


class TextPreprocessor:
    """Configurable cleaning, tokenization and lemmatization pipeline."""

    def __init__(self, extra_stopwords: Optional[Iterable[str]] = None, min_token_len: int = 3,
                 language: str = "english"):
        ensure_nltk()
        from nltk.corpus import stopwords
        from nltk.stem import WordNetLemmatizer
        self.lemmatizer = WordNetLemmatizer()
        try:
            base = set(stopwords.words(language))
        except OSError:
            base = set(stopwords.words("english"))
        self.stopwords = base | NEWS_STOPWORDS | set(extra_stopwords or [])
        self.min_token_len = min_token_len

    # ------------------------------------------------------------------ cleaning
    @staticmethod
    def normalize(text) -> str:
        """Fix encoding artifacts, HTML, URLs and whitespace while keeping case and punctuation."""
        if text is None:
            return ""
        if isinstance(text, float) and text != text:  # NaN
            return ""
        text = str(text).replace("Â£", "£").replace(" ", " ")
        text = html.unescape(text)
        text = re.sub(r"<[^>]+>", " ", text)
        text = re.sub(r"https?://\S+|www\.\S+", " ", text)
        text = re.sub(r"\S+@\S+\.\S+", " ", text)
        text = text.replace("’", "'").replace("“", '"').replace("”", '"')
        return re.sub(r"\s+", " ", text).strip()

    @staticmethod
    def expand_contractions(text: str) -> str:
        """won't -> will not, can't -> cannot, n't -> not, ..."""
        for key in ("won't", "can't"):
            text = re.sub(key, CONTRACTIONS[key], text, flags=re.IGNORECASE)
        for suffix in ("n't", "'re", "'s", "'d", "'ll", "'ve", "'m"):
            text = text.replace(suffix, CONTRACTIONS[suffix])
        return text

    def clean(self, text) -> str:
        """Light cleaning that preserves sentence structure (for spaCy, VADER, summarizers)."""
        return self.normalize(text)

    def basic_clean(self, text) -> str:
        """Lowercase, ascii folded, letters only."""
        text = self.expand_contractions(self.normalize(text).lower())
        text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
        text = re.sub(r"[^a-z\s]", " ", text)
        return re.sub(r"\s+", " ", text).strip()

    # ------------------------------------------------------------------ tokens
    def tokenize(self, text) -> List[str]:
        """Clean, tokenize, drop stopwords and short tokens, lemmatize (noun then verb)."""
        from nltk.tokenize import word_tokenize
        cleaned = self.basic_clean(text)
        if not cleaned:
            return []
        tokens = []
        for tok in word_tokenize(cleaned):
            if tok in self.stopwords:
                continue
            lemma = self.lemmatizer.lemmatize(self.lemmatizer.lemmatize(tok), pos="v")
            if len(lemma) >= self.min_token_len and lemma not in self.stopwords:
                tokens.append(lemma)
        return tokens

    def preprocess(self, text) -> str:
        """Tokens joined with spaces, ready for TF-IDF or topic models."""
        return " ".join(self.tokenize(text))

    def preprocess_many(self, texts: Iterable) -> List[str]:
        return [self.preprocess(t) for t in texts]

    @staticmethod
    def sentences(text) -> List[str]:
        """Split text into sentences (NLTK punkt), dropping fragments under 4 words."""
        ensure_nltk()
        from nltk.tokenize import sent_tokenize
        text = TextPreprocessor.normalize(text)
        if not text:
            return []
        return [s.strip() for s in sent_tokenize(text) if len(s.split()) >= 4]
