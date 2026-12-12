"""
NewsBot 2.0 configuration management.

All tunable settings live here so that notebooks, tests and the integrated system
share one source of truth. Values can be overridden with environment variables
(prefix NEWSBOT_) or by passing keyword arguments to ``Settings``.

Example
-------
>>> from config.settings import Settings
>>> cfg = Settings(n_topics=12)
>>> cfg.n_topics
12
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _env(name: str, default):
    """Read NEWSBOT_<NAME> from the environment, cast to the default's type."""
    raw = os.environ.get(f"NEWSBOT_{name.upper()}")
    if raw is None:
        return default
    if isinstance(default, bool):
        return raw.lower() in {"1", "true", "yes"}
    try:
        return type(default)(raw)
    except (TypeError, ValueError):
        return default


@dataclass
class Settings:
    """Central configuration object for every NewsBot 2.0 component."""

    # ---------------------------------------------------------------- paths
    project_root: Path = PROJECT_ROOT
    data_dir: Path = PROJECT_ROOT / "data"
    raw_dir: Path = PROJECT_ROOT / "data" / "raw"
    processed_dir: Path = PROJECT_ROOT / "data" / "processed"
    models_dir: Path = PROJECT_ROOT / "data" / "models"
    results_dir: Path = PROJECT_ROOT / "data" / "results"

    # ---------------------------------------------------------------- data
    bbc_url: str = ("https://raw.githubusercontent.com/suraj-deshmukh/"
                    "BBC-Dataset-News-Classification/master/dataset/dataset.csv")
    max_articles: int = 2000
    dated_news_sample: int = 6000          # HuffPost News Category sample size
    multilingual_languages: List[str] = field(
        default_factory=lambda: ["english", "spanish", "french", "portuguese"])
    multilingual_per_language: int = 60
    random_state: int = 42

    # ---------------------------------------------------------------- classification
    tfidf_max_features: int = 15000
    tfidf_ngram_range: tuple = (1, 2)
    confidence_threshold: float = 0.60     # below this a prediction is flagged for review
    multilabel_threshold: float = 0.25     # secondary labels above this probability are reported

    # ---------------------------------------------------------------- topic modeling
    n_topics: int = 10
    topic_method: str = "lda"              # "lda" or "nmf"
    topic_max_features: int = 5000

    # ---------------------------------------------------------------- language models
    use_transformers: bool = True          # set False to force lightweight fallbacks
    summarization_model: str = "sshleifer/distilbart-cnn-12-6"
    generation_model: str = "google/flan-t5-base"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    multilingual_embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    sentiment_model: str = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"
    translation_model_template: str = "Helsinki-NLP/opus-mt-{src}-{tgt}"

    # ---------------------------------------------------------------- sentiment
    sentiment_positive_threshold: float = 0.05
    sentiment_negative_threshold: float = -0.05
    anomaly_z_threshold: float = 2.0

    # ---------------------------------------------------------------- conversation
    max_results: int = 5
    max_history: int = 20

    # ---------------------------------------------------------------- performance
    batch_size: int = 32
    spacy_model: str = "en_core_web_sm"
    log_level: str = "INFO"

    def __post_init__(self):
        for name, value in list(asdict(self).items()):
            if isinstance(value, (str, int, float, bool)) and not isinstance(value, Path):
                setattr(self, name, _env(name, value))
        for d in (self.data_dir, self.raw_dir, self.processed_dir, self.models_dir, self.results_dir):
            Path(d).mkdir(parents=True, exist_ok=True)

    def to_dict(self) -> Dict:
        """Settings as a plain dictionary (paths converted to strings)."""
        return {k: (str(v) if isinstance(v, Path) else v) for k, v in asdict(self).items()}


# Language metadata shared by the multilingual components
LANGUAGE_NAMES: Dict[str, str] = {
    "en": "English", "es": "Spanish", "fr": "French", "pt": "Portuguese",
    "de": "German", "it": "Italian",
}
XLSUM_CODES: Dict[str, str] = {
    "english": "en", "spanish": "es", "french": "fr", "portuguese": "pt",
}
