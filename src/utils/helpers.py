"""Shared helper functions: logging, NLTK/spaCy resource loading, optional imports."""
from __future__ import annotations

import importlib
import logging
import os
from functools import lru_cache
import warnings
from typing import Optional

warnings.filterwarnings("ignore", message=".*max_new_tokens.*")
warnings.filterwarnings("ignore", message=".*min_new_tokens.*")

_LOG_FORMAT = "%(asctime)s | %(name)s | %(levelname)s | %(message)s"


def get_logger(name: str, level: str = "INFO") -> logging.Logger:
    """Return a module logger with a consistent format."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(_LOG_FORMAT, "%H:%M:%S"))
        logger.addHandler(handler)
        logger.propagate = False
    logger.setLevel(getattr(logging, str(level).upper(), logging.INFO))
    return logger


log = get_logger("newsbot")


def optional_import(module: str):
    """Import a module if it is installed, otherwise return None (never raises)."""
    try:
        return importlib.import_module(module)
    except Exception:  # ImportError, or a broken dependency chain
        return None


_NLTK_PACKAGES = {
    "punkt": "tokenizers/punkt", "punkt_tab": "tokenizers/punkt_tab",
    "stopwords": "corpora/stopwords", "wordnet": "corpora/wordnet",
    "omw-1.4": "corpora/omw-1.4", "vader_lexicon": "sentiment/vader_lexicon",
    "averaged_perceptron_tagger_eng": "taggers/averaged_perceptron_tagger_eng",
}


@lru_cache(maxsize=1)
def ensure_nltk() -> bool:
    """Download the NLTK resources NewsBot needs (only those that are missing)."""
    import nltk
    os.environ.setdefault("NLTK_ALLOW_PROXIED_URLOPEN", "1")
    ok = True
    for pkg, path in _NLTK_PACKAGES.items():
        try:
            nltk.data.find(path)
        except LookupError:
            try:
                ok &= bool(nltk.download(pkg, quiet=True))
            except Exception:
                ok = False
    return ok


@lru_cache(maxsize=4)
def load_spacy(model: str = "en_core_web_sm"):
    """Load a spaCy pipeline, downloading the model on first use if needed."""
    import spacy
    try:
        return spacy.load(model)
    except OSError:
        log.info("Downloading spaCy model %s ...", model)
        from spacy.cli import download
        download(model)
        return spacy.load(model)


def device_index() -> int:
    """Return 0 if a CUDA GPU is available (for transformers pipelines), else -1."""
    torch = optional_import("torch")
    try:
        return 0 if torch is not None and torch.cuda.is_available() else -1
    except Exception:
        return -1


class Seq2SeqModel:
    """Thin wrapper around a Hugging Face encoder-decoder model (BART, T5, MarianMT).

    Uses AutoTokenizer + AutoModelForSeq2SeqLM + generate() directly, which works across
    transformers versions (task pipelines were reorganised in transformers 5).
    """

    def __init__(self, model_name: str):
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        self.name = model_name
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(self.device).eval()
        try:  # we always pass max_new_tokens / min_new_tokens, so drop the model's length defaults
            from transformers.utils import logging as hf_logging
            hf_logging.set_verbosity_error()
            self.model.generation_config.max_length = None
            self.model.generation_config.min_length = 0
        except Exception:
            pass
        self.prefix = ""  # target language token for multilingual MarianMT models, e.g. ">>pt_br<< "

    def generate(self, texts, max_new_tokens: int = 128, min_new_tokens: int = 0, num_beams: int = 4,
                 max_input_tokens: int = 1024, batch_size: int = 8, **kwargs):
        single = isinstance(texts, str)
        texts = [texts] if single else list(texts)
        outputs = []
        for i in range(0, len(texts), batch_size):
            batch = self.tokenizer([self.prefix + t for t in texts[i:i + batch_size]], return_tensors="pt", padding=True,
                                   truncation=True, max_length=max_input_tokens).to(self.device)
            with self.torch.no_grad():
                ids = self.model.generate(**batch, max_new_tokens=max_new_tokens, min_new_tokens=min_new_tokens,
                                          num_beams=num_beams, early_stopping=True, **kwargs)
            outputs += self.tokenizer.batch_decode(ids, skip_special_tokens=True)
        outputs = [o.strip() for o in outputs]
        return outputs[0] if single else outputs


def truncate(text: str, n: int = 200) -> str:
    """Shorten text for display."""
    text = " ".join(str(text).split())
    return text if len(text) <= n else text[: n - 3].rstrip() + "..."


def safe_call(fn, *args, default=None, label: Optional[str] = None, **kwargs):
    """Run fn and return default instead of raising; failures are logged, not hidden."""
    try:
        return fn(*args, **kwargs)
    except Exception as exc:  # noqa: BLE001 - deliberate boundary for robustness
        log.warning("%s failed: %s", label or getattr(fn, "__name__", "call"), exc)
        return default
