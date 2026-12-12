"""
Machine translation with quality assessment.

* Models: Helsinki-NLP MarianMT (opus-mt-{src}-{tgt}), one small model per language pair, loaded
  on demand and cached. Text is translated sentence by sentence in batches to respect the 512 token limit.
* Quality: round trip (back-translation) check. The translation is translated back to the source
  language and compared with the original using chrF (character n-gram F-score) and, when available,
  multilingual embedding similarity. Low scores flag translations for human review.
"""
from __future__ import annotations

from typing import Dict, List, Optional

from ..data_processing.text_preprocessor import TextPreprocessor
from ..utils.evaluation import chrf
from ..utils.helpers import Seq2SeqModel, get_logger

log = get_logger("newsbot.translator")


# Language pairs without a dedicated opus-mt model use the multi-language Romance models
MODEL_OVERRIDES = {
    ("pt", "en"): ("Helsinki-NLP/opus-mt-ROMANCE-en", ""),
    ("en", "pt"): ("Helsinki-NLP/opus-mt-en-ROMANCE", ">>pt_br<< "),
    ("it", "en"): ("Helsinki-NLP/opus-mt-it-en", ""),
}


class Translator:
    """MarianMT translation with caching and round trip quality scores."""

    def __init__(self, model_template: str = "Helsinki-NLP/opus-mt-{src}-{tgt}", use_transformers: bool = True,
                 embedder=None):
        self.template = model_template
        self.use_transformers = use_transformers
        self.embedder = embedder  # optional multilingual EmbeddingModel for semantic similarity
        self._models: Dict[str, Optional[Seq2SeqModel]] = {}
        self._cache: Dict[tuple, str] = {}

    def _model(self, src: str, tgt: str) -> Optional[Seq2SeqModel]:
        key = f"{src}-{tgt}"
        if key not in self._models:
            self._models[key] = None
            if self.use_transformers:
                try:
                    name, prefix = MODEL_OVERRIDES.get((src, tgt), (self.template.format(src=src, tgt=tgt), ""))
                    self._models[key] = Seq2SeqModel(name)
                    self._models[key].prefix = prefix
                except Exception as exc:  # noqa: BLE001
                    log.warning("No translation model for %s (%s)", key, str(exc)[:100])
        return self._models[key]

    def available(self, src: str, tgt: str = "en") -> bool:
        return src == tgt or self._model(src, tgt) is not None

    def translate_text(self, text: str, source_language: str, target_language: str = "en",
                       max_sentences: int = 40) -> Dict:
        """Translate text; returns translation, model, sentence count and success flag."""
        if source_language == target_language:
            return {"translation": text, "model": None, "success": True, "note": "same language"}
        key = (text, source_language, target_language)
        if key in self._cache:
            return {"translation": self._cache[key], "model": f"{source_language}-{target_language}", "success": True, "cached": True}
        model = self._model(source_language, target_language)
        if model is None:
            return {"translation": text, "model": None, "success": False,
                    "note": f"no {source_language}->{target_language} model available"}
        sentences = TextPreprocessor.sentences(text)[:max_sentences] or [str(text)]
        out = model.generate(sentences, max_new_tokens=256, num_beams=2, max_input_tokens=512, batch_size=16)
        translation = " ".join(out)
        self._cache[key] = translation
        return {"translation": translation, "model": model.name, "success": True, "n_sentences": len(sentences)}

    def assess_quality(self, original: str, source_language: str, target_language: str = "en",
                       translation: Optional[str] = None) -> Dict:
        """Round trip quality: translate back and compare with the original (chrF 0-100, cosine 0-1)."""
        if translation is None:
            translation = self.translate_text(original, source_language, target_language)["translation"]
        back = self.translate_text(translation, target_language, source_language)
        if not back["success"]:
            return {"round_trip_chrf": None, "note": back.get("note")}
        sample_orig = " ".join(TextPreprocessor.sentences(original)[:40]) or original
        score = chrf(sample_orig, back["translation"])
        result = {"round_trip_chrf": round(score, 1), "back_translation": back["translation"][:300]}
        if self.embedder is not None:
            try:
                e = self.embedder.encode([sample_orig, back["translation"], translation])
                result["semantic_similarity"] = round(float(e[0] @ e[1]), 3)
                result["cross_lingual_similarity"] = round(float(e[0] @ e[2]), 3)
            except Exception:
                pass
        result["quality"] = "good" if score >= 55 else "fair" if score >= 40 else "review"
        return result

    def translate_many(self, texts: List[str], langs: List[str], target_language: str = "en") -> List[Dict]:
        return [self.translate_text(t, l, target_language) for t, l in zip(texts, langs)]
