"""
Language identification with confidence scores.

Two detectors are combined:
* langdetect (naive Bayes over character n-grams, 55 languages) when installed;
* a built-in stopword profile detector for en/es/fr/pt/de/it that needs no download.
Mixed-language text (code switching) is handled by detecting each sentence separately.
"""
from __future__ import annotations

import re
from collections import Counter
from typing import Dict, List

from ..utils.helpers import optional_import

STOPWORD_PROFILES = {
    "en": "the of and to in is that for it with as was on be by at this are from have has will said not but they".split(),
    "es": "el la de que y en los se del las un por con una para es al lo como más pero sus le ha fue este".split(),
    "fr": "le la de et les des en un une du est que pour qui dans par au sur pas plus ont été sont aux avec".split(),
    "pt": "o a de que e do da em um para com uma os no se na por mais as dos como foi ao das não são".split(),
    "de": "der die und in den von zu das mit sich des auf für ist im dem nicht ein eine als auch es an".split(),
    "it": "il di che e la per un in è del della non una sono le si con da al gli ha nel".split(),
}


class LanguageDetector:
    """Detect the language of a text, a sentence, or each sentence of a mixed text."""

    def __init__(self, min_confidence: float = 0.60, seed: int = 0):
        self.min_confidence = min_confidence
        self._ld = optional_import("langdetect")
        if self._ld is not None:
            self._ld.DetectorFactory.seed = seed  # deterministic results

    @staticmethod
    def profile_scores(text: str) -> Dict[str, float]:
        """Share of each language's stopwords among the text's tokens, normalised to sum to 1."""
        tokens = re.findall(r"[a-zà-ÿ]+", str(text).lower())
        if not tokens:
            return {}
        counts = Counter(tokens)
        raw = {lang: sum(counts[w] for w in set(words)) for lang, words in STOPWORD_PROFILES.items()}
        total = sum(raw.values())
        return {k: v / total for k, v in raw.items()} if total else {}

    def detect_language(self, text: str) -> Dict:
        """Best language with confidence, alternatives and a reliability flag."""
        text = str(text or "").strip()
        if len(re.findall(r"[^\W\d_]{2,}", text)) < 2:  # at least two alphabetic words
            return {"language": "unknown", "confidence": 0.0, "alternatives": [], "reliable": False,
                    "method": "none", "note": "text too short"}
        candidates: Dict[str, float] = {}
        method = "stopword-profile"
        if self._ld is not None:
            try:
                for item in self._ld.detect_langs(text):
                    candidates[item.lang] = float(item.prob)
                method = "langdetect"
            except Exception:
                candidates = {}
        prof = self.profile_scores(text)
        if not candidates:
            candidates = prof
        elif prof and len(text.split()) < 8:  # blend for very short snippets, where langdetect is unstable
            for k, v in prof.items():
                candidates[k] = 0.5 * candidates.get(k, 0) + 0.5 * v
            method = "langdetect+profile"
        if not candidates:
            return {"language": "unknown", "confidence": 0.0, "alternatives": [], "reliable": False, "method": method}
        ranked = sorted(candidates.items(), key=lambda kv: -kv[1])
        lang, conf = ranked[0]
        return {"language": lang, "confidence": round(conf, 3), "alternatives": [(l, round(p, 3)) for l, p in ranked[1:3]],
                "reliable": conf >= self.min_confidence, "method": method}

    def detect_mixed(self, text: str) -> Dict:
        """Per-sentence languages for code-switched text, plus each language's share."""
        sentences = [s for s in re.split(r"(?<=[.!?])\s+", str(text)) if len(s.split()) >= 3]
        per = [(s, self.detect_language(s)["language"]) for s in sentences]
        shares = Counter(l for _, l in per)
        total = sum(shares.values()) or 1
        return {"is_mixed": len([l for l in shares if l != "unknown"]) > 1,
                "shares": {l: round(c / total, 3) for l, c in shares.items()},
                "sentences": [{"sentence": s[:100], "language": l} for s, l in per]}
