"""Evaluation utilities: calibration, ROUGE, topic coherence and diversity, chrF, intent accuracy."""
from __future__ import annotations

import math
import re
from collections import Counter
from itertools import combinations
from typing import Dict, Iterable, List, Sequence

import numpy as np


# ------------------------------------------------------------------------------- classification
def expected_calibration_error(confidences: Sequence[float], correct: Sequence[bool], n_bins: int = 10) -> float:
    """ECE: average gap between confidence and accuracy across confidence bins (0 = perfectly calibrated)."""
    conf = np.asarray(confidences, dtype=float)
    corr = np.asarray(correct, dtype=float)
    if conf.size == 0:
        return float("nan")
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (conf > lo) & (conf <= hi)
        if mask.any():
            ece += mask.mean() * abs(corr[mask].mean() - conf[mask].mean())
    return float(ece)


def reliability_table(confidences, correct, n_bins: int = 10):
    """Per bin mean confidence and accuracy (for reliability diagrams)."""
    import pandas as pd
    conf = np.asarray(confidences, dtype=float)
    corr = np.asarray(correct, dtype=float)
    bins = np.linspace(0, 1, n_bins + 1)
    rows = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (conf > lo) & (conf <= hi)
        if mask.any():
            rows.append({"bin": f"{lo:.1f}-{hi:.1f}", "confidence": conf[mask].mean(),
                         "accuracy": corr[mask].mean(), "count": int(mask.sum())})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------- summarization
_TOKEN = re.compile(r"\w+", re.UNICODE)


def _tokens(text: str) -> List[str]:
    return _TOKEN.findall(str(text).lower())


def _ngrams(tokens: List[str], n: int) -> Counter:
    return Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))


def _lcs(a: List[str], b: List[str]) -> int:
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, 1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[j - 1]))
        prev = cur
    return prev[-1]


def rouge_scores(reference: str, candidate: str) -> Dict[str, float]:
    """ROUGE-1, ROUGE-2 and ROUGE-L F1 (no stemming), implemented without extra dependencies."""
    ref, cand = _tokens(reference), _tokens(candidate)
    out = {}
    for n in (1, 2):
        r, c = _ngrams(ref, n), _ngrams(cand, n)
        overlap = sum((r & c).values())
        p = overlap / max(sum(c.values()), 1)
        rec = overlap / max(sum(r.values()), 1)
        out[f"rouge{n}"] = 2 * p * rec / (p + rec) if p + rec else 0.0
    lcs = _lcs(ref, cand)
    p, rec = lcs / max(len(cand), 1), lcs / max(len(ref), 1)
    out["rougeL"] = 2 * p * rec / (p + rec) if p + rec else 0.0
    return out


def chrf(reference: str, candidate: str, n: int = 6, beta: float = 2.0) -> float:
    """Character n-gram F-score (chrF), a standard translation quality metric (0 to 100)."""
    ref, cand = str(reference).lower(), str(candidate).lower()
    precisions, recalls = [], []
    for k in range(1, n + 1):
        r = Counter(ref[i:i + k] for i in range(len(ref) - k + 1))
        c = Counter(cand[i:i + k] for i in range(len(cand) - k + 1))
        if not r or not c:
            continue
        overlap = sum((r & c).values())
        precisions.append(overlap / sum(c.values()))
        recalls.append(overlap / sum(r.values()))
    if not precisions:
        return 0.0
    p, r = np.mean(precisions), np.mean(recalls)
    if p + r == 0:
        return 0.0
    return float(100 * (1 + beta ** 2) * p * r / (beta ** 2 * p + r))


def flesch_reading_ease(text: str) -> float:
    """Flesch reading ease with a vowel group syllable heuristic (higher = easier)."""
    sentences = max(len(re.findall(r"[.!?]+", text)), 1)
    words = _tokens(text)
    if not words:
        return 0.0
    syllables = sum(max(len(re.findall(r"[aeiouy]+", w)), 1) for w in words)
    return 206.835 - 1.015 * (len(words) / sentences) - 84.6 * (syllables / len(words))


# ------------------------------------------------------------------------------- topic models
def topic_coherence_npmi(topic_words: List[List[str]], documents: Iterable[Iterable[str]]) -> List[float]:
    """NPMI coherence per topic from document co-occurrence (range -1 to 1, higher is better)."""
    doc_sets = [set(d) for d in documents]
    n_docs = len(doc_sets)
    vocab = {w for words in topic_words for w in words}
    df = {w: sum(w in d for d in doc_sets) for w in vocab}
    scores = []
    for words in topic_words:
        vals = []
        for a, b in combinations(words, 2):
            co = sum(1 for d in doc_sets if a in d and b in d)
            if co == 0 or df[a] == 0 or df[b] == 0:
                vals.append(-1.0)
                continue
            p_ab, p_a, p_b = co / n_docs, df[a] / n_docs, df[b] / n_docs
            pmi = math.log(p_ab / (p_a * p_b))
            vals.append(pmi / -math.log(p_ab) if p_ab < 1 else 1.0)
        scores.append(float(np.mean(vals)) if vals else 0.0)
    return scores


def topic_diversity(topic_words: List[List[str]]) -> float:
    """Share of unique words across all topics' top words (1 = no overlap)."""
    allw = [w for words in topic_words for w in words]
    return len(set(allw)) / max(len(allw), 1)


# ------------------------------------------------------------------------------- conversation
def intent_accuracy(true: Sequence[str], pred: Sequence[str]) -> float:
    true, pred = list(true), list(pred)
    return float(np.mean([t == p for t, p in zip(true, pred)])) if true else float("nan")
