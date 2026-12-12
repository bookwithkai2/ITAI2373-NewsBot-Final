"""
Intelligent summarization: extractive (TextRank, lead), abstractive (DistilBART) and multi-document.

* ``summary_type`` controls length: brief (1 sentence), balanced (3), detailed (5).
* Abstractive summaries come from a pre-trained transformer when available; long articles are
  chunked; any failure falls back to the extractive summary, so the call never breaks.
* ``assess_summary_quality`` reports ROUGE against a reference (if given), compression,
  entity coverage, a hallucinated-number check and readability.
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence

import networkx as nx
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from ..data_processing.text_preprocessor import TextPreprocessor
from ..utils.evaluation import flesch_reading_ease, rouge_scores
from ..utils.helpers import Seq2SeqModel, get_logger

log = get_logger("newsbot.summarizer")

LENGTHS = {"brief": (1, 45, 12), "balanced": (3, 90, 40), "detailed": (5, 160, 80)}  # sentences, max_tok, min_tok


class IntelligentSummarizer:
    """Extractive, abstractive and multi-document summarization with quality checks."""

    def __init__(self, model_name: str = "sshleifer/distilbart-cnn-12-6", use_transformers: bool = True):
        self.model_name = model_name
        self.pipe = None
        if use_transformers:
            try:
                self.pipe = Seq2SeqModel(model_name)
            except Exception as exc:  # noqa: BLE001
                log.warning("Abstractive model unavailable (%s); extractive summaries only", exc)

    # ------------------------------------------------------------------ extractive
    @staticmethod
    def textrank(text: str, n_sentences: int = 3) -> str:
        """Graph based extractive summary: PageRank over a sentence similarity graph, kept in original order."""
        sents = TextPreprocessor.sentences(text)
        if len(sents) <= n_sentences:
            return " ".join(sents) if sents else str(text)[:300]
        tfidf = TfidfVectorizer(stop_words="english").fit_transform(sents)
        sim = cosine_similarity(tfidf)
        np.fill_diagonal(sim, 0)
        scores = nx.pagerank(nx.from_numpy_array(sim))
        # small position prior: news puts key facts early
        ranked = sorted(range(len(sents)), key=lambda i: scores[i] + 0.15 / (i + 1), reverse=True)[:n_sentences]
        return " ".join(sents[i] for i in sorted(ranked))

    @staticmethod
    def lead(text: str, n_sentences: int = 3) -> str:
        """Lead baseline: the first n sentences (strong baseline for news)."""
        return " ".join(TextPreprocessor.sentences(text)[:n_sentences]) or str(text)[:300]

    # ------------------------------------------------------------------ abstractive
    def abstractive(self, text: str, summary_type: str = "balanced") -> Optional[str]:
        if self.pipe is None:
            return None
        _, max_tok, min_tok = LENGTHS[summary_type]
        words = str(text).split()
        chunks = [" ".join(words[i:i + 600]) for i in range(0, min(len(words), 1800), 600)] or [str(text)]
        try:
            parts = self.pipe.generate(chunks, max_new_tokens=max_tok,
                                       min_new_tokens=min(min_tok, max(5, len(chunks[0].split()) // 3)))
            summary = " ".join(parts)
            if len(parts) > 1:  # condense the chunk summaries into one
                summary = self.pipe.generate(summary, max_new_tokens=max_tok, min_new_tokens=min_tok)
            summary = re.sub(r"\s+([.,])", r"\1", summary).strip()
            if summary and summary[-1] not in ".!?\"'":
                # drop a sentence cut off by the length limit (a real sentence end, not "£3.6bn")
                ends = [m.end() for m in re.finditer(r"(?<!\d)[.!?](?=\s|$)", summary)]
                if ends and len(summary[:ends[-1]].split()) >= 8:
                    summary = summary[:ends[-1]]
            return summary
        except Exception as exc:  # noqa: BLE001
            log.warning("abstractive summary failed: %s", exc)
            return None

    def summarize_article(self, article_text: str, summary_type: str = "balanced", method: str = "auto") -> Dict:
        """Summary of one article. method: auto | abstractive | textrank | lead."""
        if summary_type not in LENGTHS:
            raise ValueError(f"summary_type must be one of {list(LENGTHS)}")
        n = LENGTHS[summary_type][0]
        summary, used = None, method
        if method in {"auto", "abstractive"}:
            summary, used = self.abstractive(article_text, summary_type), "abstractive"
        if summary is None:
            summary, used = (self.lead(article_text, n), "lead") if method == "lead" else (self.textrank(article_text, n), "textrank")
        return {"summary": summary, "method": used, "summary_type": summary_type,
                "quality": self.assess_summary_quality(article_text, summary)}

    # ------------------------------------------------------------------ multi-document
    def summarize_multiple_articles(self, articles: Sequence[str], n_sentences: int = 5,
                                    focus_topic: Optional[str] = None, diversity: float = 0.7) -> Dict:
        """Unified summary of several articles with Maximal Marginal Relevance (relevant but not redundant)."""
        pool, seen = [], set()
        for idx, art in enumerate(articles):
            for s in TextPreprocessor.sentences(art)[:12]:
                key = s.lower().strip()
                if key not in seen:  # identical sentences from syndicated copies are kept once
                    seen.add(key)
                    pool.append((idx, s))
        if not pool:
            return {"summary": "", "sources": []}
        sents = [s for _, s in pool]
        vec = TfidfVectorizer(stop_words="english").fit(sents + ([focus_topic] if focus_topic else []))
        S = vec.transform(sents)
        target = vec.transform([focus_topic]) if focus_topic else np.asarray(S.mean(axis=0))
        relevance = cosine_similarity(S, target).ravel()
        sim = cosine_similarity(S)
        chosen: List[int] = []
        while len(chosen) < min(n_sentences, len(sents)):
            best, best_score = None, -1e9
            for i in range(len(sents)):
                if i in chosen:
                    continue
                redundancy = max(sim[i, chosen]) if chosen else 0
                score = diversity * relevance[i] - (1 - diversity) * redundancy
                if score > best_score:
                    best, best_score = i, score
            chosen.append(best)
        chosen.sort(key=lambda i: (pool[i][0], i))
        return {"summary": " ".join(sents[i] for i in chosen),
                "sources": sorted({pool[i][0] for i in chosen}), "n_articles": len(articles)}

    # ------------------------------------------------------------------ quality
    @staticmethod
    def assess_summary_quality(original_text: str, summary: str, reference: Optional[str] = None) -> Dict:
        """Compression, coverage of capitalised names and numbers, unsupported numbers, readability, ROUGE."""
        orig, summ = str(original_text), str(summary)
        names = set(re.findall(r"\b[A-Z][a-z]+(?:\s[A-Z][a-z]+)*", orig))
        summ_names = set(re.findall(r"\b[A-Z][a-z]+(?:\s[A-Z][a-z]+)*", summ))
        orig_nums, summ_nums = set(re.findall(r"\d[\d.,]*", orig)), set(re.findall(r"\d[\d.,]*", summ))
        out = {
            "compression": round(len(summ.split()) / max(len(orig.split()), 1), 3),
            "summary_words": len(summ.split()),
            "name_coverage": round(len(summ_names & names) / max(len(summ_names), 1), 3),
            "unsupported_numbers": sorted(summ_nums - orig_nums),  # possible hallucinations
            "readability_flesch": round(flesch_reading_ease(summ), 1),
            "source_overlap_rouge1": round(rouge_scores(orig, summ)["rouge1"], 3),
        }
        if reference:
            out.update({k: round(v, 4) for k, v in rouge_scores(reference, summ).items()})
        return out
