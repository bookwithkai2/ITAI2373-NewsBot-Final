"""
Content generation and enhancement.

* ``ContentGenerator``: headlines in several styles and short grounded answers, using an
  instruction tuned model (FLAN-T5) when available and extractive templates otherwise.
* ``ContentEnhancer``: adds context from the article collection itself (entity background,
  related coverage, statistics), generates collection level insights, flags information gaps and
  cross-checks numeric claims against other articles that mention the same entities.

Enhancement is grounded only in the indexed corpus. It does not browse the web, so it cannot
confirm facts; it can only show agreement or disagreement between sources.
"""
from __future__ import annotations

import re
from collections import Counter
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from ..data_processing.text_preprocessor import TextPreprocessor
from ..utils.helpers import Seq2SeqModel, get_logger

log = get_logger("newsbot.generator")


class ContentGenerator:
    """Headline and answer generation with an optional FLAN-T5 backend."""

    def __init__(self, model_name: str = "google/flan-t5-base", use_transformers: bool = True):
        self.model = None
        if use_transformers:
            try:
                self.model = Seq2SeqModel(model_name)
            except Exception as exc:  # noqa: BLE001
                log.warning("Generation model unavailable (%s); using template generation", exc)

    def _gen(self, prompt: str, max_new_tokens: int = 32, **kw) -> Optional[str]:
        if self.model is None:
            return None
        try:
            return self.model.generate(prompt, max_new_tokens=max_new_tokens, num_beams=4, max_input_tokens=512, **kw)
        except Exception as exc:  # noqa: BLE001
            log.warning("generation failed: %s", exc)
            return None

    def generate_headlines(self, article_text: str) -> Dict[str, str]:
        """Informative, engaging, SEO and social media headline variants."""
        body = " ".join(TextPreprocessor.sentences(article_text)[:6]) or str(article_text)[:1500]
        prompts = {
            "informative": f"Write a factual news headline for this article: {body}",
            "engaging": f"Write a catchy but accurate news headline for this article: {body}",
            "seo": f"Write a short search friendly headline with the main keywords for this article: {body}",
            "social": f"Write a one sentence social media post sharing this news story: {body}",
        }
        out = {style: self._gen(p, max_new_tokens=40 if style == "social" else 24) for style, p in prompts.items()}
        if any(v is None for v in out.values()):
            first = (TextPreprocessor.sentences(article_text) or [str(article_text)])[0]
            words = re.sub(r"[^\w\s£$%'-]", "", first).split()
            fallback = " ".join(words[:12])
            out = {k: (v or fallback) for k, v in out.items()}
        return out

    def answer_question(self, question: str, context: str) -> str:
        """Answer from the given context only (grounded question answering)."""
        ans = self._gen(f"Answer the question using only the context. If the context does not say, "
                        f"answer 'not stated'.\nContext: {context[:2500]}\nQuestion: {question}",
                        max_new_tokens=48)
        if ans:
            return ans
        q = set(re.findall(r"\w+", question.lower()))
        sents = TextPreprocessor.sentences(context)
        return max(sents, key=lambda s: len(q & set(re.findall(r"\w+", s.lower()))), default="not stated")


class ContentEnhancer:
    """Corpus grounded enhancement, insight generation, gap detection and fact cross-referencing."""

    def __init__(self, corpus: pd.DataFrame, entity_mapper=None, search_engine=None, sentiment=None,
                 text_col: str = "text"):
        self.corpus = corpus.reset_index(drop=True)
        self.text_col = text_col
        self.ner = entity_mapper
        self.search = search_engine
        self.sentiment = sentiment

    # ------------------------------------------------------------------ single article
    def enhance_article(self, article_text: str, top_entities: int = 4) -> Dict:
        """Background on key entities from earlier coverage, related articles and statistical context."""
        result: Dict = {"entity_background": [], "related_articles": [], "statistics": {}}
        if self.ner is not None:
            ents = [e for e in self.ner.extract_entities(article_text) if e["label"] in {"PERSON", "ORG", "GPE"}]
            names = [n for n, _ in Counter(e["entity"] for e in ents).most_common(top_entities)]
            for name in names:
                mask = self.corpus[self.text_col].str.contains(re.escape(name), case=True, regex=True)
                hits = self.corpus[mask]
                info = {"entity": name, "corpus_mentions": int(mask.sum())}
                if len(hits) and "category" in hits:
                    info["main_category"] = hits["category"].value_counts().idxmax()
                if self.ner.graph.has_node(name):
                    nbrs = sorted(self.ner.graph[name].items(), key=lambda kv: -kv[1].get("weight", 0))[:3]
                    info["often_mentioned_with"] = [n for n, _ in nbrs]
                if len(hits) and self.sentiment is not None:
                    info["coverage_tone"] = round(float(self.sentiment.score_many(hits[self.text_col].head(30))["sentiment"].mean()), 3)
                result["entity_background"].append(info)
        if self.search is not None and self.search.embeddings is not None:
            rel = self.search.find_similar_articles(article_text, top_k=3)
            result["related_articles"] = [{"title": r.get("title", ""), "similarity": round(float(r["similarity"]), 3)}
                                          for _, r in rel.iterrows()]
        words = str(article_text).split()
        lengths = self.corpus[self.text_col].str.split().str.len()
        result["statistics"] = {"words": len(words), "length_percentile": round(float((lengths < len(words)).mean() * 100), 1),
                                "numbers_cited": len(re.findall(r"\d[\d.,]*", str(article_text))),
                                "quotes": str(article_text).count('"') // 2}
        return result

    # ------------------------------------------------------------------ collection
    def generate_insights(self, articles: pd.DataFrame, top_n: int = 5) -> List[str]:
        """Plain language findings about a set of articles."""
        insights = []
        n = len(articles)
        if n == 0:
            return ["No articles matched."]
        if "category" in articles:
            vc = articles["category"].value_counts(normalize=True)
            insights.append(f"{vc.index[0]} dominates this set ({vc.iloc[0]:.0%} of {n} articles).")
        if self.sentiment is not None:
            articles = articles.sample(n=min(1500, n), random_state=0) if n > 1500 else articles
            sc = self.sentiment.score_many(articles[self.text_col])
            neg, pos = (sc["label"] == "negative").mean(), (sc["label"] == "positive").mean()
            insights.append(f"Tone: {pos:.0%} positive, {neg:.0%} negative (mean score {sc['sentiment'].mean():+.2f}).")
            if "category" in articles and articles["category"].nunique() > 1:
                tmp = articles.assign(s=sc["sentiment"].values)
                by = tmp.groupby("category")["s"].mean().sort_values()
                insights.append(f"Most negative coverage: {by.index[0]} ({by.iloc[0]:+.2f}); most positive: {by.index[-1]} ({by.iloc[-1]:+.2f}).")
        if self.ner is not None:
            ents = Counter()
            for t in articles[self.text_col].head(150):
                ents.update(e["entity"] for e in self.ner.extract_entities(t) if e["label"] in {"PERSON", "ORG", "GPE"})
            if ents:
                insights.append("Key players: " + ", ".join(f"{e} ({c})" for e, c in ents.most_common(top_n)) + ".")
        if "date" in articles and articles["date"].notna().any():
            d = pd.to_datetime(articles["date"])
            peak = d.dt.to_period("M").value_counts().idxmax()
            insights.append(f"Coverage peaked in {peak} and spans {d.min():%b %Y} to {d.max():%b %Y}.")
        return insights

    def detect_information_gaps(self, articles: pd.DataFrame, topic: str) -> Dict:
        """Signals of thin or one-sided coverage of a topic: missing numbers, quotes, viewpoints, sources."""
        texts = articles[self.text_col].astype(str)
        joined = " ".join(texts)
        gaps, stats = [], {
            "articles": len(articles),
            "with_numbers": float(texts.str.contains(r"\d").mean()) if len(texts) else 0.0,
            "with_quotes": float(texts.str.contains('"').mean()) if len(texts) else 0.0,
        }
        if len(articles) < 3:
            gaps.append(f"Only {len(articles)} article(s) about '{topic}': coverage is thin.")
        if stats["with_numbers"] < 0.5:
            gaps.append("Most articles give no figures or statistics.")
        if stats["with_quotes"] < 0.3:
            gaps.append("Few direct quotes: affected people or experts are rarely heard.")
        if self.ner is not None and len(articles):
            labels = Counter(e["label"] for t in texts.head(50) for e in self.ner.extract_entities(t))
            if labels["PERSON"] == 0:
                gaps.append("No named people: the human angle is missing.")
            if labels["GPE"] + labels["LOC"] == 0:
                gaps.append("No locations named: regional impact is unclear.")
        contrast = len(re.findall(r"\b(however|but|critics|opponents|although|on the other hand)\b", joined, re.I))
        if len(articles) and contrast / len(articles) < 0.5:
            gaps.append("Little contrasting language: opposing viewpoints may be under-represented.")
        if "category" in articles and articles["category"].nunique() == 1 and len(articles) > 3:
            gaps.append(f"All coverage comes from one desk ({articles['category'].iloc[0]}); other angles are missing.")
        follow_ups = [f"What do critics of {topic} say?", f"What are the figures behind {topic}?",
                      f"Who is most affected by {topic}?"]
        return {"topic": topic, "stats": stats, "gaps": gaps or ["No obvious gaps detected."], "suggested_questions": follow_ups}

    def cross_reference_facts(self, article_text: str, max_claims: int = 5) -> List[Dict]:
        """Compare numeric claims in an article with the corpus: does any other article state the same figure?"""
        claims = []
        for sent in TextPreprocessor.sentences(article_text):
            nums = re.findall(r"(?:£|\$|€)?\d[\d.,]*\s?(?:bn|m|billion|million|%|per cent)?", sent)
            nums = [n.strip() for n in nums if len(n.strip()) > 1 and not re.fullmatch(r"(19|20)\d\d", n.strip())]
            if nums:
                claims.append((sent, nums))
        results = []
        for sent, nums in claims[:max_claims]:
            names = re.findall(r"\b[A-Z][a-z]+(?:\s[A-Z][a-z]+)*", sent)[:3]
            support = self.corpus
            for name in names:
                support = support[support[self.text_col].str.contains(re.escape(name), regex=True)]
            support = support[support[self.text_col] != article_text]
            confirmed = [n for n in nums if support[self.text_col].str.contains(re.escape(n), regex=True).any()]
            status = ("corroborated" if confirmed else "related coverage, figure not repeated" if len(support)
                      else "no other source in corpus")
            results.append({"claim": sent[:200], "figures": nums, "entities": names, "status": status,
                            "matching_articles": int(len(support)), "figures_found_elsewhere": confirmed})
        return results
