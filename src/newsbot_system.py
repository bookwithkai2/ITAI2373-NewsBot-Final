"""
NewsBot 2.0 integrated system.

``NewsBot2System`` owns every component and exposes four entry points:

* ``build(...)``                 train / index everything on the news collections
* ``analyze_article(text)``      full single article analysis (Modules A, B, C)
* ``chat(query)``                conversational interface (Module D)
* ``generate_insights_report``   collection level reporting and export

Heavy transformer models are loaded lazily, on first use, and every model has a lightweight fallback,
so the system degrades gracefully instead of failing (for example without a GPU or network access).
"""
from __future__ import annotations

import re
import time
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from config.settings import LANGUAGE_NAMES, Settings
from .analysis.classifier import AdvancedNewsClassifier
from .analysis.ner_extractor import EntityRelationshipMapper
from .analysis.sentiment_analyzer import SentimentAnalyzer
from .analysis.topic_modeler import TopicModeler
from .conversation.intent_classifier import IntentClassifier
from .conversation.query_processor import QueryProcessor
from .conversation.response_generator import ResponseGenerator
from .data_processing.text_preprocessor import TextPreprocessor
from .language_models.embeddings import EmbeddingModel, SemanticSearchEngine
from .language_models.generator import ContentEnhancer, ContentGenerator
from .language_models.summarizer import IntelligentSummarizer
from .multilingual.cross_lingual_analyzer import CrossLingualAnalyzer
from .multilingual.language_detector import LanguageDetector
from .multilingual.translator import Translator
from .utils.export import ReportExporter
from .utils.helpers import get_logger, load_spacy

log = get_logger("newsbot.system")


class NewsBot2System:
    """Main orchestrator for NewsBot 2.0."""

    def __init__(self, settings: Optional[Settings] = None, use_transformers: Optional[bool] = None):
        self.settings = settings or Settings()
        self.use_transformers = self.settings.use_transformers if use_transformers is None else use_transformers
        self.pre = TextPreprocessor()
        self.nlp = load_spacy(self.settings.spacy_model)
        self.classifier = AdvancedNewsClassifier(self.pre, self.settings.tfidf_max_features,
                                                 self.settings.tfidf_ngram_range, self.settings.confidence_threshold,
                                                 self.settings.multilabel_threshold)
        self.sentiment = SentimentAnalyzer(self.settings.sentiment_positive_threshold,
                                           self.settings.sentiment_negative_threshold)
        self.ner = EntityRelationshipMapper(nlp=self.nlp)
        self.topics = TopicModeler(self.settings.n_topics, self.settings.topic_method, self.settings.topic_max_features)
        self.detector = LanguageDetector()
        self.search = SemanticSearchEngine(EmbeddingModel(self.settings.embedding_model, self.use_transformers))
        self.intents = IntentClassifier().train()
        self.responder = ResponseGenerator()
        self.exporter = ReportExporter(self.settings.results_dir)
        self._summarizer = self._generator = self._translator = self._ml_embedder = None
        self.corpus: Optional[pd.DataFrame] = None
        self.multilingual: Optional[pd.DataFrame] = None
        self.query_processor: Optional[QueryProcessor] = None
        self.enhancer: Optional[ContentEnhancer] = None
        self.timings: Dict[str, float] = {}

    # ------------------------------------------------------------------ lazy components
    @property
    def summarizer(self) -> IntelligentSummarizer:
        if self._summarizer is None:
            self._summarizer = IntelligentSummarizer(self.settings.summarization_model, self.use_transformers)
        return self._summarizer

    @property
    def generator(self) -> ContentGenerator:
        if self._generator is None:
            self._generator = ContentGenerator(self.settings.generation_model, self.use_transformers)
        return self._generator

    @property
    def multilingual_embedder(self) -> EmbeddingModel:
        if self._ml_embedder is None:
            self._ml_embedder = EmbeddingModel(self.settings.multilingual_embedding_model, self.use_transformers)
        return self._ml_embedder

    @property
    def translator(self) -> Translator:
        if self._translator is None:
            self._translator = Translator(self.settings.translation_model_template, self.use_transformers,
                                          embedder=self.multilingual_embedder if self.use_transformers else None)
        return self._translator

    def _timed(self, name, fn, *a, **kw):
        t0 = time.perf_counter()
        out = fn(*a, **kw)
        self.timings[name] = round(time.perf_counter() - t0, 2)
        return out

    # ------------------------------------------------------------------ build
    def build(self, labeled: pd.DataFrame, dated: Optional[pd.DataFrame] = None,
              multilingual: Optional[pd.DataFrame] = None, graph_sample: int = 2500) -> "NewsBot2System":
        """Train the classifier on ``labeled`` (BBC), and index labeled + dated articles for search and chat."""
        labeled = labeled.copy()
        labeled["processed"] = self._timed("preprocess", self.pre.preprocess_many, labeled["text"])
        self._timed("classifier", self.classifier.train, labeled["text"], labeled["category"], labeled["processed"])

        frames = [labeled.assign(source="BBC News")]
        if dated is not None and len(dated):
            d = dated.copy()
            d["processed"] = self.pre.preprocess_many(d["text"])
            frames.append(d.assign(source="HuffPost"))
        corpus = pd.concat(frames, ignore_index=True)
        if "date" not in corpus:
            corpus["date"] = pd.NaT
        corpus["date"] = pd.to_datetime(corpus["date"], errors="coerce")
        corpus["sentiment"] = self._timed("sentiment", self.sentiment.score_many, corpus["text"])["sentiment"].values
        self.corpus = corpus

        self._timed("topics", self.topics.fit_transform, corpus["processed"])
        corpus["topic"] = self.topics.doc_topics.argmax(axis=1)
        # every labelled (BBC) article plus a sample of dated items, so key relationships are complete
        n_bbc = len(labeled)
        extra = corpus.iloc[n_bbc:].sample(n=min(max(graph_sample - n_bbc, 0), len(corpus) - n_bbc),
                                           random_state=self.settings.random_state)
        gs = pd.concat([corpus.iloc[:n_bbc], extra])
        self._timed("knowledge_graph", self.ner.build_knowledge_graph, gs["text"], gs.index)
        self._timed("search_index", self.search.encode_documents, corpus)
        self.enhancer = ContentEnhancer(corpus, self.ner, self.search, self.sentiment)

        if multilingual is not None and len(multilingual):
            self.multilingual = multilingual.reset_index(drop=True)
        known = [e for e in self.ner.key_entities(n=300)["entity"].tolist() if len(e) > 2] if self.ner.graph.number_of_nodes() else []
        ref_date = corpus["date"].max() if corpus["date"].notna().any() else None
        self.query_processor = QueryProcessor(self, self.intents,
                                              reference_date=ref_date.to_pydatetime() if ref_date is not None else None,
                                              known_entities=known)
        log.info("NewsBot 2.0 ready: %d articles indexed, timings %s", len(corpus), self.timings)
        return self

    # ------------------------------------------------------------------ single article
    def analyze_article(self, article_text: str, title: str = "", summarize: bool = True,
                        headlines: bool = False, enhance: bool = True) -> Dict:
        """Comprehensive analysis of one article; each step is isolated so one failure cannot break the rest."""
        t0 = time.perf_counter()
        text = self.pre.clean(article_text)
        full = f"{title}. {text}" if title else text
        out: Dict = {"title": title, "errors": {}}

        def step(name, fn, *a, **kw):
            try:
                out[name] = fn(*a, **kw)
            except Exception as exc:  # noqa: BLE001
                out["errors"][name] = str(exc)

        step("language", self.detector.detect_language, full)
        lang = out.get("language", {}).get("language", "en")
        english = full
        if lang not in {"en", "unknown"}:
            step("translation", self.translator.translate_text, full, lang, "en")
            if out.get("translation", {}).get("success"):
                english = out["translation"]["translation"]
        doc = self.nlp(english[:100000])
        step("classification", self.classifier.predict_with_confidence, english)
        step("explanation", lambda: self.classifier.explain_prediction(english)["reasoning"])
        step("sentiment", self.sentiment.analyze_sentiment, english, out.get("classification", {}).get("category"))
        step("entities", self.ner.extract_entities, doc)
        step("relationships", self.ner.extract_relationships, doc)
        step("topics", self.topics.get_article_topics, self.pre.preprocess(english))
        if summarize:
            step("summary", self.summarizer.summarize_article, english, "balanced")
        if headlines:
            step("headlines", self.generator.generate_headlines, english)
        if enhance and self.enhancer is not None:
            step("enhancements", self.enhancer.enhance_article, english)
            step("fact_checks", self.enhancer.cross_reference_facts, english)
        out["insights"] = self._article_insights(out)
        out["processing_seconds"] = round(time.perf_counter() - t0, 2)
        return out

    @staticmethod
    def _article_insights(a: Dict) -> List[str]:
        ins = []
        c = a.get("classification") or {}
        if c.get("category"):
            ins.append(f"{c['category']} article ({c['confidence']:.0%} confidence)"
                       + ("; flagged for editor review" if c.get("needs_review") else "; safe to route automatically"))
            if len(c.get("labels", [])) > 1:
                ins.append("Cross-topic story: also " + ", ".join(l for l in c["labels"][1:]))
        s = a.get("sentiment") or {}
        if s:
            ins.append(f"Tone is {s['label']} ({s['score']:+.2f})")
            emo = max(s.get("emotions", {"none": 0}).items(), key=lambda kv: kv[1])
            if emo[1] > 0:
                ins.append(f"Dominant emotion: {emo[0]}")
        people = [e["entity"] for e in a.get("entities", []) if e["label"] == "PERSON"][:3]
        orgs = [e["entity"] for e in a.get("entities", []) if e["label"] == "ORG"][:3]
        if people or orgs:
            ins.append("Key players: " + ", ".join(dict.fromkeys(people + orgs)))
        money = [e["entity"] for e in a.get("entities", []) if e["label"] == "MONEY"][:3]
        if money:
            ins.append("Figures: " + ", ".join(money))
        if a.get("language", {}).get("language") not in {None, "en"}:
            ins.append(f"Originally in {LANGUAGE_NAMES.get(a['language']['language'], a['language']['language'])}; analyzed via translation")
        return ins

    def batch_analysis(self, articles: Sequence, titles: Optional[Sequence[str]] = None, **kw) -> pd.DataFrame:
        """Analyze many articles; errors in one article are recorded, not raised."""
        titles = list(titles) if titles is not None else [""] * len(articles)
        rows = []
        for i, (text, title) in enumerate(zip(articles, titles)):
            try:
                a = self.analyze_article(text, title, **kw)
                rows.append({"index": i, "title": title, "category": a.get("classification", {}).get("category"),
                             "confidence": a.get("classification", {}).get("confidence"),
                             "sentiment": a.get("sentiment", {}).get("score"),
                             "language": a.get("language", {}).get("language"),
                             "n_entities": len(a.get("entities", [])), "seconds": a["processing_seconds"],
                             "errors": "; ".join(a["errors"]) or None})
            except Exception as exc:  # noqa: BLE001
                rows.append({"index": i, "title": title, "errors": str(exc)})
        return pd.DataFrame(rows)

    # ------------------------------------------------------------------ conversation
    def chat(self, query: str) -> str:
        """Answer a natural language query (handles multi-part questions and follow-ups)."""
        if self.query_processor is None:
            return "NewsBot is not built yet: call build() first."
        answers = []
        for result in self.query_processor.process_query(query):
            text = self.responder.generate_response(result)
            self.query_processor.context.add(result["query"], result["intent"], result["slots"], text)
            answers.append(text)
        return "\n\n".join(answers)

    def _filter(self, slots: Dict, df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        df = self.corpus if df is None else df
        if slots.get("categories"):
            df = df[df["category"].isin(slots["categories"])]
        if slots.get("timeframe") and "date" in df:
            tf = slots["timeframe"]
            df = df[(df["date"] >= pd.Timestamp(tf["start"])) & (df["date"] <= pd.Timestamp(tf["end"]))]
        if slots.get("sentiment") == "positive":
            df = df[df["sentiment"] >= self.settings.sentiment_positive_threshold]
        elif slots.get("sentiment") == "negative":
            df = df[df["sentiment"] <= self.settings.sentiment_negative_threshold]
        if slots.get("entities"):
            for ent in slots["entities"]:
                pattern = rf"\b{re.escape(ent)}\b"  # whole words: "Mars" must not match "Marshals"
                df = df[df["text"].str.contains(pattern, case=False, regex=True) | df["title"].str.contains(pattern, case=False, regex=True)]
        return df

    def _rank(self, df: pd.DataFrame, slots: Dict, k: int, semantic: bool = False) -> pd.DataFrame:
        topic = slots.get("topic")
        if topic and len(df) and (semantic or (not slots.get("categories") and not slots.get("entities"))):
            ranked = self.search.semantic_search(topic, top_k=len(self.corpus), expand=False)
            ranked = ranked[ranked.index.isin(df.index)]
            return ranked.head(k)
        if slots.get("sentiment") in {"positive", "negative"}:  # strongest tone first
            return df.sort_values("sentiment", ascending=slots["sentiment"] == "negative").head(k)
        if df["date"].notna().any():                            # newest first
            return df.sort_values("date", ascending=False, na_position="last").head(k)
        return df.sample(n=min(k, len(df)), random_state=self.settings.random_state)

    def execute(self, intent: str, slots: Dict, query: str) -> Dict:
        """Run one understood request against the indexed collection (called by QueryProcessor)."""
        try:
            k = slots.get("n", self.settings.max_results)
            if intent in {"help", "greeting"}:
                return {}
            if intent == "translate":
                return self._execute_translate(slots, query, k)
            if intent == "topics":
                df = self._filter(slots)
                labels = self.topics.labels
                share = pd.Series(self.topics.doc_topics[df.index].mean(axis=0) if len(df) else np.zeros(len(labels)), index=labels)
                out = {"topics": share.sort_values(ascending=False).index.tolist()}
                dated = self.corpus[self.corpus["date"].notna()]
                if len(dated) > 50:
                    evo = self.topics.topic_evolution(dated["date"], "YE", self.topics.doc_topics[dated.index])
                    trend = self.topics.trending_topics(evo, 2)
                    out["emerging"] = [t for t, _ in trend["emerging"]]
                    out["declining"] = [t for t, _ in trend["declining"]]
                return out
            if intent == "entity_info":
                ents = slots.get("entities", [])
                if len(ents) >= 2:
                    return {"connection": self.ner.find_entity_connections(ents[0], ents[1])}
                if ents:
                    return {"profile": self._entity_profile(ents[0])}
                return {"profile": None}
            if intent == "compare":
                return {"comparison": self._compare(slots)}
            if intent == "classify":
                text = query.split(":", 1)[1] if ":" in query else ""
                return {"prediction": self.classifier.predict_with_confidence(text)} if len(text.split()) > 5 else {}
            df = self._filter({k: v for k, v in slots.items() if not (intent == "sentiment" and k == "sentiment")})
            if intent == "sentiment":
                if not len(df):
                    return {}
                out = {"mean": float(df["sentiment"].mean()), "n": len(df),
                       "pct_positive": float((df["sentiment"] >= 0.05).mean()),
                       "pct_negative": float((df["sentiment"] <= -0.05).mean())}
                dated = df[df["date"].notna()]
                if len(dated) > 20:
                    yearly = dated.groupby(dated["date"].dt.year)["sentiment"].mean()
                    if len(yearly) > 1:
                        slope = np.polyfit(range(len(yearly)), yearly.values, 1)[0]
                        out["trend"] = "is improving" if slope > 0.005 else "is worsening" if slope < -0.005 else "is stable"
                emos = pd.DataFrame([self.sentiment.emotions(t) for t in df["text"].head(100)]).mean()
                out["top_emotion"] = emos.idxmax() if emos.max() > 0 else None
                return out
            ranked = self._rank(df, slots, k if intent == "search" else max(k, 6), semantic=intent == "summarize")
            if intent == "summarize":
                if not len(ranked):
                    return {}
                summ = self.summarizer.summarize_multiple_articles(ranked["text"].tolist(), n_sentences=4,
                                                                   focus_topic=slots.get("topic"))
                return {"summary": summ["summary"], "n_articles": len(ranked),
                        "insights": self.enhancer.generate_insights(ranked)[:2] if self.enhancer else []}
            return {"results": ranked[[c for c in ["title", "category", "date", "sentiment", "source"] if c in ranked]],
                    "total_matches": len(df)}
        except Exception as exc:  # noqa: BLE001
            log.exception("query failed")
            return {"error": str(exc)}

    def _entity_profile(self, name: str) -> Optional[Dict]:
        mask = self.corpus["text"].str.contains(name, case=False, regex=False)
        if not mask.any():
            return None
        hits = self.corpus[mask]
        node = next((n for n in self.ner.graph.nodes if n.lower() == name.lower()), None)
        connected = []
        if node:
            connected = [n for n, _ in sorted(self.ner.graph[node].items(), key=lambda kv: -kv[1].get("weight", 0))[:6]]
        return {"entity": node or name, "label": self.ner.graph.nodes[node].get("label") if node else None,
                "articles": int(mask.sum()), "main_category": hits["category"].value_counts().idxmax(),
                "tone": float(hits["sentiment"].mean()), "connected": connected}

    def _compare(self, slots: Dict) -> pd.DataFrame:
        items = []
        if len(slots.get("entities", [])) >= 2:
            items = [("entity", e) for e in slots["entities"][:3]]
        elif len(slots.get("categories", [])) >= 2:
            items = [("category", c) for c in slots["categories"][:3]]
        rows = []
        for kind, val in items:
            sub = self._filter({**{k: v for k, v in slots.items() if k not in {"entities", "categories"}},
                                ("entities" if kind == "entity" else "categories"): [val]})
            if len(sub):
                rows.append({"item": val, "articles": len(sub), "mean_sentiment": float(sub["sentiment"].mean()),
                             "top_category": sub["category"].value_counts().idxmax() if kind == "entity" else None})
        return pd.DataFrame(rows)

    def _execute_translate(self, slots: Dict, query: str, k: int) -> Dict:
        if ":" in query and len(query.split(":", 1)[1].split()) > 3:
            text = query.split(":", 1)[1].strip()
            lang = self.detector.detect_language(text)["language"]
            res = self.translator.translate_text(text, lang, "en")
            return {"translation": res["translation"], "source": lang}
        if self.multilingual is None:
            return {"error": "no multilingual collection loaded"}
        langs = [l for l in slots.get("languages", []) if l != "en"] or ["es"]
        df = self.multilingual[self.multilingual["lang"].isin(langs)]
        topic_words = [w for w in slots.get("topic", "").split()
                       if w not in {"spanish", "french", "portuguese", "media", "covered", "coverage", "how", "news", "press"}]
        if topic_words and len(df):
            # cross-lingual ranking: an English query against articles in their original language
            emb = self.multilingual_embedder
            docs = (df["title"].astype(str) + ". " + df["text"].astype(str).str[:800]).tolist()
            sims = emb.encode(docs) @ emb.encode([" ".join(topic_words)])[0]
            df = df.assign(similarity=sims).sort_values("similarity", ascending=False)
        res = df.head(k).copy()
        if "title_en" not in res:
            res["title_en"] = [self.translator.translate_text(t, l, "en")["translation"] for t, l in zip(res["title"], res["lang"])]
        return {"results": res, "language_name": "/".join(LANGUAGE_NAMES.get(l, l) for l in langs)}

    # ------------------------------------------------------------------ reporting
    def generate_insights_report(self, articles: Optional[pd.DataFrame] = None, report_type: str = "comprehensive",
                                 name: str = "insights_report") -> Dict:
        """Collection report: summary | comprehensive | trends | comparative. Saved as Markdown + HTML."""
        df = self.corpus if articles is None else articles
        lines = [f"# NewsBot 2.0 {report_type} report", "", f"Articles analysed: {len(df)}", ""]
        lines += ["## Key findings"] + [f"* {i}" for i in self.enhancer.generate_insights(df)] + [""]
        if report_type in {"comprehensive", "trends"} and df["date"].notna().any():
            tl = self.sentiment.track_sentiment_over_time(df[df["date"].notna()], freq="YE")
            lines += ["## Sentiment by year"] + [f"* {r['date']:%Y}: {r['mean_sentiment']:+.3f} ({int(r['n_articles'])} articles)"
                                                 for _, r in tl.iterrows()] + [""]
        if report_type in {"comprehensive", "comparative"}:
            by = df.groupby("category")["sentiment"].agg(["mean", "size"]).sort_values("mean")
            lines += ["## By category"] + [f"* {c}: tone {r['mean']:+.3f}, {int(r['size'])} articles" for c, r in by.iterrows()] + [""]
        if report_type in {"comprehensive", "summary"}:
            lines += ["## Main topics"] + [f"* {t}" for t in self.topics.labels] + [""]
            key = self.ner.key_entities(8)
            if len(key):
                lines += ["## Most connected entities"] + [f"* {r['entity']} ({r['label']}, {r['mentions']} articles)" for _, r in key.iterrows()] + [""]
        md = "\n".join(lines)
        return {"markdown": md, "markdown_path": str(self.exporter.save_markdown(md, name)),
                "html_path": str(self.exporter.save_html(md, name))}
