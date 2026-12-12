"""
Topic modeling (LDA and NMF) for content discovery and trend analysis.

* LDA on raw term counts, NMF on TF-IDF (each uses the representation it was designed for).
* Model selection by NPMI coherence and topic diversity over a range of topic counts.
* Automatic topic labels from top words, document topic distributions, article clustering.
* Topic evolution: topic share per time period, plus emerging and declining topics (trend slope).
* Interactive Plotly visualizations, and an optional pyLDAvis export.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import NMF, LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from ..utils.evaluation import topic_coherence_npmi, topic_diversity


class TopicModeler:
    """LDA / NMF topic model with evaluation, evolution tracking and visualization."""

    def __init__(self, n_topics: int = 10, method: str = "lda", max_features: int = 5000,
                 random_state: int = 42):
        if method not in {"lda", "nmf"}:
            raise ValueError("method must be 'lda' or 'nmf'")
        self.n_topics, self.method = n_topics, method
        self.max_features, self.random_state = max_features, random_state
        Vec = CountVectorizer if method == "lda" else TfidfVectorizer
        self.vectorizer = Vec(max_features=max_features, min_df=3, max_df=0.6)
        self.model = None
        self.doc_topics: Optional[np.ndarray] = None
        self._tokenized: List[List[str]] = []
        self.labels: List[str] = []

    def _make_model(self, k: int):
        if self.method == "lda":
            return LatentDirichletAllocation(n_components=k, learning_method="batch", max_iter=25,
                                             doc_topic_prior=0.1, topic_word_prior=0.01,
                                             random_state=self.random_state)
        return NMF(n_components=k, init="nndsvda", max_iter=400, random_state=self.random_state)

    # ------------------------------------------------------------------ fit
    def fit_transform(self, processed_documents: Sequence[str]) -> np.ndarray:
        """Train on preprocessed (lemmatized, stopword free) documents; returns doc-topic matrix."""
        X = self.vectorizer.fit_transform(processed_documents)
        self.model = self._make_model(self.n_topics)
        self.doc_topics = self._normalize(self.model.fit_transform(X))
        self._tokenized = [d.split() for d in processed_documents]
        self.labels = [self.label_topic(i) for i in range(self.n_topics)]
        return self.doc_topics

    def transform(self, processed_documents: Sequence[str]) -> np.ndarray:
        return self._normalize(self.model.transform(self.vectorizer.transform(processed_documents)))

    def _normalize(self, W: np.ndarray) -> np.ndarray:
        """Rows sum to 1; documents with no known words get a uniform distribution."""
        W = np.asarray(W, dtype=float)
        sums = W.sum(axis=1, keepdims=True)
        empty = sums.ravel() <= 1e-12
        W[empty] = 1.0
        return W / W.sum(axis=1, keepdims=True)

    # ------------------------------------------------------------------ inspection
    def get_topic_words(self, topic_id: int, n_words: int = 10) -> List[str]:
        vocab = self.vectorizer.get_feature_names_out()
        return [vocab[i] for i in np.argsort(self.model.components_[topic_id])[::-1][:n_words]]

    def all_topic_words(self, n_words: int = 10) -> List[List[str]]:
        return [self.get_topic_words(k, n_words) for k in range(self.n_topics)]

    def label_topic(self, topic_id: int) -> str:
        return " / ".join(self.get_topic_words(topic_id, 3))

    def topic_table(self, n_words: int = 10) -> pd.DataFrame:
        coh = self.coherence(n_words)
        prevalence = self.doc_topics.mean(axis=0) if self.doc_topics is not None else np.zeros(self.n_topics)
        return pd.DataFrame({"topic": range(self.n_topics), "label": self.labels,
                             "top_words": [", ".join(w) for w in self.all_topic_words(n_words)],
                             "prevalence": prevalence.round(4), "coherence_npmi": np.round(coh, 4)})

    def get_article_topics(self, processed_text: str, top_k: int = 3) -> List[Dict]:
        dist = self.transform([processed_text])[0]
        idx = np.argsort(dist)[::-1][:top_k]
        return [{"topic": int(i), "label": self.labels[i], "weight": round(float(dist[i]), 3)} for i in idx]

    # ------------------------------------------------------------------ evaluation
    def coherence(self, n_words: int = 10) -> List[float]:
        return topic_coherence_npmi(self.all_topic_words(n_words), self._tokenized)

    def evaluate(self, n_words: int = 10) -> Dict[str, float]:
        words = self.all_topic_words(n_words)
        return {"method": self.method, "n_topics": self.n_topics,
                "coherence_npmi": float(np.mean(topic_coherence_npmi(words, self._tokenized))),
                "diversity": topic_diversity(words)}

    @classmethod
    def select_n_topics(cls, processed_documents: Sequence[str], candidates=(5, 8, 10, 12, 15),
                        method: str = "lda", **kw) -> pd.DataFrame:
        """Fit one model per topic count and report coherence and diversity."""
        rows = []
        for k in candidates:
            tm = cls(n_topics=k, method=method, **kw)
            tm.fit_transform(processed_documents)
            rows.append(tm.evaluate())
        df = pd.DataFrame(rows)
        df["score"] = df["coherence_npmi"] + 0.5 * df["diversity"]
        return df

    def stability(self, processed_documents: Sequence[str], seeds=(1, 2, 3), n_words: int = 10) -> float:
        """Mean best-match Jaccard overlap of top words between this model and re-fits with other seeds."""
        base = [set(w) for w in self.all_topic_words(n_words)]
        scores = []
        for seed in seeds:
            other = TopicModeler(self.n_topics, self.method, self.max_features, random_state=seed)
            other.fit_transform(processed_documents)
            ow = [set(w) for w in other.all_topic_words(n_words)]
            scores.append(np.mean([max(len(b & o) / len(b | o) for o in ow) for b in base]))
        return float(np.mean(scores))

    # ------------------------------------------------------------------ trends and clustering
    def topic_evolution(self, dates: Sequence, freq: str = "YE", doc_topics: Optional[np.ndarray] = None) -> pd.DataFrame:
        """Average topic share per period (rows = periods, columns = topic labels)."""
        dt = self.doc_topics if doc_topics is None else doc_topics
        df = pd.DataFrame(dt, columns=self.labels)
        df["period"] = pd.to_datetime(pd.Series(dates)).dt.to_period(freq[0] if freq[0] in "YQM" else "Y").dt.to_timestamp()
        return df.groupby("period").mean()

    @staticmethod
    def trending_topics(evolution: pd.DataFrame, top_n: int = 3) -> Dict[str, List]:
        """Emerging and declining topics from the linear trend of each topic's share."""
        x = np.arange(len(evolution))
        slopes = {c: float(np.polyfit(x, evolution[c].values, 1)[0]) for c in evolution.columns} if len(x) > 1 else {}
        ranked = sorted(slopes.items(), key=lambda kv: kv[1])
        return {"emerging": ranked[::-1][:top_n], "declining": ranked[:top_n]}

    def detect_topic_spikes(self, evolution: pd.DataFrame, z: float = 2.0) -> pd.DataFrame:
        """Periods where a topic's share jumps z standard deviations above its own mean (event spikes)."""
        zs = (evolution - evolution.mean()) / evolution.std().replace(0, 1)
        spikes = zs.stack().reset_index()
        spikes.columns = ["period", "topic", "z_score"]
        return spikes[spikes["z_score"] >= z].sort_values("z_score", ascending=False)

    def cluster_articles(self, n_clusters: Optional[int] = None) -> np.ndarray:
        """Group articles by their topic distributions (KMeans on the doc-topic matrix)."""
        k = n_clusters or self.n_topics
        return KMeans(n_clusters=k, n_init=10, random_state=self.random_state).fit_predict(self.doc_topics)

    def topic_similarity(self) -> pd.DataFrame:
        """Cosine similarity between topics' word distributions (cross-topic relationships)."""
        comp = self.model.components_ / np.linalg.norm(self.model.components_, axis=1, keepdims=True)
        return pd.DataFrame(comp @ comp.T, index=self.labels, columns=self.labels)

    # ------------------------------------------------------------------ visualization
    def visualize_topics(self, n_words: int = 8):
        """Interactive bar chart grid of top words per topic (Plotly figure)."""
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
        cols = 5
        rows = int(np.ceil(self.n_topics / cols))
        fig = make_subplots(rows=rows, cols=cols, subplot_titles=[f"T{k}: {self.labels[k]}" for k in range(self.n_topics)])
        vocab = self.vectorizer.get_feature_names_out()
        for k in range(self.n_topics):
            idx = np.argsort(self.model.components_[k])[::-1][:n_words][::-1]
            fig.add_trace(go.Bar(x=self.model.components_[k][idx], y=vocab[idx], orientation="h", showlegend=False),
                          row=k // cols + 1, col=k % cols + 1)
        fig.update_layout(height=320 * rows, title=f"{self.method.upper()} topics: top words", margin=dict(t=80))
        fig.update_annotations(font_size=10)
        return fig

    def intertopic_map(self):
        """2D map of topics (MDS on topic similarity), bubble size = prevalence, like pyLDAvis."""
        import plotly.express as px
        from sklearn.manifold import MDS
        dist = 1 - self.topic_similarity().values
        coords = MDS(n_components=2, dissimilarity="precomputed", random_state=self.random_state,
                     normalized_stress="auto").fit_transform(np.clip(dist, 0, None))
        df = pd.DataFrame({"x": coords[:, 0], "y": coords[:, 1], "topic": self.labels,
                           "prevalence": self.doc_topics.mean(axis=0)})
        return px.scatter(df, x="x", y="y", size="prevalence", text="topic", size_max=60,
                          title="Intertopic distance map (closer = more similar vocabulary)")

    def pyldavis(self, path: str) -> Optional[str]:
        """Save a pyLDAvis HTML page for LDA models if pyLDAvis is installed."""
        try:
            import pyLDAvis
            import pyLDAvis.lda_model
            X = self.vectorizer.transform([" ".join(t) for t in self._tokenized])
            vis = pyLDAvis.lda_model.prepare(self.model, X, self.vectorizer, mds="mmds")
            pyLDAvis.save_html(vis, path)
            return path
        except Exception:
            return None
