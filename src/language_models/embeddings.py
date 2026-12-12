"""
Semantic embeddings, semantic search, clustering and query expansion.

Primary encoder: sentence-transformers (all-MiniLM-L6-v2, or a multilingual MiniLM for cross-language
search). Fallback encoder: TF-IDF + truncated SVD (latent semantic analysis), so search still works
offline. Embeddings are L2 normalized, so a dot product is the cosine similarity.
"""
from __future__ import annotations

from collections import Counter
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from ..utils.helpers import get_logger, device_index

log = get_logger("newsbot.embeddings")


class EmbeddingModel:
    """Sentence embeddings with an automatic LSA fallback."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2", use_transformers: bool = True,
                 lsa_dims: int = 256):
        self.model_name, self.lsa_dims = model_name, lsa_dims
        self.st_model = None
        self.backend = "lsa"
        if use_transformers:
            try:
                from sentence_transformers import SentenceTransformer
                self.st_model = SentenceTransformer(model_name, device="cuda" if device_index() == 0 else "cpu")
                self.backend = "sentence-transformers"
            except Exception as exc:  # noqa: BLE001
                log.warning("sentence-transformers unavailable (%s); using TF-IDF + SVD embeddings", exc)
        self._tfidf = None
        self._svd = None

    def fit(self, corpus: Sequence[str]) -> "EmbeddingModel":
        """Only needed for the LSA fallback (learns the vocabulary and latent space)."""
        if self.backend == "lsa":
            self._tfidf = TfidfVectorizer(max_features=20000, ngram_range=(1, 2), sublinear_tf=True,
                                          stop_words="english", min_df=2)
            X = self._tfidf.fit_transform(corpus)
            dims = max(2, min(self.lsa_dims, X.shape[1] - 1, X.shape[0] - 1))
            self._svd = TruncatedSVD(n_components=dims, random_state=42).fit(X)
        return self

    def encode(self, texts: Sequence[str], batch_size: int = 32) -> np.ndarray:
        texts = [str(t) for t in texts]
        if self.backend == "sentence-transformers":
            return np.asarray(self.st_model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                                                   show_progress_bar=False))
        if self._svd is None:
            self.fit(texts)
        Z = self._svd.transform(self._tfidf.transform(texts))
        return Z / np.clip(np.linalg.norm(Z, axis=1, keepdims=True), 1e-12, None)


class SemanticSearchEngine:
    """Embedding index over an article collection."""

    def __init__(self, embedder: Optional[EmbeddingModel] = None):
        self.embedder = embedder or EmbeddingModel(use_transformers=False)
        self.embeddings: Optional[np.ndarray] = None
        self.articles: Optional[pd.DataFrame] = None
        self._term_vec = None

    def encode_documents(self, articles: pd.DataFrame, text_col: str = "text") -> np.ndarray:
        """Index a DataFrame of articles (title + first 1,500 characters are embedded)."""
        self.articles = articles.reset_index(drop=True)
        docs = (self.articles.get("title", "").astype(str) + ". " + self.articles[text_col].astype(str).str[:1500]).tolist()
        if self.embedder.backend == "lsa":
            self.embedder.fit(docs)
        self.embeddings = self.embedder.encode(docs)
        self._term_vec = TfidfVectorizer(stop_words="english", min_df=2, max_features=20000).fit(docs)
        return self.embeddings

    def semantic_search(self, query_text: str, top_k: int = 5, filters: Optional[Dict] = None,
                        expand: bool = False) -> pd.DataFrame:
        """Rank indexed articles by cosine similarity to a natural language query."""
        if self.embeddings is None:
            raise RuntimeError("call encode_documents first")
        q = self.expand_query(query_text)["expanded"] if expand else query_text
        sims = self.embeddings @ self.embedder.encode([q])[0]
        res = self.articles.copy()
        res["similarity"] = sims
        for col, val in (filters or {}).items():
            if val is not None and col in res.columns:
                res = res[res[col].isin(val if isinstance(val, (list, tuple, set)) else [val])]
        return res.sort_values("similarity", ascending=False).head(top_k)

    def find_similar_articles(self, query_article: str, top_k: int = 5, exclude_self: bool = True) -> pd.DataFrame:
        res = self.semantic_search(query_article, top_k=top_k + 1)
        if exclude_self:
            res = res[res["similarity"] < 0.999]
        return res.head(top_k)

    def cluster_similar_content(self, n_clusters: int = 8, method: str = "kmeans") -> np.ndarray:
        if method == "agglomerative":
            model = AgglomerativeClustering(n_clusters=n_clusters, metric="cosine", linkage="average")
        else:
            model = KMeans(n_clusters=n_clusters, n_init=10, random_state=42)
        return model.fit_predict(self.embeddings)

    def find_near_duplicates(self, threshold: float = 0.92) -> List[tuple]:
        """Pairs of articles whose embeddings are nearly identical (re-published stories)."""
        sims = self.embeddings @ self.embeddings.T
        i, j = np.where(np.triu(sims, k=1) >= threshold)
        return [(int(a), int(b), float(sims[a, b])) for a, b in zip(i, j)]

    def expand_query(self, query: str, n_terms: int = 5) -> Dict:
        """Add related terms: WordNet synonyms plus words from the top matching articles (pseudo relevance feedback)."""
        words = [w for w in query.lower().split() if len(w) > 2]
        synonyms = []
        try:
            from nltk.corpus import wordnet
            for w in words:
                for syn in wordnet.synsets(w)[:2]:
                    synonyms += [l.name().replace("_", " ") for l in syn.lemmas()[:3] if l.name().lower() != w]
        except Exception:
            pass
        feedback = []
        if self.embeddings is not None and self._term_vec is not None:
            top = self.semantic_search(query, top_k=5)
            docs = (top.get("title", "").astype(str) + ". " + top["text"].astype(str).str[:1500]).tolist()
            X = self._term_vec.transform(docs)
            scores = np.asarray(X.mean(axis=0)).ravel()
            vocab = self._term_vec.get_feature_names_out()
            feedback = [vocab[i] for i in np.argsort(scores)[::-1] if vocab[i] not in words][:n_terms]
        syn = list(dict.fromkeys(s for s in synonyms if s not in words))[:n_terms]
        return {"original": query, "synonyms": syn, "feedback_terms": feedback,
                "expanded": " ".join([query] + syn + feedback)}
