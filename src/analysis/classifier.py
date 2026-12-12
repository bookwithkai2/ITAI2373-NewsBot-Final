"""
Enhanced news classification with confidence scoring, multi-label output and explanations.

Upgrades over the midterm classifier:
* soft voting ensemble of three calibrated models (Logistic Regression, calibrated linear SVM,
  Complement Naive Bayes) on a shared TF-IDF representation;
* calibrated probabilities, a review flag for low confidence, and secondary labels for
  cross topic stories (multi-label view);
* explanations: the terms that pushed the decision, plus the most similar training articles;
* evaluation with accuracy, macro F1, per class report and expected calibration error.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.naive_bayes import ComplementNB
from sklearn.svm import LinearSVC

from ..data_processing.feature_extractor import FeatureExtractor
from ..data_processing.text_preprocessor import TextPreprocessor
from ..utils.evaluation import expected_calibration_error


class AdvancedNewsClassifier:
    """Ensemble news classifier with confidence, alternatives and explanations."""

    def __init__(self, preprocessor: Optional[TextPreprocessor] = None, max_features: int = 15000,
                 ngram_range=(1, 2), confidence_threshold: float = 0.60,
                 multilabel_threshold: float = 0.25, random_state: int = 42):
        self.pre = preprocessor or TextPreprocessor()
        self.features = FeatureExtractor(max_features=max_features, ngram_range=ngram_range)
        self.confidence_threshold = confidence_threshold
        self.multilabel_threshold = multilabel_threshold
        self.random_state = random_state
        self.ensemble = VotingClassifier(
            estimators=[
                ("logreg", LogisticRegression(C=10, max_iter=3000)),
                ("svm", CalibratedClassifierCV(LinearSVC(C=0.5), cv=3)),
                ("cnb", ComplementNB(alpha=0.3)),
            ],
            voting="soft",
        )
        self.explainer = LogisticRegression(C=10, max_iter=3000)  # interpretable member, kept separately
        self.classes_: Optional[np.ndarray] = None
        self._train_matrix = None
        self._train_texts: List[str] = []
        self._train_labels: Optional[np.ndarray] = None

    # ------------------------------------------------------------------ training
    def train(self, texts: Sequence[str], labels: Sequence[str], processed: Optional[Sequence[str]] = None):
        """Fit TF-IDF and the ensemble. ``processed`` can pass pre-tokenized text to save time."""
        processed = list(processed) if processed is not None else self.pre.preprocess_many(texts)
        X = self.features.fit_transform(processed)
        y = np.asarray(labels)
        self.ensemble.fit(X, y)
        self.explainer.fit(X, y)
        self.classes_ = self.ensemble.classes_
        self._train_matrix, self._train_texts, self._train_labels = X, list(texts), y
        return self

    def _vectorize(self, texts: Sequence[str]):
        return self.features.transform(self.pre.preprocess_many(texts))

    def predict(self, texts: Sequence[str]) -> np.ndarray:
        return self.ensemble.predict(self._vectorize(texts))

    def predict_proba(self, texts: Sequence[str]) -> np.ndarray:
        return self.ensemble.predict_proba(self._vectorize(texts))

    # ------------------------------------------------------------------ single article
    def predict_with_confidence(self, article_text: str) -> Dict:
        """Primary category, confidence, alternatives, secondary labels and a review flag."""
        if not str(article_text).strip():
            return {"category": None, "confidence": 0.0, "alternatives": [], "labels": [],
                    "needs_review": True, "reason": "empty text"}
        probs = self.predict_proba([article_text])[0]
        order = np.argsort(probs)[::-1]
        ranked = [(str(self.classes_[i]), float(probs[i])) for i in order]
        primary, conf = ranked[0]
        margin = conf - ranked[1][1] if len(ranked) > 1 else conf
        labels = [c for c, p in ranked if p >= self.multilabel_threshold] or [primary]
        return {
            "category": primary,
            "confidence": conf,
            "margin": float(margin),
            "alternatives": ranked[1:4],
            "labels": labels,                       # multi-label view for cross topic stories
            "needs_review": conf < self.confidence_threshold,
            "probabilities": dict(ranked),
        }

    def explain_prediction(self, article_text: str, n_terms: int = 8, n_similar: int = 3) -> Dict:
        """Terms that drove the decision (coefficient x TF-IDF weight) and similar training articles."""
        x = self._vectorize([article_text])
        pred = self.predict_with_confidence(article_text)
        cls_idx = list(self.explainer.classes_).index(pred["category"]) if pred["category"] else 0
        contrib = x.multiply(self.explainer.coef_[cls_idx]).toarray().ravel()
        vocab = self.features.vocabulary
        top = np.argsort(contrib)[::-1][:n_terms]
        key_terms = [(vocab[i], round(float(contrib[i]), 4)) for i in top if contrib[i] > 0]
        sims = cosine_similarity(x, self._train_matrix).ravel()
        nearest = np.argsort(sims)[::-1][:n_similar]
        similar = [{"label": str(self._train_labels[i]), "similarity": round(float(sims[i]), 3),
                    "snippet": self._train_texts[i][:120]} for i in nearest]
        reasoning = (f"Predicted {pred['category']} ({pred['confidence']:.0%}) mainly because of the terms "
                     + ", ".join(t for t, _ in key_terms[:5]) + "." if key_terms else "No strong terms found.")
        return {"prediction": pred, "key_terms": key_terms, "similar_articles": similar, "reasoning": reasoning}

    # ------------------------------------------------------------------ evaluation
    def evaluate(self, texts: Sequence[str], labels: Sequence[str]) -> Dict:
        """Accuracy, macro F1, per class report, confusion matrix and calibration error."""
        proba = self.predict_proba(texts)
        pred = self.classes_[proba.argmax(axis=1)]
        y = np.asarray(labels)
        conf = proba.max(axis=1)
        return {
            "accuracy": float(accuracy_score(y, pred)),
            "macro_f1": float(f1_score(y, pred, average="macro")),
            "report": classification_report(y, pred, output_dict=True, zero_division=0),
            "confusion_matrix": confusion_matrix(y, pred, labels=self.classes_),
            "labels": list(self.classes_),
            "ece": expected_calibration_error(conf, pred == y),
            "review_rate": float((conf < self.confidence_threshold).mean()),
            "accuracy_when_confident": float((pred == y)[conf >= self.confidence_threshold].mean())
            if (conf >= self.confidence_threshold).any() else float("nan"),
            "predictions": pred, "confidences": conf,
        }

    def member_scores(self, texts: Sequence[str], labels: Sequence[str]) -> Dict[str, float]:
        """Accuracy of each ensemble member, to show what the ensemble adds."""
        X = self._vectorize(texts)
        y = np.asarray(labels)
        decode = self.ensemble.le_.inverse_transform  # members are trained on encoded labels
        scores = {name: float(accuracy_score(y, decode(est.predict(X))))
                  for name, est in zip([n for n, _ in self.ensemble.estimators], self.ensemble.estimators_)}
        scores["ensemble"] = float(accuracy_score(y, self.ensemble.predict(X)))
        return scores

    # ------------------------------------------------------------------ persistence
    def save(self, path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path) -> "AdvancedNewsClassifier":
        return joblib.load(path)
