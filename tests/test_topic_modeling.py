"""Tests for LDA / NMF topic modeling and evaluation metrics."""
import numpy as np

from src.analysis.topic_modeler import TopicModeler
from src.data_processing.text_preprocessor import TextPreprocessor
from src.utils.evaluation import chrf, expected_calibration_error, rouge_scores, topic_diversity


def test_lda_and_nmf_fit(small_corpus):
    docs = TextPreprocessor().preprocess_many(small_corpus["text"])
    for method in ("lda", "nmf"):
        tm = TopicModeler(n_topics=3, method=method, max_features=500)
        tm.vectorizer.min_df = 1
        W = tm.fit_transform(docs)
        assert W.shape == (len(docs), 3) and np.allclose(W.sum(axis=1), 1, atol=1e-6)
        assert len(tm.get_topic_words(0, 5)) == 5
        ev = tm.evaluate(5)
        assert -1 <= ev["coherence_npmi"] <= 1 and 0 < ev["diversity"] <= 1


def test_topic_evolution_and_trends(small_corpus):
    docs = TextPreprocessor().preprocess_many(small_corpus["text"])
    tm = TopicModeler(n_topics=3, method="nmf", max_features=500)
    tm.vectorizer.min_df = 1
    tm.fit_transform(docs)
    evo = tm.topic_evolution(small_corpus["date"], "QE")
    assert evo.shape[1] == 3 and np.allclose(evo.sum(axis=1), 1, atol=1e-6)
    trends = TopicModeler.trending_topics(evo, 2)
    assert len(trends["emerging"]) == 2


def test_metrics():
    assert rouge_scores("the cat sat on the mat", "the cat sat on the mat")["rougeL"] == 1.0
    assert chrf("hello world", "hello world") > 99
    assert expected_calibration_error([0.9, 0.9], [True, True]) < 0.11
    assert topic_diversity([["a", "b"], ["a", "c"]]) == 0.75
