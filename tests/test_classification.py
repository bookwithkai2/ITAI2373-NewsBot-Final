"""Tests for the ensemble classifier, sentiment and NER."""
from src.analysis.classifier import AdvancedNewsClassifier
from src.analysis.ner_extractor import EntityRelationshipMapper
from src.analysis.sentiment_analyzer import SentimentAnalyzer


def test_classifier_confidence_and_explanation(small_corpus):
    clf = AdvancedNewsClassifier(max_features=2000).train(small_corpus["text"], small_corpus["category"])
    pred = clf.predict_with_confidence("The striker scored a late goal to win the football match for Chelsea.")
    assert pred["category"] == "Sports"
    assert 0 <= pred["confidence"] <= 1 and abs(sum(pred["probabilities"].values()) - 1) < 1e-6
    exp = clf.explain_prediction("Shares and profits rose at the bank as markets rallied.")
    assert exp["key_terms"] and exp["similar_articles"]
    assert clf.predict_with_confidence("")["needs_review"] is True


def test_classifier_evaluation_keys(small_corpus):
    clf = AdvancedNewsClassifier(max_features=2000).train(small_corpus["text"], small_corpus["category"])
    ev = clf.evaluate(small_corpus["text"], small_corpus["category"])
    assert ev["accuracy"] > 0.9 and 0 <= ev["ece"] <= 1


def test_sentiment_directions():
    sa = SentimentAnalyzer()
    pos = sa.analyze_sentiment("The team celebrated a wonderful victory. Fans were delighted and proud.")
    neg = sa.analyze_sentiment("The crash killed ten people. Families are grieving after the terrible disaster.")
    assert pos["label"] == "positive" and neg["label"] == "negative"
    assert pos["emotions"]["joy"] > 0 and "confidence" in neg


def test_sentiment_anomaly_detection():
    import pandas as pd
    tl = pd.DataFrame({"date": pd.date_range("2020-01-01", periods=12, freq="MS"),
                       "mean_sentiment": [0.1, 0.12, 0.09, 0.11, 0.1, -0.6, 0.1, 0.11, 0.1, 0.12, 0.09, 0.1]})
    flagged = SentimentAnalyzer.detect_sentiment_anomalies(tl, window=4, z_threshold=2)
    assert flagged.loc[5, "anomaly"]


def test_ner_entities_relationships_and_graph():
    m = EntityRelationshipMapper()
    text = "Microsoft chief executive Steve Ballmer met Tony Blair in London. Microsoft bought Skype."
    ents = {e["entity"]: e["label"] for e in m.extract_entities(text)}
    assert "Microsoft" in ents and "London" in ents
    m.build_knowledge_graph([text, "Tony Blair visited Microsoft in Seattle."])
    conn = m.find_entity_connections("Tony Blair", "Microsoft")
    assert conn["found"] and conn["distance"] is not None
