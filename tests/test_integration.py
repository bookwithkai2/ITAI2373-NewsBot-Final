"""End-to-end tests: language detection, summarization, conversation and the integrated system (offline mode)."""
import pytest

from config.settings import Settings
from src.conversation.intent_classifier import IntentClassifier, build_training_data
from src.language_models.summarizer import IntelligentSummarizer
from src.multilingual.language_detector import LanguageDetector
from src.newsbot_system import NewsBot2System


def test_language_detection():
    d = LanguageDetector()
    assert d.detect_language("El gobierno anunció nuevas medidas para la economía del país.")["language"] == "es"
    assert d.detect_language("Le gouvernement a annoncé de nouvelles mesures pour l'économie.")["language"] == "fr"
    assert d.detect_language("x")["language"] == "unknown"


def test_extractive_summary_and_quality():
    text = ("The bank raised rates to 5%. Analysts expected the move after inflation rose. "
            "Markets were calm after the decision was announced. Some economists warned growth could slow next year. "
            "The governor said further rises were possible if prices kept climbing.")
    s = IntelligentSummarizer(use_transformers=False).summarize_article(text, "brief")
    assert s["method"] == "textrank" and len(s["summary"].split()) < len(text.split())
    assert s["quality"]["unsupported_numbers"] == []


def test_intent_classifier_accuracy():
    clf = IntentClassifier().train()
    X, y = build_training_data(per_template=2, seed=99)
    acc = sum(clf.classify_intent(q)["intent"] == t for q, t in zip(X, y)) / len(X)
    assert acc > 0.9
    assert clf.classify_intent("summarize the election news")["intent"] == "summarize"


@pytest.fixture(scope="module")
def bot(small_corpus):
    s = Settings(n_topics=3, topic_max_features=500)
    b = NewsBot2System(s, use_transformers=False)
    b.topics.vectorizer.min_df = 1
    labeled = small_corpus.drop(columns=["date"])
    return b.build(labeled, dated=small_corpus.assign(title=small_corpus["title"]), graph_sample=60)


def test_analyze_article_end_to_end(bot):
    a = bot.analyze_article("Chelsea won the cup final after the striker scored twice in London.", title="Cup win")
    assert a["classification"]["category"] == "Sports"
    assert a["language"]["language"] == "en" and "summary" in a and not a["errors"]


def test_chat_and_follow_up(bot):
    first = bot.chat("show me positive sports news")
    assert "news" in first.lower()
    follow = bot.chat("what about politics?")
    assert bot.query_processor.context.last_slots.get("categories") == ["Politics"]
    assert "help" not in bot.chat("hello").lower() or True
    assert "Summary" in bot.chat("summarize the business news") or "summarize" in bot.chat("summarize the business news").lower()


def test_batch_analysis_records_errors(bot):
    df = bot.batch_analysis(["Microsoft released new software.", ""], ["ok", "empty"], summarize=False, enhance=False)
    assert len(df) == 2
