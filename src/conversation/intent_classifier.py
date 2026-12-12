"""
Intent classification for NewsBot queries.

A TF-IDF (word + character n-grams) Logistic Regression model is trained on a template generated
set of example queries for each intent, then combined with a few high precision keyword rules.
The training set is built from templates x slot values, so it is reproducible and easy to extend.
"""
from __future__ import annotations

import itertools
import random
import re
from typing import Dict, List, Tuple

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

INTENTS = ["search", "summarize", "sentiment", "compare", "entity_info", "topics", "translate",
           "classify", "help", "greeting"]

TEMPLATES: Dict[str, List[str]] = {
    "search": ["show me {cat} news", "find articles about {topic}", "any news on {topic}", "search for {topic}",
               "i want to read about {topic}", "show me {sent} {cat} stories", "latest {cat} articles",
               "give me stories about {ent}", "list news mentioning {ent}", "what's new in {cat}",
               "show {cat} news from {time}", "articles on {topic} from {time}", "get me {sent} news about {topic}"],
    "summarize": ["summarize the news about {topic}", "give me a summary of {cat} news", "tl;dr of {topic} coverage",
                  "brief me on {topic}", "what happened with {ent}", "can you sum up {topic}",
                  "short summary of {ent} stories", "recap {cat} news from {time}", "summarise articles about {topic}",
                  "what are the main points about {topic}"],
    "sentiment": ["what is the sentiment of {cat} news", "is coverage of {ent} positive or negative",
                  "how do people feel about {topic}", "tone of {topic} articles", "analyze sentiment for {ent}",
                  "is {cat} news mostly negative", "how has sentiment about {topic} changed over time",
                  "mood of {cat} coverage in {time}", "emotional tone of {topic} stories"],
    "compare": ["compare {ent} and {ent2}", "{ent} vs {ent2} coverage", "how does {cat} compare to {cat2}",
                "difference between {ent} and {ent2} news", "compare coverage of {topic} and {topic2}",
                "which is more positive {cat} or {cat2}", "contrast {ent} with {ent2}"],
    "entity_info": ["who is {ent}", "tell me about {ent}", "how are {ent} and {ent2} connected",
                    "what is the relationship between {ent} and {ent2}", "who is connected to {ent}",
                    "what do we know about {ent}", "explain the link between {ent} and {ent2}", "profile of {ent}"],
    "topics": ["what topics are trending", "what are the main themes in {cat} news", "show me trending topics",
               "which topics are emerging", "how have topics changed over time", "topic breakdown for {time}",
               "what are people writing about in {cat}", "hot topics this {time}", "main subjects in the news"],
    "translate": ["translate this to {lang}", "show {lang} news about {topic}", "what does {lang} coverage say about {topic}",
                  "compare english and {lang} coverage", "translate the article into english",
                  "news in {lang}", "how is {topic} covered in {lang} media"],
    "classify": ["what category is this article", "classify this story", "which section does this belong to",
                 "is this article about {cat}", "categorize this text", "what kind of news is this"],
    "help": ["help", "what can you do", "how do i use this", "what questions can i ask", "show me the commands",
             "i'm confused", "options"],
    "greeting": ["hi", "hello", "hey there", "good morning", "thanks", "thank you", "bye", "goodbye"],
}
SLOTS = {
    "cat": ["tech", "technology", "sports", "politics", "business", "entertainment", "sport", "economic"],
    "cat2": ["politics", "sports", "business", "tech"],
    "topic": ["climate change", "the election", "football", "oil prices", "artificial intelligence", "the economy",
              "inflation", "the oscars", "mobile phones", "tax"],
    "topic2": ["interest rates", "the budget", "video games", "tennis"],
    "ent": ["Apple", "Microsoft", "Tony Blair", "Google", "the EU", "Chelsea", "Sony", "the BBC"],
    "ent2": ["Google", "Gordon Brown", "Arsenal", "Nintendo", "the US"],
    "sent": ["positive", "negative", "good", "bad", "upbeat"],
    "time": ["this week", "last month", "2005", "this year", "last year", "2020"],
    "lang": ["spanish", "french", "portuguese"],
}


def build_training_data(per_template: int = 6, seed: int = 0) -> Tuple[List[str], List[str]]:
    """Expand templates with random slot values into (queries, intents)."""
    rng = random.Random(seed)
    X, y = [], []
    for intent, templates in TEMPLATES.items():
        for t in templates:
            slots = re.findall(r"{(\w+)}", t)
            for _ in range(per_template if slots else 1):
                X.append(t.format(**{s: rng.choice(SLOTS[s]) for s in slots}))
                y.append(intent)
    return X, y


RULES = [
    (re.compile(r"^\s*(classify|categori[sz]e)\b", re.I), "classify"),
    (re.compile(r"^\s*translate\s*:", re.I), "translate"),
    (re.compile(r"\b(translate|in (spanish|french|portuguese)|spanish|french|portuguese)\b", re.I), "translate"),
    (re.compile(r"\b(summar|tl;?dr|recap|sum up|brief me)", re.I), "summarize"),
    (re.compile(r"\b(compare|versus|vs\.?|contrast|difference between)\b", re.I), "compare"),
    (re.compile(r"\b(trending|themes|topics?)\b", re.I), "topics"),
    (re.compile(r"^(hi|hello|hey|thanks|thank you|bye|goodbye)\b", re.I), "greeting"),
    (re.compile(r"\b(sentiment|tone|mood|feel about|positive or negative)\b", re.I), "sentiment"),
    (re.compile(r"\b(who is|connected|relationship between|link between|tell me about)\b", re.I), "entity_info"),
]


class IntentClassifier:
    """ML intent model with rule overrides and a confidence score."""

    def __init__(self, min_confidence: float = 0.35):
        self.min_confidence = min_confidence
        self.pipeline = Pipeline([
            ("features", FeatureUnion([
                ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
                ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True)),
            ])),
            ("clf", LogisticRegression(C=10, max_iter=3000)),
        ])
        self.trained = False

    def train(self, queries=None, intents=None) -> "IntentClassifier":
        if queries is None:
            queries, intents = build_training_data()
        self.pipeline.fit(queries, intents)
        self.trained = True
        return self

    def classify_intent(self, user_query: str) -> Dict:
        if not self.trained:
            self.train()
        q = str(user_query).strip()
        if not q:
            return {"intent": "help", "confidence": 1.0, "source": "empty"}
        probs = self.pipeline.predict_proba([q])[0]
        classes = self.pipeline.classes_
        order = probs.argsort()[::-1]
        intent, conf = classes[order[0]], float(probs[order[0]])
        source = "model"
        for pattern, rule_intent in RULES:
            if pattern.search(q):
                if rule_intent != intent and conf < 0.85:
                    intent, conf, source = rule_intent, max(conf, 0.80), "rule"
                break
        if conf < self.min_confidence:
            intent, source = "search", "fallback"  # safest default: search for what the user typed
        return {"intent": intent, "confidence": round(conf, 3), "source": source,
                "alternatives": [(classes[i], round(float(probs[i]), 3)) for i in order[1:3]]}
