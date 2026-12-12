"""
Natural language query processing with slot extraction and conversation context.

``QueryProcessor.process`` takes a user query, splits multi-part questions, classifies the intent,
extracts parameters (category, sentiment, time frame, entities, language, count), merges them with the
conversation context for follow-ups ("what about sports?", "only the negative ones", "from last year"),
executes the request against the NewsBot system and returns a structured result that the
``ResponseGenerator`` turns into text.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Dict, List, Optional

from .intent_classifier import IntentClassifier

CATEGORY_SYNONYMS = {
    "Technology": ["tech", "technology", "technological", "gadget", "gadgets", "software", "internet", "science"],
    "Sports": ["sport", "sports", "football", "soccer", "tennis", "rugby", "cricket", "athletics", "olympic"],
    "Politics": ["politics", "political", "election", "elections", "government", "parliament", "policy"],
    "Business": ["business", "economy", "economic", "finance", "financial", "markets", "market", "money", "companies"],
    "Entertainment": ["entertainment", "film", "films", "movie", "movies", "music", "celebrity", "tv", "oscars"],
    "World": ["world", "international", "global", "foreign"],
    "Health": ["health", "medical", "wellness", "medicine"],
}
SENTIMENT_WORDS = {"positive": ["positive", "good", "upbeat", "happy", "optimistic", "uplifting", "good news"],
                   "negative": ["negative", "bad", "pessimistic", "sad", "worrying", "bad news", "critical"]}
LANGUAGE_WORDS = {"es": ["spanish", "español", "spain"], "fr": ["french", "français", "france"],
                  "pt": ["portuguese", "português", "brazil", "brazilian"], "en": ["english"]}
FOLLOW_UP_CUES = re.compile(r"^(what about|how about|and|also|only|just|now|same|those|them|these|it)\b|"
                            r"\b(them|those|these|that one|it)\b", re.I)
STOP_ENTITY = {"Show", "Find", "What", "Who", "How", "Compare", "Summarize", "Summarise", "Tell", "Give", "Is",
               "Are", "Translate", "Any", "List", "Which", "News", "The", "Me", "I", "Can", "Explain", "Analyze",
               "Spanish", "French", "Portuguese", "English", "Classify", "Help"}


@dataclass
class ConversationContext:
    """State kept across turns: history, last parameters and last results."""
    history: List[Dict] = field(default_factory=list)
    last_slots: Dict = field(default_factory=dict)
    last_intent: Optional[str] = None
    last_results: Optional[object] = None
    max_history: int = 20

    def add(self, query: str, intent: str, slots: Dict, response: str):
        self.history.append({"query": query, "intent": intent, "slots": dict(slots), "response": response[:300]})
        self.history = self.history[-self.max_history:]
        self.last_intent, self.last_slots = intent, dict(slots)


class QueryProcessor:
    """Understands queries and dispatches them to NewsBot capabilities."""

    def __init__(self, newsbot=None, intent_classifier: Optional[IntentClassifier] = None,
                 reference_date: Optional[datetime] = None, known_entities: Optional[List[str]] = None):
        self.newsbot = newsbot
        self.intents = intent_classifier or IntentClassifier().train()
        self.reference_date = reference_date  # "this week" is relative to the newest article, not today
        self.known_entities = sorted(set(known_entities or []), key=len, reverse=True)
        self.context = ConversationContext()

    # ------------------------------------------------------------------ slot extraction
    def extract_query_entities(self, user_query: str) -> Dict:
        q = user_query.lower()
        slots: Dict = {}
        cats = [c for c, words in CATEGORY_SYNONYMS.items()
                if any(re.search(rf"\b{re.escape(w)}\b", q) for w in words)]
        if cats:
            slots["categories"] = cats
        found = [label for label, words in SENTIMENT_WORDS.items()
                 if any(re.search(rf"\b{re.escape(w)}\b", q) for w in words)]
        if len(found) == 1:  # "positive or negative" asks about tone, it is not a filter
            slots["sentiment"] = found[0]
        langs = [l for l, words in LANGUAGE_WORDS.items() if any(w in q for w in words)]
        if langs:
            slots["languages"] = langs
        tf = self._timeframe(q)
        if tf:
            slots["timeframe"] = tf
        m = re.search(r"\b(top|first|last)?\s*(\d{1,2})\s+(articles|stories|results|news)\b", q)
        if m:
            slots["n"] = int(m.group(2))
        ents = [e for e in self.known_entities if re.search(rf"\b{re.escape(e.lower())}\b", q)]
        if not ents:  # capitalised words in the original query
            ents = [e for e in re.findall(r"\b[A-Z][a-zA-Z]+(?:\s[A-Z][a-zA-Z]+)*", user_query)
                    if e.split()[0] not in STOP_ENTITY]
        if ents:
            slots["entities"] = list(dict.fromkeys(ents))[:4]
        topic = re.sub(r"\b(show|find|me|news|articles?|stories|about|on|the|summari[sz]e|summary|of|give|any|"
                       r"what|is|are|search|for|from|in|this|last|week|month|year|positive|negative|please|"
                       r"latest|tell|can|you|i|want|to|read)\b", " ", q)
        topic = re.sub(r"[^\w\s]", " ", topic)
        topic = re.sub(r"\s+", " ", topic).strip()
        if topic:
            slots["topic"] = topic
        return slots

    def _timeframe(self, q: str) -> Optional[Dict]:
        ref = self.reference_date or datetime.now()
        spans = {"today": 1, "this week": 7, "past week": 7, "last week": 14, "this month": 31, "last month": 62,
                 "this year": 365, "last year": 730, "recent": 30, "recently": 30}
        for phrase, days in spans.items():
            if phrase in q:
                return {"label": phrase, "start": ref - timedelta(days=days), "end": ref}
        m = re.search(r"\b(19|20)\d{2}\b", q)
        if m:
            year = int(m.group(0))
            return {"label": str(year), "start": datetime(year, 1, 1), "end": datetime(year, 12, 31)}
        return None

    # ------------------------------------------------------------------ main entry
    def process_query(self, user_query: str) -> List[Dict]:
        """Handle a (possibly multi-part) query; returns one result per part."""
        parts = [p.strip() for p in re.split(r"\?\s+|;\s*|\band also\b|\. (?=[A-Z])", user_query) if p.strip()]
        return [self._process_single(p) for p in (parts or [user_query])]

    def _process_single(self, query: str) -> Dict:
        intent_info = self.intents.classify_intent(query)
        slots = self.extract_query_entities(query)
        is_follow_up = bool(self.context.history) and (
            FOLLOW_UP_CUES.search(query) is not None
            or (len(query.split()) <= 3 and intent_info["source"] != "rule" and not slots.get("entities")))
        if is_follow_up:
            merged = dict(self.context.last_slots)
            new_topic = slots.pop("topic", "")
            filler = {"only", "just", "ones", "only ones", "only the ones", "how about", "and", "those", "them",
                      "these", "what about", "about", "now", "same"}
            if slots.get("categories") or slots.get("entities"):
                merged.pop("topic", None)            # a new subject replaces the old free-text topic
            elif new_topic and new_topic not in filler and not any(w in filler for w in [new_topic]):
                cleaned = " ".join(w for w in new_topic.split() if w not in {"only", "just", "ones", "how", "now", "those", "them"})
                if cleaned:
                    merged["topic"] = cleaned
            if slots.get("categories"):
                merged.pop("entities", None)
            merged.update(slots)                     # new values override, old ones carry over
            slots = merged
            # a short follow-up ("only the negative ones") keeps the previous task unless a rule fired
            if self.context.last_intent and intent_info["source"] != "rule" and intent_info["intent"] not in {
                    "help", "greeting"} and (intent_info["confidence"] < 0.75 or len(query.split()) <= 5):
                intent_info = {**intent_info, "intent": self.context.last_intent, "source": "context"}
        intent = intent_info["intent"]
        result = {"query": query, "intent": intent, "intent_confidence": intent_info["confidence"],
                  "intent_source": intent_info["source"], "slots": slots, "follow_up": is_follow_up}
        if self.newsbot is not None:
            result["data"] = self.newsbot.execute(intent, slots, query)
        return result

    def handle_follow_up(self, follow_up_query: str) -> Dict:
        """Explicit follow-up entry point (process_query detects follow-ups automatically too)."""
        return self.process_query(follow_up_query)[0]

    def reset(self):
        self.context = ConversationContext()
