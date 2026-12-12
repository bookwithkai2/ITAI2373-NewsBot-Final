"""Turn structured query results into helpful, conversational answers."""
from __future__ import annotations

from typing import Dict

import pandas as pd

HELP_TEXT = ("I can search, summarize and analyze the news. Try:\n"
             "  * Show me positive tech news from 2005\n"
             "  * Summarize the news about the election\n"
             "  * Is coverage of Microsoft positive or negative?\n"
             "  * Compare Apple and Google\n"
             "  * How are Tony Blair and Gordon Brown connected?\n"
             "  * What topics are trending?\n"
             "  * How is football covered in Spanish media?\n"
             "Follow-ups work too: 'what about sports?', 'only the negative ones'.")


def _describe_filters(slots: Dict) -> str:
    bits = []
    if slots.get("sentiment"):
        bits.append(slots["sentiment"])
    if slots.get("categories"):
        bits.append("/".join(slots["categories"]))
    desc = " ".join(bits) + " news" if bits else "news"
    if slots.get("entities"):
        desc += " mentioning " + " and ".join(slots["entities"])
    elif slots.get("topic") and not slots.get("categories"):
        desc += f" about '{slots['topic']}'"
    if slots.get("timeframe"):
        desc += f" ({slots['timeframe']['label']})"
    return desc


class ResponseGenerator:
    """Template based natural language responses for every intent."""

    def generate_response(self, result: Dict) -> str:
        intent, slots, data = result["intent"], result.get("slots", {}), result.get("data") or {}
        if data.get("error"):
            return f"Sorry, I couldn't complete that: {data['error']}. Try rephrasing, or type 'help'."
        handler = getattr(self, f"_r_{intent}", self._r_search)
        text = handler(slots, data)
        if result.get("intent_confidence", 1) < 0.5 and result.get("intent_source") != "rule":
            text += f"\n(I read this as a '{intent}' request; rephrase if you meant something else.)"
        return text

    # ------------------------------------------------------------------ per intent
    def _r_search(self, slots, data):
        res = data.get("results")
        if res is None or len(res) == 0:
            return f"I couldn't find any {_describe_filters(slots)}. Try a broader request or another time frame."
        lines = [f"Here are {len(res)} {_describe_filters(slots)} (of {data.get('total_matches', len(res))} matches):"]
        for i, (_, r) in enumerate(res.iterrows(), 1):
            extra = []
            if "category" in r:
                extra.append(str(r["category"]))
            if "date" in r and pd.notna(r["date"]):
                extra.append(pd.to_datetime(r["date"]).strftime("%b %Y"))
            if "sentiment" in r and pd.notna(r["sentiment"]):
                extra.append(f"tone {r['sentiment']:+.2f}")
            lines.append(f"{i}. {r.get('title', '')}  [{', '.join(extra)}]")
        lines.append("Ask me to summarize these, or narrow them down (e.g. 'only negative ones').")
        return "\n".join(lines)

    def _r_summarize(self, slots, data):
        if not data.get("summary"):
            return f"I found no {_describe_filters(slots)} to summarize."
        return (f"Summary of {data.get('n_articles', 0)} {_describe_filters(slots)}:\n{data['summary']}\n"
                + ("Key points: " + "; ".join(data["insights"]) if data.get("insights") else ""))

    def _r_sentiment(self, slots, data):
        if "mean" not in data:
            return f"I found no {_describe_filters(slots)} to measure."
        verdict = "mostly positive" if data["mean"] > 0.05 else "mostly negative" if data["mean"] < -0.05 else "fairly neutral"
        text = (f"Coverage of {_describe_filters(slots)} is {verdict}: mean score {data['mean']:+.2f} across "
                f"{data['n']} articles ({data['pct_positive']:.0%} positive, {data['pct_negative']:.0%} negative).")
        if data.get("trend"):
            text += f" Over time the tone {data['trend']}."
        if data.get("top_emotion"):
            text += f" The strongest emotion is {data['top_emotion']}."
        return text

    def _r_compare(self, slots, data):
        rows = data.get("comparison")
        if rows is None or len(rows) == 0:
            return "I need two things to compare, e.g. 'compare Apple and Google' or 'compare sports and politics'."
        lines = ["Comparison:"]
        for _, r in rows.iterrows():
            lines.append(f"  * {r['item']}: {int(r['articles'])} articles, tone {r['mean_sentiment']:+.2f}"
                         + (f", mostly {r['top_category']}" if r.get("top_category") else ""))
        ordered = rows.sort_values("mean_sentiment")
        if ordered["mean_sentiment"].iloc[-1] - ordered["mean_sentiment"].iloc[0] < 0.02:
            lines.append("Their coverage has a very similar tone.")
        else:
            lines.append(f"{ordered.iloc[-1]['item']} gets the more positive coverage.")
        return "\n".join(lines)

    def _r_entity_info(self, slots, data):
        if data.get("connection"):
            c = data["connection"]
            if not c.get("found"):
                return c.get("message", "I don't know one of those entities.")
            text = f"{c['entity1']} and {c['entity2']} "
            if c["direct"]:
                text += f"are directly linked: mentioned together in {c.get('shared_articles', 0)} articles"
                if c.get("relations"):
                    text += " (" + ", ".join(f"'{k}'" for k in list(c["relations"])[:3]) + ")"
                return text + "."
            if c.get("paths"):
                return text + "are connected through " + " -> ".join(c["paths"][0]) + "."
            return text + "have no connection in the current coverage."
        prof = data.get("profile")
        if not prof:
            return "I couldn't find that entity in the news collection."
        text = f"{prof['entity']} ({prof.get('label', 'entity')}) appears in {prof['articles']} articles"
        if prof.get("main_category"):
            text += f", mostly {prof['main_category']}"
        if prof.get("tone") is not None:
            text += f"; coverage tone {prof['tone']:+.2f}"
        if prof.get("connected"):
            text += ". Often mentioned with " + ", ".join(prof["connected"][:5])
        return text + "."

    def _r_topics(self, slots, data):
        if not data.get("topics"):
            return "Topic model not available yet."
        lines = ["Main topics:"] + [f"  {i}. {t}" for i, t in enumerate(data["topics"][:6], 1)]
        if data.get("emerging"):
            lines.append("Emerging: " + ", ".join(data["emerging"]))
        if data.get("declining"):
            lines.append("Declining: " + ", ".join(data["declining"]))
        return "\n".join(lines)

    def _r_translate(self, slots, data):
        if data.get("translation"):
            return f"Translation ({data.get('source')} -> en): {data['translation']}"
        res = data.get("results")
        if res is None or len(res) == 0:
            return "I have no articles in that language on this subject."
        lines = [f"{len(res)} {data.get('language_name', '')} articles (translated titles):"]
        for _, r in res.iterrows():
            lines.append(f"  * {r.get('title_en', r.get('title'))}  [original: {r.get('title', '')[:60]}]")
        return "\n".join(lines)

    def _r_classify(self, slots, data):
        p = data.get("prediction")
        if not p:
            return "Paste the article text after your question and I'll classify it."
        return (f"This looks like {p['category']} ({p['confidence']:.0%} confident)."
                + (" It also touches on " + ", ".join(l for l in p["labels"] if l != p["category"]) + "."
                   if len(p.get("labels", [])) > 1 else ""))

    def _r_help(self, slots, data):
        return HELP_TEXT

    def _r_greeting(self, slots, data):
        return "Hello! I'm NewsBot 2.0. Ask me about the news, or type 'help' to see what I can do."
