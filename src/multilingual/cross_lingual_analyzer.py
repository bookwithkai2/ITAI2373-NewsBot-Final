"""
Cross-lingual analysis and cultural context.

Given articles in several languages (with English translations), compares:
* regional focus: which world regions each language edition writes about (GPE entities on the
  English translation, mapped to regions);
* tone: sentiment of the translated text by language;
* topics: shared topic model on translations, share of each topic by language;
* distinctive vocabulary per language edition (what each audience reads about);
* cross-lingual story matching with multilingual embeddings on the ORIGINAL text (no translation),
  to find the same story covered in different languages.

Cultural context markers (currencies, honorifics, date formats, regional references) are detected
on the original text.
"""
from __future__ import annotations

import re
from collections import Counter
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

_REGIONS = {
    "Europe": "UK, Britain, England, Scotland, Wales, Ireland, France, Germany, Spain, Italy, Portugal, Russia, "
              "Ukraine, Poland, Greece, Netherlands, Belgium, Sweden, Norway, Switzerland, Austria, Turkey, Europe, "
              "EU, London, Paris, Berlin, Madrid, Rome, Lisbon, Moscow, Brussels",
    "Latin America": "Mexico, Brazil, Argentina, Colombia, Chile, Peru, Venezuela, Cuba, Bolivia, Ecuador, Uruguay, "
                     "Paraguay, Guatemala, Honduras, Nicaragua, El Salvador, Panama, Haiti, Dominican Republic, "
                     "Caracas, Bogota, Bogotá, Lima, Buenos Aires, Santiago, Brasilia, Brasília, Sao Paulo, São Paulo, "
                     "Rio de Janeiro, Latin America",
    "Africa": "Nigeria, Senegal, Ghana, Kenya, Ethiopia, Egypt, Morocco, Algeria, Tunisia, Mali, Niger, Cameroon, "
              "Congo, DR Congo, Ivory Coast, Côte d'Ivoire, South Africa, Angola, Mozambique, Sudan, Uganda, Rwanda, "
              "Burkina Faso, Guinea, Chad, Gabon, Benin, Togo, Madagascar, Dakar, Lagos, Nairobi, Abidjan, Africa",
    "North America": "US, USA, America, United States, Canada, Washington, New York, California, Texas, Florida, Ottawa",
    "Asia": "China, Japan, India, Pakistan, Afghanistan, Iran, Iraq, Israel, Syria, Saudi Arabia, North Korea, "
            "South Korea, Korea, Vietnam, Thailand, Indonesia, Philippines, Malaysia, Bangladesh, Sri Lanka, "
            "Beijing, Tokyo, Delhi, New Delhi, Asia, Gaza, Lebanon, Hong Kong",
    "Oceania": "Australia, New Zealand, Sydney",
}
REGION_OF = {name.strip().lower(): region for region, names in _REGIONS.items() for name in names.split(",")}

CULTURAL_MARKERS = {
    "currency": r"(£|€|\$|R\$|reais|real|pesos?|euros?|francs? CFA|FCFA|libras?|dólares?|dollars?)",
    "honorific": r"\b(Sr\.|Sra\.|Mr\.?|Mrs\.?|M\.|Mme|Dr\.?|Dom|Doña|Don|Monsieur|Madame|Senhor|Senhora)\b",
    "date_format": r"\b\d{1,2}\s(de\s)?(janeiro|fevereiro|março|abril|maio|junho|julho|agosto|setembro|outubro|novembro|dezembro|"
                   r"enero|febrero|marzo|mayo|junio|julio|septiembre|octubre|noviembre|diciembre|"
                   r"janvier|février|mars|avril|mai|juin|juillet|août|septembre|octobre|novembre|décembre)\b",
    "religion_festival": r"\b(Ramadán|Ramadan|Tabaski|Navidad|Noël|Natal|Carnaval|Semana Santa|Pâques|Páscoa)\b",
}


def region_for(name: str) -> Optional[str]:
    key = name.lower().strip()
    if key in REGION_OF:
        return REGION_OF[key]
    words = key.split()
    for n in range(len(words) - 1, 0, -1):  # longest known sub-phrase, e.g. "northern Nigeria" -> Nigeria
        for i in range(len(words) - n + 1):
            phrase = " ".join(words[i:i + n])
            if phrase in REGION_OF:
                return REGION_OF[phrase]
    return None


class CrossLingualAnalyzer:
    """Compare coverage across language editions."""

    def __init__(self, entity_mapper=None, sentiment=None, multilingual_embedder=None):
        self.ner = entity_mapper
        self.sentiment = sentiment
        self.embedder = multilingual_embedder

    def regional_focus(self, df: pd.DataFrame, text_col: str = "text_en", lang_col: str = "language") -> pd.DataFrame:
        """Share of place mentions per world region, by language edition (from translated text)."""
        rows = []
        for _, r in df.iterrows():
            ents = self.ner.extract_entities(r[text_col], types={"GPE", "LOC"}) if self.ner else []
            for e in ents:
                reg = region_for(e["entity"])
                if reg:
                    rows.append({"language": r[lang_col], "region": reg})
        if not rows:
            return pd.DataFrame()
        t = pd.crosstab(pd.DataFrame(rows)["language"], pd.DataFrame(rows)["region"], normalize="index")
        return (t * 100).round(1)

    def tone_by_language(self, df: pd.DataFrame, text_col: str = "text_en", lang_col: str = "language") -> pd.DataFrame:
        scores = self.sentiment.score_many(df[text_col])
        tmp = df[[lang_col]].assign(sentiment=scores["sentiment"].values, label=scores["label"].values)
        out = tmp.groupby(lang_col).agg(mean_sentiment=("sentiment", "mean"),
                                         pct_negative=("label", lambda s: (s == "negative").mean() * 100),
                                         pct_positive=("label", lambda s: (s == "positive").mean() * 100),
                                         articles=("sentiment", "size"))
        return out.round(3)

    @staticmethod
    def distinctive_terms(df: pd.DataFrame, text_col: str = "text_en", lang_col: str = "language", n: int = 8) -> Dict[str, List[str]]:
        """Most distinctive translated terms per language edition (what each audience reads about)."""
        from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
        stops = list(ENGLISH_STOP_WORDS | {"said", "mr", "mrs", "says", "year", "years", "bbc", "according", "told", "maybe", "read"})
        vec = TfidfVectorizer(stop_words=stops, max_features=8000, min_df=2, sublinear_tf=True)
        X = vec.fit_transform(df[text_col].astype(str))
        vocab = vec.get_feature_names_out()
        out = {}
        langs = df[lang_col].values
        for lang in pd.unique(langs):
            m = langs == lang
            lift = np.asarray(X[m].mean(axis=0)).ravel() - np.asarray(X[~m].mean(axis=0)).ravel()
            out[lang] = [vocab[i] for i in np.argsort(lift)[::-1][:n]]
        return out

    def match_stories_across_languages(self, df: pd.DataFrame, text_col: str = "text", lang_col: str = "language",
                                       threshold: float = 0.6, top: int = 10) -> pd.DataFrame:
        """Pairs of articles in different languages that cover the same story (multilingual embeddings)."""
        if self.embedder is None:
            return pd.DataFrame()
        docs = (df.get("title", "").astype(str) + ". " + df[text_col].astype(str).str[:800]).tolist()
        E = self.embedder.encode(docs)
        sims = E @ E.T
        langs = df[lang_col].values
        pairs = []
        for i in range(len(df)):
            for j in range(i + 1, len(df)):
                if langs[i] != langs[j] and sims[i, j] >= threshold:
                    pairs.append({"lang_a": langs[i], "title_a": df["title"].iloc[i], "lang_b": langs[j],
                                  "title_b": df["title"].iloc[j], "similarity": round(float(sims[i, j]), 3)})
        return pd.DataFrame(pairs).sort_values("similarity", ascending=False).head(top) if pairs else pd.DataFrame()

    @staticmethod
    def extract_cultural_context(text: str, source_language: str) -> Dict:
        """Cultural markers in the ORIGINAL text: currencies, honorifics, local date formats, festivals, regions."""
        found = {k: sorted(set(m if isinstance(m, str) else m[0] for m in re.findall(p, str(text), flags=re.I)))[:6]
                 for k, p in CULTURAL_MARKERS.items()}
        places = re.findall(r"\b[A-ZÀ-Ý][a-zà-ÿ]+(?:\s[A-ZÀ-Ý][a-zà-ÿ]+)?", str(text))
        regions = Counter(r for r in (region_for(p) for p in places) if r)
        found["regions_referenced"] = dict(regions.most_common(3))
        found["source_language"] = source_language
        return found

    def coverage_summary(self, df: pd.DataFrame, lang_col: str = "language", text_col: str = "text") -> pd.DataFrame:
        """Depth of coverage per language: articles, average length, average summary length."""
        g = df.groupby(lang_col)
        out = pd.DataFrame({"articles": g.size(), "avg_words": g[text_col].apply(lambda s: s.str.split().str.len().mean())})
        if "summary" in df:
            out["avg_summary_words"] = g["summary"].apply(lambda s: s.astype(str).str.split().str.len().mean())
        return out.round(1)
