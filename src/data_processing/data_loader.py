"""
Dataset loaders for NewsBot 2.0.

* BBC News (2,225 articles, 5 categories): classification, NER, summarization (same corpus as the midterm).
* HuffPost News Category dataset (dated headlines + descriptions, 2012 to 2022): topic evolution and
  sentiment over time.
* XL-Sum (BBC articles in many languages with reference summaries): multilingual analysis and ROUGE
  evaluation of the summarizer.

Every loader caches to data/raw so a dataset is downloaded once, and every loader has an offline
fallback so notebooks and tests never crash when a download is blocked.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import pandas as pd

from config.settings import Settings, XLSUM_CODES
from ..utils.helpers import get_logger
from .data_validator import DataValidator

log = get_logger("newsbot.data")

BBC_CATEGORY_MAP = {"business": "Business", "entertainment": "Entertainment", "politics": "Politics",
                    "sport": "Sports", "tech": "Technology"}


# ---------------------------------------------------------------------------------------------- BBC
def load_bbc(settings: Optional[Settings] = None, sample: Optional[int] = None) -> pd.DataFrame:
    """Load the cased BBC News corpus with headlines. Columns: article_id, title, text, category."""
    s = settings or Settings()
    cache = Path(s.raw_dir) / "bbc_news.csv"
    if cache.exists():
        df = pd.read_csv(cache)
    else:
        raw = pd.read_csv(s.bbc_url, encoding="latin-1")
        raw["news"] = raw["news"].str.replace("Â£", "£", regex=False)
        parts = raw["news"].str.strip().str.split("\n", n=1, expand=True)
        df = pd.DataFrame({
            "title": parts[0].str.strip(),
            "text": parts[1].fillna("").str.replace(r"\s*\n\s*", " ", regex=True).str.strip(),
            "category": raw["type"].map(BBC_CATEGORY_MAP),
        })
        df = DataValidator(text_col="text", label_col="category").clean(df)
        df.insert(0, "article_id", [f"bbc_{i:04d}" for i in range(len(df))])
        df.to_csv(cache, index=False)
    n = sample or s.max_articles
    if n and len(df) > n:
        df = (df.groupby("category").sample(frac=n / len(df), random_state=s.random_state)
                .sort_values("article_id").reset_index(drop=True))
    log.info("BBC corpus: %d articles", len(df))
    return df


# ------------------------------------------------------------------------------------- dated news
HUFFPOST_SOURCES = [
    ("hf_dataset", "heegyu/news-category-dataset"),
    ("hf_json", "hf://datasets/heegyu/news-category-dataset/News_Category_Dataset_v3.json"),
]
HUFFPOST_CATEGORY_MAP = {
    "POLITICS": "Politics", "BUSINESS": "Business", "MONEY": "Business", "TECH": "Technology",
    "SCIENCE": "Technology", "SPORTS": "Sports", "ENTERTAINMENT": "Entertainment",
    "COMEDY": "Entertainment", "ARTS & CULTURE": "Entertainment", "WORLD NEWS": "World",
    "WORLDPOST": "World", "THE WORLDPOST": "World", "WELLNESS": "Health", "HEALTHY LIVING": "Health",
}


def load_dated_news(settings: Optional[Settings] = None, sample: Optional[int] = None) -> pd.DataFrame:
    """HuffPost News Category dataset with real publication dates.

    Returns columns: date (datetime), title, text, category, source_category, dataset.
    Only categories that map onto NewsBot categories (plus World and Health) are kept.
    """
    s = settings or Settings()
    cache = Path(s.raw_dir) / "huffpost_news.csv"
    df = None
    if cache.exists():
        df = pd.read_csv(cache, parse_dates=["date"])
    else:
        for kind, src in HUFFPOST_SOURCES:
            try:
                if kind == "hf_dataset":
                    from datasets import load_dataset
                    raw = load_dataset(src, split="train").to_pandas()
                else:
                    raw = pd.read_json(src, lines=True)
                df = _format_huffpost(raw)
                df.to_csv(cache, index=False)
                log.info("Loaded dated news from %s", src)
                break
            except Exception as exc:  # noqa: BLE001
                log.warning("Dated news source %s unavailable: %s", src, exc)
    if df is None:
        log.warning("No dated news source reachable; using the offline sample corpus")
        df = offline_dated_sample()
    n = sample or s.dated_news_sample
    if n and len(df) > n:
        df = df.sample(n=n, random_state=s.random_state)
    return df.sort_values("date").reset_index(drop=True)


def _format_huffpost(raw: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame({
        "date": pd.to_datetime(raw["date"], errors="coerce"),
        "title": raw["headline"].astype(str),
        "text": (raw["headline"].astype(str) + ". " + raw["short_description"].fillna("").astype(str)).str.strip(),
        "source_category": raw["category"].astype(str),
    })
    out["category"] = out["source_category"].str.upper().map(HUFFPOST_CATEGORY_MAP)
    out = out.dropna(subset=["date", "category"])
    out = out[out["text"].str.split().str.len() >= 8]
    out["dataset"] = "huffpost"
    return out.reset_index(drop=True)


# ------------------------------------------------------------------------------------ multilingual
def load_multilingual(settings: Optional[Settings] = None, languages: Optional[List[str]] = None,
                      per_language: Optional[int] = None) -> pd.DataFrame:
    """XL-Sum BBC articles in several languages, with reference summaries.

    Columns: lang (ISO code), language, title, text, summary, url, dataset.
    """
    s = settings or Settings()
    languages = languages or s.multilingual_languages
    per_language = per_language or s.multilingual_per_language
    cache = Path(s.raw_dir) / f"xlsum_{'_'.join(languages)}_{per_language}.csv"
    if cache.exists():
        return pd.read_csv(cache)
    frames = []
    for lang in languages:
        part = _load_xlsum_language(lang)
        if part is None or part.empty:
            continue
        part = part.sample(n=min(per_language, len(part)), random_state=s.random_state)
        frames.append(part)
    if not frames:
        log.warning("XL-Sum unreachable; using the offline multilingual sample")
        return offline_multilingual_sample()
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(cache, index=False)
    return df


def _load_xlsum_language(language: str) -> Optional[pd.DataFrame]:
    attempts = [
        ("parquet", f"hf://datasets/csebuetnlp/xlsum@refs%2Fconvert%2Fparquet/{language}/test/0000.parquet"),
        ("parquet", f"hf://datasets/csebuetnlp/xlsum@~parquet/{language}/test/0000.parquet"),
        ("datasets", language),
    ]
    for kind, src in attempts:
        try:
            if kind == "parquet":
                raw = pd.read_parquet(src)
            else:
                from datasets import load_dataset
                raw = load_dataset("csebuetnlp/xlsum", src, split="test").to_pandas()
            return pd.DataFrame({
                "lang": XLSUM_CODES.get(language, language[:2]), "language": language.title(),
                "title": raw["title"], "text": raw["text"], "summary": raw["summary"],
                "url": raw.get("url", ""), "dataset": "xlsum",
            })
        except Exception as exc:  # noqa: BLE001
            log.warning("XL-Sum %s via %s failed: %s", language, kind, str(exc)[:120])
    return None


# ------------------------------------------------------------------------------- offline fallbacks
def offline_multilingual_sample() -> pd.DataFrame:
    """Small authored sample (clearly labelled) used only when XL-Sum cannot be downloaded."""
    rows = [
        ("en", "The central bank raised interest rates by half a point to fight rising prices.",
         "Central bank raises rates to fight inflation."),
        ("en", "The national football team won the championship after a dramatic penalty shootout in the final.",
         "National team wins championship on penalties."),
        ("en", "A new smartphone with a faster processor and longer battery life was launched in London.",
         "New smartphone launched in London."),
        ("es", "El banco central subió los tipos de interés medio punto para frenar la subida de los precios.",
         "El banco central sube los tipos para frenar la inflación."),
        ("es", "La selección nacional ganó el campeonato tras una dramática tanda de penaltis en la final.",
         "La selección gana el campeonato en los penaltis."),
        ("es", "El gobierno de México anunció un nuevo plan de inversión en energía solar para el próximo año.",
         "México anuncia un plan de energía solar."),
        ("fr", "La banque centrale a relevé ses taux d'intérêt d'un demi-point pour lutter contre la hausse des prix.",
         "La banque centrale relève ses taux contre l'inflation."),
        ("fr", "L'équipe nationale a remporté le championnat après une séance de tirs au but dramatique.",
         "L'équipe nationale remporte le championnat aux tirs au but."),
        ("fr", "Le président du Sénégal a inauguré un nouveau port à Dakar pour développer le commerce régional.",
         "Le Sénégal inaugure un nouveau port à Dakar."),
        ("pt", "O banco central aumentou a taxa de juros em meio ponto para conter a alta dos preços.",
         "Banco central aumenta juros para conter a inflação."),
        ("pt", "A seleção nacional venceu o campeonato após uma disputa de pênaltis dramática na final.",
         "Seleção vence o campeonato nos pênaltis."),
        ("pt", "O governo do Brasil anunciou novas medidas para proteger a floresta amazônica.",
         "Brasil anuncia medidas para proteger a Amazônia."),
    ]
    names = {"en": "English", "es": "Spanish", "fr": "French", "pt": "Portuguese"}
    return pd.DataFrame([{"lang": l, "language": names[l], "title": s, "text": t, "summary": s,
                          "url": "", "dataset": "offline_sample"} for l, t, s in rows])


def offline_dated_sample() -> pd.DataFrame:
    """Tiny dated sample used only when the HuffPost dataset cannot be downloaded."""
    import numpy as np
    rng = np.random.default_rng(0)
    templates = {
        "Politics": "Lawmakers debate the new budget bill as the election campaign heats up.",
        "Business": "Shares rose after the company reported strong quarterly profits and sales growth.",
        "Technology": "The tech firm unveiled a new artificial intelligence tool for smartphone users.",
        "Sports": "The team won the championship game after a late goal from its star player.",
        "Entertainment": "The film won best picture at the awards ceremony attended by famous stars.",
    }
    rows = []
    for d in pd.date_range("2018-01-01", "2021-12-01", freq="MS"):
        for cat, text in templates.items():
            rows.append({"date": d + pd.Timedelta(days=int(rng.integers(0, 27))), "title": text[:60],
                         "text": text, "category": cat, "source_category": cat.upper(),
                         "dataset": "offline_sample"})
    return pd.DataFrame(rows)
