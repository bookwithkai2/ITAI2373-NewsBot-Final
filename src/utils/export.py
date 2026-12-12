"""Report generation: Markdown / HTML insight reports and CSV / JSON exports."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd


def _to_jsonable(obj):
    if isinstance(obj, (pd.Timestamp, datetime)):
        return obj.isoformat()
    if isinstance(obj, pd.DataFrame):
        return obj.to_dict(orient="records")
    if isinstance(obj, set):
        return sorted(obj)
    if hasattr(obj, "tolist"):
        return obj.tolist()
    if hasattr(obj, "item"):
        return obj.item()
    return str(obj)


class ReportExporter:
    """Write analysis results to data/results in several formats."""

    def __init__(self, out_dir="data/results"):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)

    def to_json(self, obj, name: str) -> Path:
        path = self.out_dir / f"{name}.json"
        path.write_text(json.dumps(obj, default=_to_jsonable, indent=2, ensure_ascii=False))
        return path

    def to_csv(self, df: pd.DataFrame, name: str) -> Path:
        path = self.out_dir / f"{name}.csv"
        df.to_csv(path, index=False)
        return path

    @staticmethod
    def article_report_markdown(analysis: Dict) -> str:
        """Readable Markdown report for one analyzed article."""
        c, s = analysis.get("classification", {}), analysis.get("sentiment", {})
        lines = [f"# NewsBot 2.0 article report", "",
                 f"**Title:** {analysis.get('title', '(untitled)')}  ",
                 f"**Language:** {analysis.get('language', {}).get('language', '?')}  ",
                 f"**Category:** {c.get('category')} ({c.get('confidence', 0):.0%} confidence)"
                 + ("  (flagged for review)" if c.get("needs_review") else ""), ""]
        if analysis.get("summary"):
            lines += ["## Summary", analysis["summary"].get("summary", ""), ""]
        if s:
            lines += ["## Sentiment", f"{s.get('label')} (score {s.get('score', 0):+.2f}, confidence {s.get('confidence', 0):.0%})", ""]
            emos = s.get("emotions", {})
            if emos:
                top = sorted(emos.items(), key=lambda kv: -kv[1])[:3]
                lines.append("Top emotions: " + ", ".join(f"{k} {v:.1f}/1000 words" for k, v in top))
                lines.append("")
        if analysis.get("entities"):
            lines += ["## Key entities"] + [f"* {e['entity']} ({e['label']})" + (f", {e['role']}" if e.get("role") else "")
                                            for e in analysis["entities"][:10]] + [""]
        if analysis.get("relationships"):
            lines += ["## Relationships"] + [f"* {r['subject']} -[{r['relation']}]-> {r['object']}"
                                             for r in analysis["relationships"][:8]] + [""]
        if analysis.get("topics"):
            lines += ["## Topics"] + [f"* {t['label']} ({t['weight']:.0%})" for t in analysis["topics"]] + [""]
        if analysis.get("headlines"):
            lines += ["## Suggested headlines"] + [f"* {k}: {v}" for k, v in analysis["headlines"].items()] + [""]
        if analysis.get("insights"):
            lines += ["## Insights"] + [f"* {i}" for i in analysis["insights"]] + [""]
        lines.append(f"_Generated {datetime.now():%Y-%m-%d %H:%M}_")
        return "\n".join(lines)

    def save_markdown(self, text: str, name: str) -> Path:
        path = self.out_dir / f"{name}.md"
        path.write_text(text, encoding="utf-8")
        return path

    def save_html(self, markdown_text: str, name: str, title: str = "NewsBot 2.0 report") -> Path:
        """Minimal HTML wrapper so a report opens in any browser (no extra packages)."""
        import html
        body = []
        for line in markdown_text.splitlines():
            if line.startswith("# "):
                body.append(f"<h1>{html.escape(line[2:])}</h1>")
            elif line.startswith("## "):
                body.append(f"<h2>{html.escape(line[3:])}</h2>")
            elif line.startswith("* "):
                body.append(f"<li>{html.escape(line[2:])}</li>")
            elif line.strip():
                body.append(f"<p>{html.escape(line).replace('**', '')}</p>")
        page = (f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{html.escape(title)}</title>"
                "<style>body{font-family:Arial,sans-serif;max-width:820px;margin:2em auto;line-height:1.5}"
                "h1{color:#1F3A5F}h2{color:#1F3A5F;border-bottom:1px solid #ddd}</style></head><body>"
                + "\n".join(body) + "</body></html>")
        path = self.out_dir / f"{name}.html"
        path.write_text(page, encoding="utf-8")
        return path
