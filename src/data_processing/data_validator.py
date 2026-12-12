"""Data quality checks for news datasets."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import pandas as pd


@dataclass
class ValidationReport:
    """Result of ``DataValidator.validate``."""
    n_rows: int
    issues: Dict[str, int] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)
    category_counts: Dict[str, int] = field(default_factory=dict)
    length_stats: Dict[str, float] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return not self.warnings

    def summary(self) -> str:
        lines = [f"Rows: {self.n_rows}", "Issues: " + ", ".join(f"{k}={v}" for k, v in self.issues.items())]
        if self.category_counts:
            lines.append("Categories: " + ", ".join(f"{k} {v}" for k, v in self.category_counts.items()))
        if self.length_stats:
            lines.append("Words per article: " + ", ".join(f"{k} {v:.0f}" for k, v in self.length_stats.items()))
        lines += [f"WARNING: {w}" for w in self.warnings] or ["All checks passed"]
        return "\n".join(lines)


class DataValidator:
    """Checks missing values, duplicates, text length, label balance and encoding problems."""

    def __init__(self, text_col: str = "text", label_col: Optional[str] = "category",
                 min_words: int = 20, max_imbalance: float = 5.0):
        self.text_col, self.label_col = text_col, label_col
        self.min_words, self.max_imbalance = min_words, max_imbalance

    def validate(self, df: pd.DataFrame) -> ValidationReport:
        if self.text_col not in df.columns:
            raise KeyError(f"Missing text column '{self.text_col}'")
        text = df[self.text_col].fillna("").astype(str)
        words = text.str.split().str.len()
        report = ValidationReport(n_rows=len(df))
        report.issues = {
            "missing_text": int((text.str.strip() == "").sum()),
            "duplicates": int(text.duplicated().sum()),
            "too_short": int((words < self.min_words).sum()),
            "encoding_artifacts": int(text.str.contains("Â|â€", regex=True).sum()),
        }
        report.length_stats = {"mean": float(words.mean() or 0), "median": float(words.median() or 0),
                               "min": float(words.min() or 0), "max": float(words.max() or 0)}
        if self.label_col and self.label_col in df.columns:
            counts = df[self.label_col].value_counts()
            report.category_counts = counts.to_dict()
            report.issues["missing_label"] = int(df[self.label_col].isna().sum())
            if len(counts) > 1 and counts.max() / max(counts.min(), 1) > self.max_imbalance:
                report.warnings.append(f"class imbalance ratio {counts.max() / counts.min():.1f}")
        if report.issues["missing_text"]:
            report.warnings.append(f"{report.issues['missing_text']} empty texts")
        if report.issues["duplicates"] > 0.05 * max(len(df), 1):
            report.warnings.append(f"{report.issues['duplicates']} duplicate texts")
        return report

    def clean(self, df: pd.DataFrame) -> pd.DataFrame:
        """Drop empty, duplicate and too short rows; fix the £ encoding artifact."""
        out = df.copy()
        out[self.text_col] = out[self.text_col].fillna("").astype(str).str.replace("Â£", "£", regex=False)
        out = out[out[self.text_col].str.split().str.len() >= self.min_words]
        out = out.drop_duplicates(subset=[self.text_col])
        if self.label_col and self.label_col in out.columns:
            out = out.dropna(subset=[self.label_col])
        return out.reset_index(drop=True)
