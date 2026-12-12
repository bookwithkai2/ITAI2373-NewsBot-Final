"""Plotting helpers (Matplotlib for static figures, Plotly for interactive ones)."""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CATEGORY_COLORS = {"Business": "#4C72B0", "Entertainment": "#DD8452", "Politics": "#C44E52", "Sports": "#55A868",
                   "Technology": "#8172B3", "World": "#937860", "Health": "#DA8BC3"}


def plot_confusion_matrix(cm, labels: Sequence[str], title: str = "Confusion matrix", ax=None):
    import seaborn as sns
    ax = ax or plt.subplots(figsize=(7, 5.5))[1]
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title(title)
    return ax


def plot_reliability(table: pd.DataFrame, ax=None, title: str = "Confidence calibration"):
    """Reliability diagram: points on the diagonal mean confidence matches accuracy."""
    ax = ax or plt.subplots(figsize=(5.5, 5))[1]
    ax.plot([0, 1], [0, 1], "--", color="grey", label="perfect calibration")
    ax.plot(table["confidence"], table["accuracy"], "o-", label="model")
    for _, r in table.iterrows():
        ax.annotate(str(r["count"]), (r["confidence"], r["accuracy"]), textcoords="offset points", xytext=(4, -10), fontsize=8)
    ax.set_xlabel("Mean confidence"); ax.set_ylabel("Accuracy"); ax.set_title(title); ax.legend()
    return ax


def plot_topic_evolution(evolution: pd.DataFrame, title: str = "Topic share over time"):
    import plotly.express as px
    df = evolution.reset_index().melt(id_vars=evolution.index.name or "period", var_name="topic", value_name="share")
    xcol = evolution.index.name or "period"
    return px.area(df, x=xcol, y="share", color="topic", title=title)


def plot_sentiment_timeline(timeline: pd.DataFrame, date_col: str = "date", group_col: Optional[str] = None,
                            anomalies: Optional[pd.DataFrame] = None, title: str = "Sentiment over time"):
    import plotly.express as px
    import plotly.graph_objects as go
    fig = px.line(timeline, x=date_col, y="mean_sentiment", color=group_col, markers=True, title=title)
    if anomalies is not None and anomalies["anomaly"].any():
        a = anomalies[anomalies["anomaly"]]
        fig.add_trace(go.Scatter(x=a[date_col], y=a["mean_sentiment"], mode="markers", name="anomaly",
                                 marker=dict(size=14, symbol="x", color="black")))
    fig.add_hline(y=0, line_dash="dot", line_color="grey")
    return fig


def plot_entity_network(graph, title: str = "Entity knowledge graph", seed: int = 42, ax=None):
    import networkx as nx
    ax = ax or plt.subplots(figsize=(13, 9))[1]
    colors = {"PERSON": "#e377c2", "ORG": "#1f77b4", "GPE": "#2ca02c", "LOC": "#2ca02c", "EVENT": "#ff7f0e",
              "PRODUCT": "#9467bd", "NORP": "#8c564b"}
    pos = nx.spring_layout(graph, k=0.9, seed=seed, weight="weight")
    widths = [0.3 + d.get("weight", 1) / 15 for _, _, d in graph.edges(data=True)]
    nx.draw_networkx_edges(graph, pos, width=widths, alpha=0.35, ax=ax)
    nx.draw_networkx_nodes(graph, pos, node_color=[colors.get(graph.nodes[n].get("label"), "#7f7f7f") for n in graph],
                           node_size=[60 + 4 * graph.nodes[n].get("mentions", 1) for n in graph], alpha=0.85, ax=ax)
    nx.draw_networkx_labels(graph, pos, font_size=8, ax=ax)
    for lab, col in list(colors.items())[:6]:
        ax.scatter([], [], color=col, label=lab)
    ax.legend(loc="lower left", title="Type"); ax.set_title(title); ax.axis("off")
    return ax


def plot_bar(series: pd.Series, title: str, xlabel: str = "", color: str = "#4C72B0", ax=None, horizontal: bool = True):
    ax = ax or plt.subplots(figsize=(8, 4.5))[1]
    (series.sort_values().plot.barh if horizontal else series.plot.bar)(ax=ax, color=color)
    ax.set_title(title); ax.set_xlabel(xlabel)
    return ax


def wordcloud_grid(term_weights: Dict[str, Dict[str, float]], cols: int = 3, title: str = ""):
    from wordcloud import WordCloud
    rows = int(np.ceil(len(term_weights) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 3.8 * rows))
    for ax, (name, weights) in zip(np.ravel(axes), term_weights.items()):
        ax.imshow(WordCloud(width=600, height=380, background_color="white", random_state=0)
                  .generate_from_frequencies({k: max(v, 1e-6) for k, v in weights.items()}))
        ax.set_title(name); ax.axis("off")
    for ax in np.ravel(axes)[len(term_weights):]:
        ax.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    return fig
