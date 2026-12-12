"""Shared fixtures: a small offline corpus so tests run anywhere (Colab or local) in seconds."""
import os
import sys

import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

TEXTS = {
    "Business": [
        "Shares in the bank rose sharply after it reported record annual profits of $5bn, beating analyst forecasts.",
        "The company announced it would cut 2,000 jobs as sales fell and the economy slowed in Europe.",
        "Oil prices climbed to a new high as investors worried about supply, pushing up costs for airlines.",
        "The central bank raised interest rates to curb inflation, and markets reacted calmly to the decision.",
    ],
    "Sports": [
        "Chelsea beat Arsenal 2-1 in the Premier League as the striker scored twice in the second half.",
        "The tennis champion won the final in straight sets to claim her third Grand Slam title.",
        "England's rugby team named a new captain ahead of the Six Nations match against Wales.",
        "The athlete broke the world record in the 100 metres at the championships in Paris.",
    ],
    "Technology": [
        "Microsoft released a new version of its software with improved security for computer users.",
        "Mobile phone makers are adding faster processors and better cameras to their latest handsets.",
        "Google launched a search tool that helps internet users find information on their phones.",
        "Broadband use is growing quickly as more homes go online to download music and video.",
    ],
    "Politics": [
        "The prime minister Tony Blair faced questions from MPs about the election campaign and tax plans.",
        "Labour and the Conservatives clashed over immigration policy ahead of the general election.",
        "The government announced new laws on identity cards after a heated debate in parliament.",
        "Gordon Brown, the chancellor, set out his budget with extra spending on schools and hospitals.",
    ],
    "Entertainment": [
        "The film won best picture at the Oscars, and its star thanked the director in an emotional speech.",
        "The band's new album went straight to number one in the music charts after a sold out tour.",
        "The actor will star in a new television drama about a family running a London theatre.",
        "Box office sales rose as the comedy film became the most popular movie of the year.",
    ],
}


@pytest.fixture(scope="session")
def small_corpus():
    rows = [{"title": t.split(",")[0][:50], "text": t, "category": c} for c, ts in TEXTS.items() for t in ts * 3]
    df = pd.DataFrame(rows)
    df["date"] = pd.date_range("2020-01-01", periods=len(df), freq="7D")
    return df
