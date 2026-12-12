# NewsBot 2.0 User Guide

This guide is for people who want to use NewsBot without reading its code: editors, analysts,
communications staff and students.

## What NewsBot does
NewsBot reads news articles and tells you, in seconds:
* **what the article is about** (category, with how sure it is, and other topics it touches);
* **its tone** (positive, negative or neutral, plus emotions such as joy or fear);
* **who and what it mentions** (people with their roles, companies, places, money) and how they are connected;
* **a short summary** and suggested headlines;
* **context** from other coverage, and whether figures in the article appear elsewhere;
* **for articles in Spanish, French or Portuguese:** the language, an English translation, and the same analysis.

You can also **ask questions in plain English**, such as "Show me positive tech news from 2018".

## Getting started in Google Colab (no installation)
1. Open the repository on GitHub and click `notebooks/00_Run_All_in_Colab.ipynb`, then the
   **Open in Colab** button (or open any single notebook the same way).
2. In Colab choose **Runtime > Change runtime type > T4 GPU** (optional, makes it faster).
3. Choose **Runtime > Run all**. The first cell downloads everything it needs.

## Tutorial 1: analyse an article
In notebook 07 (or any notebook after the system is built):
```python
result = bot.analyze_article("Paste the article text here", title="Optional headline")
result["classification"]   # category, confidence, other labels, review flag
result["sentiment"]        # label, score, emotions
result["summary"]["summary"]
result["insights"]         # plain language findings
```
A **review flag** means NewsBot is less than 60% sure; a person should check the category.

## Tutorial 2: ask questions
```python
print(bot.chat("Show me positive tech news from 2018"))
print(bot.chat("what about sports?"))          # follow-up keeps 'positive' and '2018'
print(bot.chat("only the negative ones"))
```

### Example questions
| You want to | Ask |
|:---|:---|
| find articles | "Show me business news from 2020", "Articles mentioning Chelsea" |
| get a summary | "Summarize the news about the election" |
| check tone | "Is coverage of Microsoft positive or negative?", "How has sentiment about politics changed over time?" |
| compare | "Compare Apple and Google", "Compare sports and politics" |
| explore people and organisations | "Who is Gordon Brown?", "How are Tony Blair and Gordon Brown connected?" |
| see trends | "What topics are trending?" |
| read other languages | "How is football covered in Spanish media?", "translate: El banco central subió los tipos." |
| classify a text | "classify: paste the text after the colon" |
| see all options | "help" |

You can ask two things at once: "Show me business news from 2020 and also summarize the politics news".

## Tutorial 3: reports
```python
report = bot.generate_insights_report(report_type="comprehensive")   # also: summary, trends, comparative
print(report["html_path"])   # open this file in a browser
```
Reports are saved in `data/results/` as Markdown and HTML.

## FAQ and troubleshooting
**The first run is slow.** It downloads language models (about 2 GB in total) once per Colab session. A GPU runtime is much faster.

**I see "using fallback" warnings.** A model could not be downloaded (for example on a restricted network). NewsBot keeps working with simpler methods; results are slightly less fluent.

**Why is an article flagged for review?** Its top category is below 60% confidence, usually because it mixes topics (for example a football club takeover is both Sports and Business) or comes from a very different publication.

**Can it read languages other than English?** Detection works for many languages. Translation and full analysis are set up for Spanish, French and Portuguese; other pairs work if a Helsinki-NLP opus-mt model exists for them.

**Does NewsBot check facts?** No. It only shows whether the figures in an article also appear in other articles in its collection. Always verify important facts with original sources.

**What does a sentiment score mean?** It ranges from minus 1 (very negative) to plus 1 (very positive); between minus 0.05 and plus 0.05 counts as neutral. It reflects word choice, not whether the news is good or bad for any particular person.

**Colab says it ran out of memory.** Restart the runtime and run one notebook at a time, or lower `max_articles` and `dated_news_sample` in `config/settings.py`.

## Video demonstrations
This project is submitted with a PowerPoint presentation (option A); no video is included.
