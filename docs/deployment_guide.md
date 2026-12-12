# NewsBot 2.0 Deployment Guide

NewsBot 2.0 is delivered as a Python package with notebooks. This guide explains how to run it in
three settings, from simplest to production.

## 1. Google Colab (course setting)
1. Open `notebooks/00_Run_All_in_Colab.ipynb` in Colab from GitHub.
2. Runtime > Change runtime type > T4 GPU (optional).
3. Runtime > Run all. The runner clones the repository, installs `requirements.txt`, runs the test
   suite and executes notebooks 01 to 07 in order, then offers a zip of the executed notebooks and results.

Free tier limits: about 12 GB RAM and sessions that end after inactivity. Default dataset sizes
(2,000 BBC articles, 6,000 dated items, 240 multilingual articles) stay well within these limits.

## 2. Local workstation or server
```bash
git clone https://github.com/bookwithkai2/ITAI2373-NewsBot-Final.git
cd ITAI2373-NewsBot-Final
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
python -m pytest -q tests
```
Use the system from Python:
```python
from config.settings import Settings
from src.data_processing.data_loader import load_bbc, load_dated_news, load_multilingual
from src.newsbot_system import NewsBot2System
s = Settings()
bot = NewsBot2System(s).build(load_bbc(s), load_dated_news(s), load_multilingual(s))
print(bot.chat("What topics are trending?"))
```
Hardware: 4 CPU cores and 8 GB RAM are enough; a GPU speeds up summarization and translation about
five to ten times. Models are cached in `~/.cache/huggingface` after the first download.

## 3. Production service (design)
For a newsroom deployment the same classes can be wrapped in a web API:
* **API layer:** FastAPI or Flask with endpoints `/analyze` (POST article, returns `analyze_article`
  JSON), `/query` (POST question, returns `chat` text) and `/report`.
* **Model lifecycle:** build once, then persist the trained classifier and topic models with
  `joblib` (`data/models/`) and load them at start-up instead of retraining.
* **Scaling:** run several API workers behind a load balancer; put transformer models on a GPU
  worker; queue batch jobs (for example with Celery and Redis) for nightly feed processing.
* **Monitoring:** log `processing_seconds`, error counts per step and the share of predictions flagged
  for review; a rising review rate signals drift and the need to retrain on new articles.
* **Security:** keep keys in environment variables (never in the repository; see
  `config/api_keys_template.txt`), validate input size, and rate-limit public endpoints.
* **Containers:** a Docker image based on `python:3.12-slim` with `requirements.txt` and the spaCy
  model installed at build time makes the service reproducible.

## 4. Updating the models
1. Add newly labelled articles to the training data.
2. Re-run notebook 02 (classifier) and notebook 03 (topics), check the evaluation tables.
3. Commit the new metrics in `data/results/` and redeploy.
