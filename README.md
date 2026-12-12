# 🤖 NewsBot 2.0: Advanced NLP News Intelligence System
**ITAI 2373 Final Project** | Kristina Akpan (individual submission) | [Repository](https://github.com/bookwithkai2/ITAI2373-NewsBot-Final)

NewsBot 2.0 turns raw news into structured intelligence. It classifies articles with calibrated
confidence, discovers topics and how they change over time, tracks sentiment and emotion, maps
people and organisations into a knowledge graph, writes summaries and headlines, reads Spanish,
French and Portuguese news through machine translation, and answers plain English questions such as
*"Show me positive tech news from 2018"* with follow-ups like *"what about sports?"*.

It builds on my midterm NewsBot (BBC classification, NER and sentiment) and adds topic modeling,
pre-trained language models, multilingual analysis and a conversational interface.

> **Run it:** open [`notebooks/00_Run_All_in_Colab.ipynb`](notebooks/00_Run_All_in_Colab.ipynb) in Google Colab and choose *Runtime > Run all*.

## System architecture
| Module | Capabilities | Code |
|:---|:---|:---|
| **A. Content analysis** | ensemble classification with confidence, multi-label output and explanations; LDA/NMF topics with coherence, evolution and spikes; sentiment with emotions, aspects, trends and anomalies; entity roles, relations and knowledge graph | `src/analysis/` |
| **B. Language understanding and generation** | TextRank and DistilBART summaries with ROUGE evaluation; FLAN-T5 headlines; semantic search, query expansion, clustering; corpus grounded enhancement, gap detection, figure cross-referencing | `src/language_models/` |
| **C. Multilingual intelligence** | language detection with confidence; MarianMT translation with round trip quality scores; cross-lingual regional focus, tone, story matching and cultural markers | `src/multilingual/` |
| **D. Conversational interface** | intent classification, slot extraction, follow-ups, multi-part questions, responses, reports | `src/conversation/`, `src/utils/export.py` |

All components are orchestrated by `NewsBot2System` in `src/newsbot_system.py`; settings live in
`config/settings.py`. See [docs/technical_documentation.md](docs/technical_documentation.md).

## Data
| Dataset | Used for |
|:---|:---|
| BBC News (2,225 articles, 5 categories), cased with headlines | classifier training, NER, summaries, chat |
| HuffPost News Category (dated, 2012 to 2022) | topic evolution, sentiment over time, cross-publisher test |
| XL-Sum (BBC News in English, Spanish, French, Portuguese with reference summaries) | multilingual analysis, ROUGE evaluation |

## Results
Results are produced by the notebooks when run in Google Colab; see `data/results/` and notebook 07's
evaluation summary.

## Repository structure
```
ITAI2373-NewsBot-Final/
├── README.md, requirements.txt, .gitignore
├── config/            settings.py, api_keys_template.txt
├── src/
│   ├── newsbot_system.py          integrated system (NewsBot2System)
│   ├── data_processing/           text_preprocessor, feature_extractor, data_validator, data_loader
│   ├── analysis/                  classifier, sentiment_analyzer, ner_extractor, topic_modeler
│   ├── language_models/           summarizer, generator, embeddings
│   ├── multilingual/              translator, language_detector, cross_lingual_analyzer
│   ├── conversation/              query_processor, intent_classifier, response_generator
│   └── utils/                     visualization, evaluation, export, helpers
├── notebooks/         00_Run_All_in_Colab + 01 to 07
├── tests/             test_preprocessing, test_classification, test_topic_modeling, test_integration
├── data/              raw/, processed/, models/, results/
├── docs/              technical_documentation, user_guide, api_reference, deployment_guide, individual_contributions, deployment_instructions
└── reports/           executive_summary.pdf, technical_report.pdf, presentation_slides.pdf
```

## Quick start (local)
```bash
git clone https://github.com/bookwithkai2/ITAI2373-NewsBot-Final.git
cd ITAI2373-NewsBot-Final
pip install -r requirements.txt
python -m spacy download en_core_web_sm
python -m pytest -q tests
```
```python
from config.settings import Settings
from src.data_processing.data_loader import load_bbc, load_dated_news, load_multilingual
from src.newsbot_system import NewsBot2System
s = Settings()
bot = NewsBot2System(s).build(load_bbc(s), load_dated_news(s), load_multilingual(s))
bot.analyze_article("Article text ...", title="Headline")
print(bot.chat("Show me positive tech news from 2018"))
```

## Documentation
* [Technical documentation](docs/technical_documentation.md): architecture, components, configuration, installation
* [User guide](docs/user_guide.md): tutorials, example questions, FAQ
* [API reference](docs/api_reference.md): every class and function
* [Deployment guide](docs/deployment_guide.md): Colab, local and production
* [Individual contributions](docs/individual_contributions.md)

## Individual contribution summary
I (Kristina Akpan) was not assigned to a group, so I designed, built, tested and documented every
component myself. Details: [docs/individual_contributions.md](docs/individual_contributions.md).

## Attribution
* Libraries: scikit-learn, spaCy, NLTK (VADER, WordNet), Hugging Face transformers and
  sentence-transformers, MarianMT (Helsinki-NLP), langdetect, networkx, Plotly, pandas.
* Pre-trained models: DistilBART-CNN, FLAN-T5, all-MiniLM-L6-v2, paraphrase-multilingual-MiniLM-L12-v2,
  DistilBERT SST-2, opus-mt translation models.
* Datasets: BBC News (Greene and Cunningham, 2006), HuffPost News Category (Misra, 2022), XL-Sum (Hasan et al., 2021).
* AI assistance: Claude (Anthropic) was used as a coding and writing aid, as the course permits.
