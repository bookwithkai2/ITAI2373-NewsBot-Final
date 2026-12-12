# NewsBot 2.0 Technical Documentation

**Author:** Kristina Akpan (individual submission) | **Course:** ITAI 2373 Natural Language Processing | **Version:** 2.0.0

## 1. Architecture overview

NewsBot 2.0 is a modular Python package (`src/`) orchestrated by one class, `NewsBot2System`
(`src/newsbot_system.py`). Every capability lives in its own module with a single responsibility,
and every heavy model has a lightweight fallback so the system degrades gracefully.

```
                         +---------------------------+
   user query  --------> |  Conversation (Module D)  |  intent_classifier -> query_processor -> response_generator
                         +-------------+-------------+
                                       | execute(intent, slots)
   article text ---------------------->v
                         +---------------------------+
                         |      NewsBot2System       |  config/settings.py, logging, timings, lazy model loading
                         +---------------------------+
        |                  |                    |                     |
        v                  v                    v                     v
  data_processing     analysis (Module A)   language_models (B)   multilingual (C)
  preprocessor        classifier            summarizer            language_detector
  feature_extractor   sentiment_analyzer    generator/enhancer    translator
  data_validator      ner_extractor         embeddings/search     cross_lingual_analyzer
  data_loader         topic_modeler
        |                                                              |
        +------------------------ utils: evaluation, visualization, export
```

### Data flow for one article (`analyze_article`)
1. **Clean** the text (HTML, URLs, encoding artifacts) while keeping sentences and case.
2. **Detect language** (langdetect + stopword profiles, with confidence).
3. If not English, **translate** with MarianMT and continue on the translation.
4. **Parse once** with spaCy; the same parsed document feeds NER and relation extraction.
5. **Classify** (ensemble, calibrated probabilities, review flag, secondary labels) and **explain**.
6. **Sentiment**: sentence level VADER, confidence, emotions, aspects, key phrases.
7. **Topics**: the article's topic distribution from the fitted topic model.
8. **Summary** (DistilBART, or TextRank fallback) and optional **headlines** (FLAN-T5).
9. **Enhancement**: entity background, related articles, statistics, numeric claim cross-referencing.
10. **Insights**: plain language findings assembled from all of the above.

Each step runs inside its own error boundary; a failure is recorded in `result["errors"]` and the
other steps still complete.

### Data flow for a query (`chat`)
`QueryProcessor` splits multi-part questions, classifies each part's intent, extracts slots
(categories, sentiment, time frame, entities, languages, count), merges them with the conversation
context for follow-ups, and calls `NewsBot2System.execute`, which filters and ranks the indexed
collection and returns structured data. `ResponseGenerator` turns that into text.

## 2. Datasets

| Dataset | Size used | Purpose | Loader |
|:---|:---|:---|:---|
| BBC News (Greene and Cunningham, 2006), cased with headlines | 2,000 of 2,225 articles, 5 categories | classification training, NER, summaries, conversation | `load_bbc` |
| HuffPost News Category (Misra, 2022) | 6,000 dated items, 2012 to 2022 | topic evolution, sentiment over time, cross-publisher test | `load_dated_news` |
| XL-Sum (Hasan et al., 2021) | 60 articles each in English, Spanish, French, Portuguese | language detection, translation, cross-lingual analysis, ROUGE evaluation | `load_multilingual` |

All loaders cache to `data/raw/`. If a source cannot be downloaded, a small clearly labelled offline
sample is used instead (`dataset` column = `offline_sample`) so notebooks and tests still run.

## 3. Components

### 3.1 Data processing (`src/data_processing`)
* **TextPreprocessor**: `clean` (structure preserving) and `preprocess` (lowercase, contraction
  expansion, ASCII folding, stopwords including news fillers, noun then verb lemmatization).
* **FeatureExtractor**: TF-IDF (unigrams + bigrams, sublinear TF), distinctive terms per group
  (lift over other groups), writing style meta features.
* **DataValidator**: missing text, duplicates, short texts, encoding artifacts, class imbalance.

### 3.2 Advanced content analysis (Module A, `src/analysis`)
* **AdvancedNewsClassifier**: soft voting ensemble of Logistic Regression, a calibrated linear SVM
  (`CalibratedClassifierCV`) and Complement Naive Bayes on shared TF-IDF features.
  `predict_with_confidence` returns the category, calibrated confidence, margin, top alternatives,
  secondary labels above `multilabel_threshold` and a `needs_review` flag below `confidence_threshold`.
  `explain_prediction` lists the terms with the largest coefficient x TF-IDF contribution and the most
  similar training articles. `evaluate` reports accuracy, macro F1, per class metrics, confusion matrix
  and expected calibration error (ECE).
* **SentimentAnalyzer**: mean sentence VADER score (whole-article VADER saturates on long texts),
  confidence from polarity agreement and magnitude, seven emotions from a lexicon with a sports
  vocabulary correction, subjectivity, aspect sentiment, key phrases, optional DistilBERT SST-2 second
  opinion, `track_sentiment_over_time` and rolling z-score `detect_sentiment_anomalies`.
* **EntityRelationshipMapper**: spaCy NER with normalization and person roles (titles and
  appositions); relation triples from dependency patterns (subject-verb-object, verb + preposition,
  "X of Y", "X in Y", apposition); a networkx knowledge graph with co-occurrence weights and typed
  relations; `key_entities` (degree centrality) and `find_entity_connections` (direct links, shared
  articles, shortest paths).
* **TopicModeler**: LDA on counts or NMF on TF-IDF; NPMI coherence, diversity and seed stability;
  `select_n_topics` grid; automatic labels; `topic_evolution`, `trending_topics` (trend slopes),
  `detect_topic_spikes`; KMeans clustering on topic distributions; Plotly topic bars and an
  intertopic distance map (MDS); optional pyLDAvis export.

### 3.3 Language understanding and generation (Module B, `src/language_models`)
* **IntelligentSummarizer**: Lead-n baseline, TextRank (PageRank on a TF-IDF sentence graph with a
  position prior), abstractive DistilBART-CNN with chunking for long texts; brief, balanced and
  detailed lengths; Maximal Marginal Relevance multi-document summaries; quality report (compression,
  name coverage, unsupported numbers as a hallucination check, Flesch readability, ROUGE if a
  reference is given).
* **ContentGenerator**: FLAN-T5 headlines in four styles and grounded question answering, with
  extractive fallbacks.
* **ContentEnhancer**: corpus grounded entity background, related coverage, statistics, collection
  insights, information gap detection and numeric claim cross-referencing.
* **EmbeddingModel / SemanticSearchEngine**: sentence-transformers (MiniLM) with a TF-IDF + SVD
  fallback; semantic search with metadata filters, similar articles, clustering, near-duplicate
  detection, and query expansion (WordNet synonyms + pseudo relevance feedback).

### 3.4 Multilingual intelligence (Module C, `src/multilingual`)
* **LanguageDetector**: langdetect probabilities blended with stopword profiles for short text;
  `detect_mixed` for code-switched text; reliability flag below 0.60 confidence.
* **Translator**: MarianMT models per language pair, loaded on demand and cached; sentence level
  batching; `assess_quality` via round trip chrF and multilingual embedding similarity.
* **CrossLingualAnalyzer**: regional focus (place entities mapped to world regions), tone by language,
  distinctive vocabulary per edition, cross-lingual story matching on original text with multilingual
  embeddings, cultural markers (currencies, honorifics, local date formats, festivals), coverage depth.

### 3.5 Conversational interface (Module D, `src/conversation`)
* **IntentClassifier**: 10 intents (search, summarize, sentiment, compare, entity_info, topics,
  translate, classify, help, greeting); word and character TF-IDF + Logistic Regression trained on
  template generated queries, with high precision rule overrides and a low confidence fallback to search.
* **QueryProcessor**: slot extraction, multi-part splitting, `ConversationContext` (history, last
  intent and slots), follow-up detection and slot inheritance.
* **ResponseGenerator**: templated natural language answers per intent, with suggestions and a
  clarification note when intent confidence is low.

### 3.6 Utilities (`src/utils`)
`evaluation.py` (ECE, reliability tables, ROUGE-1/2/L, chrF, Flesch, NPMI, topic diversity),
`visualization.py` (confusion matrix, reliability diagram, topic evolution, sentiment timeline,
entity network, word clouds), `export.py` (JSON, CSV, Markdown and HTML reports), `helpers.py`
(logging, optional imports, NLTK/spaCy loading, `Seq2SeqModel` wrapper for BART/T5/MarianMT).

## 4. Configuration manual

All settings live in `config/settings.py` (`Settings` dataclass). Any scalar setting can be overridden
by an environment variable `NEWSBOT_<NAME>` or a keyword argument.

| Setting | Default | Effect |
|:---|:---|:---|
| `use_transformers` | True | False forces lightweight fallbacks (no model downloads) |
| `confidence_threshold` | 0.60 | predictions below this are flagged for review |
| `multilabel_threshold` | 0.25 | secondary categories above this probability are reported |
| `n_topics`, `topic_method` | 10, lda | topic model size and algorithm |
| `summarization_model` | sshleifer/distilbart-cnn-12-6 | abstractive summarizer |
| `generation_model` | google/flan-t5-base | headline and answer generation |
| `embedding_model` | all-MiniLM-L6-v2 | English semantic search |
| `multilingual_embedding_model` | paraphrase-multilingual-MiniLM-L12-v2 | cross-lingual matching and translation quality |
| `translation_model_template` | Helsinki-NLP/opus-mt-{src}-{tgt} | translation model per language pair |
| `anomaly_z_threshold` | 2.0 | sentiment anomaly sensitivity |
| `max_articles`, `dated_news_sample`, `multilingual_per_language` | 2000, 6000, 60 | dataset sizes (Colab memory) |

Example: `NEWSBOT_USE_TRANSFORMERS=false` or `Settings(n_topics=12, topic_method="nmf")`.

## 5. Installation guide
1. **Google Colab (recommended):** open `notebooks/00_Run_All_in_Colab.ipynb` from the repository in
   Colab, choose Runtime > Change runtime type > T4 GPU, and Run all. Each individual notebook also
   has a setup cell that clones the repository and installs `requirements.txt`.
2. **Local:** Python 3.10 or newer.
   ```bash
   git clone https://github.com/bookwithkai2/ITAI2373-NewsBot-Final.git
   cd ITAI2373-NewsBot-Final
   pip install -r requirements.txt
   python -m spacy download en_core_web_sm
   python -m pytest -q tests
   jupyter notebook notebooks/
   ```
3. No API keys are required. `config/api_keys_template.txt` documents optional keys for extensions.

## 6. Error handling, logging and performance
* Every model load is wrapped: if a model cannot be downloaded, the component logs a warning and uses
  its fallback (TextRank, TF-IDF + SVD embeddings, template headlines, VADER only).
* `analyze_article` isolates each step; `batch_analysis` records per-article errors; `execute` turns
  any exception into a friendly response.
* Transformer models are loaded lazily on first use and cached; spaCy parses each article once and
  `nlp.pipe` batches parsing for the knowledge graph; `NewsBot2System.timings` records build times.

## 7. Testing
`tests/` contains 19 pytest tests on a small offline corpus (no downloads), covering preprocessing and
validation, classification confidence and explanations, sentiment and anomaly detection, NER,
relations and graph paths, LDA/NMF and topic evolution, evaluation metrics, language detection,
summarization, intent accuracy, end-to-end analysis, chat follow-ups and batch error handling.
Notebook 07 also runs edge-case and performance tests on the full system.

## 8. Limitations and ethics
* Training data come from one British outlet (2004 to 2005) and one American outlet (2012 to 2022);
  categories and vocabulary reflect those newsrooms. Accuracy drops on other publishers, which is why
  low confidence predictions are routed to a person.
* Lexicon sentiment and emotion scores are signals, not ground truth, and transformer sentiment
  models trained on reviews transfer imperfectly to news.
* Entity sentiment about real people and organisations can be wrong and could harm reputations if
  used without review.
* Machine translation can change names and nuance; quality scores flag weak translations.
* The fact cross-referencing step only compares articles in the collection; it does not verify facts
  against authoritative sources.

## 9. References
* Greene, D. and Cunningham, P. (2006). Practical solutions to the problem of diagonal dominance in kernel document clustering. ICML.
* Misra, R. (2022). News Category Dataset. arXiv:2209.11429.
* Hasan, T. et al. (2021). XL-Sum: Large-scale multilingual abstractive summarization for 44 languages. Findings of ACL.
* Blei, D., Ng, A. and Jordan, M. (2003). Latent Dirichlet Allocation. JMLR.
* Hutto, C. and Gilbert, E. (2014). VADER: A parsimonious rule-based model for sentiment analysis. ICWSM.
* Mihalcea, R. and Tarau, P. (2004). TextRank: Bringing order into texts. EMNLP.
* Lewis, M. et al. (2020). BART: Denoising sequence-to-sequence pre-training. ACL.
* Reimers, N. and Gurevych, I. (2019). Sentence-BERT. EMNLP.
* Tiedemann, J. and Thottingal, S. (2020). OPUS-MT: Building open translation services for the world. EAMT.
* Lin, C.-Y. (2004). ROUGE: A package for automatic evaluation of summaries. ACL Workshop.
* Popović, M. (2015). chrF: character n-gram F-score for automatic MT evaluation. WMT.
* Röder, M., Both, A. and Hinneburg, A. (2015). Exploring the space of topic coherence measures. WSDM.
