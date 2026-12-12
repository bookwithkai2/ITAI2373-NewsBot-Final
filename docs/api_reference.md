# NewsBot 2.0 API Reference

Generated from the docstrings in the source code. Every public class and function is listed with its signature.

Import paths assume the repository root is on `sys.path` (the notebooks do this automatically).

## `config.settings`
*File:* `config/settings.py`

NewsBot 2.0 configuration management.

### class `Settings(project_root: 'Path' = PosixPath('/home/claude/ITAI2373-NewsBot-Final'), data_dir: 'Path' = PosixPath('/home/claude/ITAI2373-NewsBot-Final/data'), raw_dir: 'Path' = PosixPath('/home/claude/ITAI2373-NewsBot-Final/data/raw'), processed_dir: 'Path' = PosixPath('/home/claude/ITAI2373-NewsBot-Final/data/processed'), models_dir: 'Path' = PosixPath('/home/claude/ITAI2373-NewsBot-Final/data/models'), results_dir: 'Path' = PosixPath('/home/claude/ITAI2373-NewsBot-Final/data/results'), bbc_url: 'str' = 'https://raw.githubusercontent.com/suraj-deshmukh/BBC-Dataset-News-Classification/master/dataset/dataset.csv', max_articles: 'int' = 2000, dated_news_sample: 'int' = 6000, multilingual_languages: 'List[str]' = <factory>, multilingual_per_language: 'int' = 60, random_state: 'int' = 42, tfidf_max_features: 'int' = 15000, tfidf_ngram_range: 'tuple' = (1, 2), confidence_threshold: 'float' = 0.6, multilabel_threshold: 'float' = 0.25, n_topics: 'int' = 10, topic_method: 'str' = 'lda', topic_max_features: 'int' = 5000, use_transformers: 'bool' = True, summarization_model: 'str' = 'sshleifer/distilbart-cnn-12-6', generation_model: 'str' = 'google/flan-t5-base', embedding_model: 'str' = 'sentence-transformers/all-MiniLM-L6-v2', multilingual_embedding_model: 'str' = 'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2', sentiment_model: 'str' = 'distilbert/distilbert-base-uncased-finetuned-sst-2-english', translation_model_template: 'str' = 'Helsinki-NLP/opus-mt-{src}-{tgt}', sentiment_positive_threshold: 'float' = 0.05, sentiment_negative_threshold: 'float' = -0.05, anomaly_z_threshold: 'float' = 2.0, max_results: 'int' = 5, max_history: 'int' = 20, batch_size: 'int' = 32, spacy_model: 'str' = 'en_core_web_sm', log_level: 'str' = 'INFO') -> None`
Central configuration object for every NewsBot 2.0 component.

* `to_dict(self) -> 'Dict'`: Settings as a plain dictionary (paths converted to strings).

## `src.newsbot_system`
*File:* `src/newsbot_system.py`

NewsBot 2.0 integrated system.

### class `NewsBot2System(settings: 'Optional[Settings]' = None, use_transformers: 'Optional[bool]' = None)`
Main orchestrator for NewsBot 2.0.

* `analyze_article(self, article_text: 'str', title: 'str' = '', summarize: 'bool' = True, headlines: 'bool' = False, enhance: 'bool' = True) -> 'Dict'`: Comprehensive analysis of one article; each step is isolated so one failure cannot break the rest.
* `batch_analysis(self, articles: 'Sequence', titles: 'Optional[Sequence[str]]' = None, **kw) -> 'pd.DataFrame'`: Analyze many articles; errors in one article are recorded, not raised.
* `build(self, labeled: 'pd.DataFrame', dated: 'Optional[pd.DataFrame]' = None, multilingual: 'Optional[pd.DataFrame]' = None, graph_sample: 'int' = 2500) -> "'NewsBot2System'"`: Train the classifier on ``labeled`` (BBC), and index labeled + dated articles for search and chat.
* `chat(self, query: 'str') -> 'str'`: Answer a natural language query (handles multi-part questions and follow-ups).
* `execute(self, intent: 'str', slots: 'Dict', query: 'str') -> 'Dict'`: Run one understood request against the indexed collection (called by QueryProcessor).
* `generate_insights_report(self, articles: 'Optional[pd.DataFrame]' = None, report_type: 'str' = 'comprehensive', name: 'str' = 'insights_report') -> 'Dict'`: Collection report: summary | comprehensive | trends | comparative. Saved as Markdown + HTML.
* property `generator`
* property `multilingual_embedder`
* property `summarizer`
* property `translator`

## `src.data_processing.data_loader`
*File:* `src/data_processing/data_loader.py`

Dataset loaders for NewsBot 2.0.

### `load_bbc(settings: 'Optional[Settings]' = None, sample: 'Optional[int]' = None) -> 'pd.DataFrame'`
Load the cased BBC News corpus with headlines. Columns: article_id, title, text, category.

### `load_dated_news(settings: 'Optional[Settings]' = None, sample: 'Optional[int]' = None) -> 'pd.DataFrame'`
HuffPost News Category dataset with real publication dates.

Returns columns: date (datetime), title, text, category, source_category, dataset.
Only categories that map onto NewsBot categories (plus World and Health) are kept.

### `load_multilingual(settings: 'Optional[Settings]' = None, languages: 'Optional[List[str]]' = None, per_language: 'Optional[int]' = None) -> 'pd.DataFrame'`
XL-Sum BBC articles in several languages, with reference summaries.

Columns: lang (ISO code), language, title, text, summary, url, dataset.

### `offline_dated_sample() -> 'pd.DataFrame'`
Tiny dated sample used only when the HuffPost dataset cannot be downloaded.

### `offline_multilingual_sample() -> 'pd.DataFrame'`
Small authored sample (clearly labelled) used only when XL-Sum cannot be downloaded.

## `src.data_processing.text_preprocessor`
*File:* `src/data_processing/text_preprocessor.py`

Text preprocessing (enhanced from the midterm NewsBot).

### class `TextPreprocessor(extra_stopwords: 'Optional[Iterable[str]]' = None, min_token_len: 'int' = 3, language: 'str' = 'english')`
Configurable cleaning, tokenization and lemmatization pipeline.

* `basic_clean(self, text) -> 'str'`: Lowercase, ascii folded, letters only.
* `clean(self, text) -> 'str'`: Light cleaning that preserves sentence structure (for spaCy, VADER, summarizers).
* `expand_contractions(text: 'str') -> 'str'`: won't -> will not, can't -> cannot, n't -> not, ...
* `normalize(text) -> 'str'`: Fix encoding artifacts, HTML, URLs and whitespace while keeping case and punctuation.
* `preprocess(self, text) -> 'str'`: Tokens joined with spaces, ready for TF-IDF or topic models.
* `preprocess_many(self, texts: 'Iterable') -> 'List[str]'`
* `sentences(text) -> 'List[str]'`: Split text into sentences (NLTK punkt), dropping fragments under 4 words.
* `tokenize(self, text) -> 'List[str]'`: Clean, tokenize, drop stopwords and short tokens, lemmatize (noun then verb).

## `src.data_processing.feature_extractor`
*File:* `src/data_processing/feature_extractor.py`

Feature extraction: TF-IDF, distinctive terms, engineered linguistic features and embeddings.

### class `FeatureExtractor(max_features: 'int' = 15000, ngram_range=(1, 2), min_df: 'int' = 2, max_df: 'float' = 0.8, sublinear_tf: 'bool' = True)`
Wraps a TF-IDF vectorizer and adds category level term analysis and meta features.

* `fit_transform(self, processed_texts: 'Sequence[str]')`
* `meta_features(texts: 'Sequence[str]') -> 'pd.DataFrame'`: Length, punctuation, number and quotation features that describe writing style.
* `top_terms_by_group(self, labels: 'Sequence[str]', n: 'int' = 10, distinctive: 'bool' = True) -> 'Dict[str, List]'`: Top terms per label; distinctive=True ranks by lift over the other labels.
* `transform(self, processed_texts: 'Sequence[str]')`
* property `vocabulary`

## `src.data_processing.data_validator`
*File:* `src/data_processing/data_validator.py`

Data quality checks for news datasets.

### class `DataValidator(text_col: 'str' = 'text', label_col: 'Optional[str]' = 'category', min_words: 'int' = 20, max_imbalance: 'float' = 5.0)`
Checks missing values, duplicates, text length, label balance and encoding problems.

* `clean(self, df: 'pd.DataFrame') -> 'pd.DataFrame'`: Drop empty, duplicate and too short rows; fix the £ encoding artifact.
* `validate(self, df: 'pd.DataFrame') -> 'ValidationReport'`

### class `ValidationReport(n_rows: 'int', issues: 'Dict[str, int]' = <factory>, warnings: 'List[str]' = <factory>, category_counts: 'Dict[str, int]' = <factory>, length_stats: 'Dict[str, float]' = <factory>) -> None`
Result of ``DataValidator.validate``.

* property `passed`
* `summary(self) -> 'str'`

## `src.analysis.classifier`
*File:* `src/analysis/classifier.py`

Enhanced news classification with confidence scoring, multi-label output and explanations.

### class `AdvancedNewsClassifier(preprocessor: 'Optional[TextPreprocessor]' = None, max_features: 'int' = 15000, ngram_range=(1, 2), confidence_threshold: 'float' = 0.6, multilabel_threshold: 'float' = 0.25, random_state: 'int' = 42)`
Ensemble news classifier with confidence, alternatives and explanations.

* `evaluate(self, texts: 'Sequence[str]', labels: 'Sequence[str]') -> 'Dict'`: Accuracy, macro F1, per class report, confusion matrix and calibration error.
* `explain_prediction(self, article_text: 'str', n_terms: 'int' = 8, n_similar: 'int' = 3) -> 'Dict'`: Terms that drove the decision (coefficient x TF-IDF weight) and similar training articles.
* `load(path) -> "'AdvancedNewsClassifier'"`
* `member_scores(self, texts: 'Sequence[str]', labels: 'Sequence[str]') -> 'Dict[str, float]'`: Accuracy of each ensemble member, to show what the ensemble adds.
* `predict(self, texts: 'Sequence[str]') -> 'np.ndarray'`
* `predict_proba(self, texts: 'Sequence[str]') -> 'np.ndarray'`
* `predict_with_confidence(self, article_text: 'str') -> 'Dict'`: Primary category, confidence, alternatives, secondary labels and a review flag.
* `save(self, path) -> 'None'`
* `train(self, texts: 'Sequence[str]', labels: 'Sequence[str]', processed: 'Optional[Sequence[str]]' = None)`: Fit TF-IDF and the ensemble. ``processed`` can pass pre-tokenized text to save time.

## `src.analysis.sentiment_analyzer`
*File:* `src/analysis/sentiment_analyzer.py`

Advanced sentiment analysis with emotions, aspects, temporal tracking and anomaly detection.

### class `SentimentAnalyzer(pos_threshold: 'float' = 0.05, neg_threshold: 'float' = -0.05, use_transformer: 'bool' = False, transformer_model: 'Optional[str]' = None)`
Multi dimensional sentiment analysis for news text.

* `analyze_sentiment(self, article_text: 'str', category: 'Optional[str]' = None, aspects: 'Optional[Dict[str, List[str]]]' = None) -> 'Dict'`: Overall label, score, confidence, emotions, subjectivity, aspects and key phrases.
* `aspect_sentiment(self, sentences: 'List[str]', aspects: 'Dict[str, List[str]]') -> 'Dict[str, Dict]'`: Average sentiment of the sentences that mention each aspect (or entity).
* `detect_sentiment_anomalies(timeline: 'pd.DataFrame', value_col: 'str' = 'mean_sentiment', window: 'int' = 4, z_threshold: 'float' = 2.0, group_col: 'Optional[str]' = None) -> 'pd.DataFrame'`: Flag periods whose sentiment departs from the rolling baseline by more than z_threshold SDs.
* `emotions(self, text: 'str', category: 'Optional[str]' = None) -> 'Dict[str, float]'`: Emotion words per 1,000 words, with the sports vocabulary correction.
* `label(self, score: 'float') -> 'str'`
* `score_many(self, texts: 'Iterable[str]') -> 'pd.DataFrame'`: Fast article level scores for a collection (sentence mean VADER).
* `track_sentiment_over_time(self, df: 'pd.DataFrame', date_col: 'str' = 'date', text_col: 'str' = 'text', group_col: 'Optional[str]' = None, freq: 'str' = 'QE') -> 'pd.DataFrame'`: Mean sentiment, share positive/negative and article count per period (and group).

## `src.analysis.ner_extractor`
*File:* `src/analysis/ner_extractor.py`

Named entity recognition, relationship extraction and knowledge graph construction.

### class `EntityRelationshipMapper(spacy_model: 'str' = 'en_core_web_sm', nlp=None)`
spaCy based entity, role and relationship extraction with a knowledge graph.

* `build_knowledge_graph(self, articles: 'Iterable', article_ids: 'Optional[Iterable]' = None, min_cooccurrence: 'int' = 1, batch_size: 'int' = 32) -> 'nx.Graph'`: Add entities and relations from many articles to the graph (nlp.pipe for speed).
* `extract_entities(self, article_text, types: 'Optional[set]' = None) -> 'List[Dict]'`: Entities with label, description, normalized form and (for people) role/title.
* `extract_relationships(self, article_text) -> 'List[Dict]'`: (subject, relation, object) triples where both ends are named entities.
* `find_entity_connections(self, entity1: 'str', entity2: 'str', max_paths: 'int' = 3) -> 'Dict'`: Direct relation, shared articles and shortest paths between two entities.
* `key_entities(self, n: 'int' = 15, label: 'Optional[str]' = None) -> 'pd.DataFrame'`: Most central entities (degree centrality weighted by mentions).
* `subgraph(self, top_n: 'int' = 30, min_weight: 'int' = 3) -> 'nx.Graph'`: Top entities and their strong links, for plotting.

### `normalize_entity(text: 'str') -> 'str'`


## `src.analysis.topic_modeler`
*File:* `src/analysis/topic_modeler.py`

Topic modeling (LDA and NMF) for content discovery and trend analysis.

### class `TopicModeler(n_topics: 'int' = 10, method: 'str' = 'lda', max_features: 'int' = 5000, random_state: 'int' = 42)`
LDA / NMF topic model with evaluation, evolution tracking and visualization.

* `all_topic_words(self, n_words: 'int' = 10) -> 'List[List[str]]'`
* `cluster_articles(self, n_clusters: 'Optional[int]' = None) -> 'np.ndarray'`: Group articles by their topic distributions (KMeans on the doc-topic matrix).
* `coherence(self, n_words: 'int' = 10) -> 'List[float]'`
* `detect_topic_spikes(self, evolution: 'pd.DataFrame', z: 'float' = 2.0) -> 'pd.DataFrame'`: Periods where a topic's share jumps z standard deviations above its own mean (event spikes).
* `evaluate(self, n_words: 'int' = 10) -> 'Dict[str, float]'`
* `fit_transform(self, processed_documents: 'Sequence[str]') -> 'np.ndarray'`: Train on preprocessed (lemmatized, stopword free) documents; returns doc-topic matrix.
* `get_article_topics(self, processed_text: 'str', top_k: 'int' = 3) -> 'List[Dict]'`
* `get_topic_words(self, topic_id: 'int', n_words: 'int' = 10) -> 'List[str]'`
* `intertopic_map(self)`: 2D map of topics (MDS on topic similarity), bubble size = prevalence, like pyLDAvis.
* `label_topic(self, topic_id: 'int') -> 'str'`
* `pyldavis(self, path: 'str') -> 'Optional[str]'`: Save a pyLDAvis HTML page for LDA models if pyLDAvis is installed.
* `select_n_topics(processed_documents: 'Sequence[str]', candidates=(5, 8, 10, 12, 15), method: 'str' = 'lda', **kw) -> 'pd.DataFrame'`: Fit one model per topic count and report coherence and diversity.
* `stability(self, processed_documents: 'Sequence[str]', seeds=(1, 2, 3), n_words: 'int' = 10) -> 'float'`: Mean best-match Jaccard overlap of top words between this model and re-fits with other seeds.
* `topic_evolution(self, dates: 'Sequence', freq: 'str' = 'YE', doc_topics: 'Optional[np.ndarray]' = None) -> 'pd.DataFrame'`: Average topic share per period (rows = periods, columns = topic labels).
* `topic_similarity(self) -> 'pd.DataFrame'`: Cosine similarity between topics' word distributions (cross-topic relationships).
* `topic_table(self, n_words: 'int' = 10) -> 'pd.DataFrame'`
* `transform(self, processed_documents: 'Sequence[str]') -> 'np.ndarray'`
* `trending_topics(evolution: 'pd.DataFrame', top_n: 'int' = 3) -> 'Dict[str, List]'`: Emerging and declining topics from the linear trend of each topic's share.
* `visualize_topics(self, n_words: 'int' = 8)`: Interactive bar chart grid of top words per topic (Plotly figure).

## `src.language_models.summarizer`
*File:* `src/language_models/summarizer.py`

Intelligent summarization: extractive (TextRank, lead), abstractive (DistilBART) and multi-document.

### class `IntelligentSummarizer(model_name: 'str' = 'sshleifer/distilbart-cnn-12-6', use_transformers: 'bool' = True)`
Extractive, abstractive and multi-document summarization with quality checks.

* `abstractive(self, text: 'str', summary_type: 'str' = 'balanced') -> 'Optional[str]'`
* `assess_summary_quality(original_text: 'str', summary: 'str', reference: 'Optional[str]' = None) -> 'Dict'`: Compression, coverage of capitalised names and numbers, unsupported numbers, readability, ROUGE.
* `lead(text: 'str', n_sentences: 'int' = 3) -> 'str'`: Lead baseline: the first n sentences (strong baseline for news).
* `summarize_article(self, article_text: 'str', summary_type: 'str' = 'balanced', method: 'str' = 'auto') -> 'Dict'`: Summary of one article. method: auto | abstractive | textrank | lead.
* `summarize_multiple_articles(self, articles: 'Sequence[str]', n_sentences: 'int' = 5, focus_topic: 'Optional[str]' = None, diversity: 'float' = 0.7) -> 'Dict'`: Unified summary of several articles with Maximal Marginal Relevance (relevant but not redundant).
* `textrank(text: 'str', n_sentences: 'int' = 3) -> 'str'`: Graph based extractive summary: PageRank over a sentence similarity graph, kept in original order.

## `src.language_models.generator`
*File:* `src/language_models/generator.py`

Content generation and enhancement.

### class `ContentEnhancer(corpus: 'pd.DataFrame', entity_mapper=None, search_engine=None, sentiment=None, text_col: 'str' = 'text')`
Corpus grounded enhancement, insight generation, gap detection and fact cross-referencing.

* `cross_reference_facts(self, article_text: 'str', max_claims: 'int' = 5) -> 'List[Dict]'`: Compare numeric claims in an article with the corpus: does any other article state the same figure?
* `detect_information_gaps(self, articles: 'pd.DataFrame', topic: 'str') -> 'Dict'`: Signals of thin or one-sided coverage of a topic: missing numbers, quotes, viewpoints, sources.
* `enhance_article(self, article_text: 'str', top_entities: 'int' = 4) -> 'Dict'`: Background on key entities from earlier coverage, related articles and statistical context.
* `generate_insights(self, articles: 'pd.DataFrame', top_n: 'int' = 5) -> 'List[str]'`: Plain language findings about a set of articles.

### class `ContentGenerator(model_name: 'str' = 'google/flan-t5-base', use_transformers: 'bool' = True)`
Headline and answer generation with an optional FLAN-T5 backend.

* `answer_question(self, question: 'str', context: 'str') -> 'str'`: Answer from the given context only (grounded question answering).
* `generate_headlines(self, article_text: 'str') -> 'Dict[str, str]'`: Informative, engaging, SEO and social media headline variants.

## `src.language_models.embeddings`
*File:* `src/language_models/embeddings.py`

Semantic embeddings, semantic search, clustering and query expansion.

### class `EmbeddingModel(model_name: 'str' = 'sentence-transformers/all-MiniLM-L6-v2', use_transformers: 'bool' = True, lsa_dims: 'int' = 256)`
Sentence embeddings with an automatic LSA fallback.

* `encode(self, texts: 'Sequence[str]', batch_size: 'int' = 32) -> 'np.ndarray'`
* `fit(self, corpus: 'Sequence[str]') -> "'EmbeddingModel'"`: Only needed for the LSA fallback (learns the vocabulary and latent space).

### class `SemanticSearchEngine(embedder: 'Optional[EmbeddingModel]' = None)`
Embedding index over an article collection.

* `cluster_similar_content(self, n_clusters: 'int' = 8, method: 'str' = 'kmeans') -> 'np.ndarray'`
* `encode_documents(self, articles: 'pd.DataFrame', text_col: 'str' = 'text') -> 'np.ndarray'`: Index a DataFrame of articles (title + first 1,500 characters are embedded).
* `expand_query(self, query: 'str', n_terms: 'int' = 5) -> 'Dict'`: Add related terms: WordNet synonyms plus words from the top matching articles (pseudo relevance feedback).
* `find_near_duplicates(self, threshold: 'float' = 0.92) -> 'List[tuple]'`: Pairs of articles whose embeddings are nearly identical (re-published stories).
* `find_similar_articles(self, query_article: 'str', top_k: 'int' = 5, exclude_self: 'bool' = True) -> 'pd.DataFrame'`
* `semantic_search(self, query_text: 'str', top_k: 'int' = 5, filters: 'Optional[Dict]' = None, expand: 'bool' = False) -> 'pd.DataFrame'`: Rank indexed articles by cosine similarity to a natural language query.

## `src.multilingual.language_detector`
*File:* `src/multilingual/language_detector.py`

Language identification with confidence scores.

### class `LanguageDetector(min_confidence: 'float' = 0.6, seed: 'int' = 0)`
Detect the language of a text, a sentence, or each sentence of a mixed text.

* `detect_language(self, text: 'str') -> 'Dict'`: Best language with confidence, alternatives and a reliability flag.
* `detect_mixed(self, text: 'str') -> 'Dict'`: Per-sentence languages for code-switched text, plus each language's share.
* `profile_scores(text: 'str') -> 'Dict[str, float]'`: Share of each language's stopwords among the text's tokens, normalised to sum to 1.

## `src.multilingual.translator`
*File:* `src/multilingual/translator.py`

Machine translation with quality assessment.

### class `Translator(model_template: 'str' = 'Helsinki-NLP/opus-mt-{src}-{tgt}', use_transformers: 'bool' = True, embedder=None)`
MarianMT translation with caching and round trip quality scores.

* `assess_quality(self, original: 'str', source_language: 'str', target_language: 'str' = 'en', translation: 'Optional[str]' = None) -> 'Dict'`: Round trip quality: translate back and compare with the original (chrF 0-100, cosine 0-1).
* `available(self, src: 'str', tgt: 'str' = 'en') -> 'bool'`
* `translate_many(self, texts: 'List[str]', langs: 'List[str]', target_language: 'str' = 'en') -> 'List[Dict]'`
* `translate_text(self, text: 'str', source_language: 'str', target_language: 'str' = 'en', max_sentences: 'int' = 40) -> 'Dict'`: Translate text; returns translation, model, sentence count and success flag.

## `src.multilingual.cross_lingual_analyzer`
*File:* `src/multilingual/cross_lingual_analyzer.py`

Cross-lingual analysis and cultural context.

### class `CrossLingualAnalyzer(entity_mapper=None, sentiment=None, multilingual_embedder=None)`
Compare coverage across language editions.

* `coverage_summary(self, df: 'pd.DataFrame', lang_col: 'str' = 'language', text_col: 'str' = 'text') -> 'pd.DataFrame'`: Depth of coverage per language: articles, average length, average summary length.
* `distinctive_terms(df: 'pd.DataFrame', text_col: 'str' = 'text_en', lang_col: 'str' = 'language', n: 'int' = 8) -> 'Dict[str, List[str]]'`: Most distinctive translated terms per language edition (what each audience reads about).
* `extract_cultural_context(text: 'str', source_language: 'str') -> 'Dict'`: Cultural markers in the ORIGINAL text: currencies, honorifics, local date formats, festivals, regions.
* `match_stories_across_languages(self, df: 'pd.DataFrame', text_col: 'str' = 'text', lang_col: 'str' = 'language', threshold: 'float' = 0.6, top: 'int' = 10) -> 'pd.DataFrame'`: Pairs of articles in different languages that cover the same story (multilingual embeddings).
* `regional_focus(self, df: 'pd.DataFrame', text_col: 'str' = 'text_en', lang_col: 'str' = 'language') -> 'pd.DataFrame'`: Share of place mentions per world region, by language edition (from translated text).
* `tone_by_language(self, df: 'pd.DataFrame', text_col: 'str' = 'text_en', lang_col: 'str' = 'language') -> 'pd.DataFrame'`

### `region_for(name: 'str') -> 'Optional[str]'`


## `src.conversation.intent_classifier`
*File:* `src/conversation/intent_classifier.py`

Intent classification for NewsBot queries.

### class `IntentClassifier(min_confidence: 'float' = 0.35)`
ML intent model with rule overrides and a confidence score.

* `classify_intent(self, user_query: 'str') -> 'Dict'`
* `train(self, queries=None, intents=None) -> "'IntentClassifier'"`

### `build_training_data(per_template: 'int' = 6, seed: 'int' = 0) -> 'Tuple[List[str], List[str]]'`
Expand templates with random slot values into (queries, intents).

## `src.conversation.query_processor`
*File:* `src/conversation/query_processor.py`

Natural language query processing with slot extraction and conversation context.

### class `ConversationContext(history: 'List[Dict]' = <factory>, last_slots: 'Dict' = <factory>, last_intent: 'Optional[str]' = None, last_results: 'Optional[object]' = None, max_history: 'int' = 20) -> None`
State kept across turns: history, last parameters and last results.

* `add(self, query: 'str', intent: 'str', slots: 'Dict', response: 'str')`

### class `QueryProcessor(newsbot=None, intent_classifier: 'Optional[IntentClassifier]' = None, reference_date: 'Optional[datetime]' = None, known_entities: 'Optional[List[str]]' = None)`
Understands queries and dispatches them to NewsBot capabilities.

* `extract_query_entities(self, user_query: 'str') -> 'Dict'`
* `handle_follow_up(self, follow_up_query: 'str') -> 'Dict'`: Explicit follow-up entry point (process_query detects follow-ups automatically too).
* `process_query(self, user_query: 'str') -> 'List[Dict]'`: Handle a (possibly multi-part) query; returns one result per part.
* `reset(self)`

## `src.conversation.response_generator`
*File:* `src/conversation/response_generator.py`

Turn structured query results into helpful, conversational answers.

### class `ResponseGenerator()`
Template based natural language responses for every intent.

* `generate_response(self, result: 'Dict') -> 'str'`

## `src.utils.evaluation`
*File:* `src/utils/evaluation.py`

Evaluation utilities: calibration, ROUGE, topic coherence and diversity, chrF, intent accuracy.

### `chrf(reference: 'str', candidate: 'str', n: 'int' = 6, beta: 'float' = 2.0) -> 'float'`
Character n-gram F-score (chrF), a standard translation quality metric (0 to 100).

### `expected_calibration_error(confidences: 'Sequence[float]', correct: 'Sequence[bool]', n_bins: 'int' = 10) -> 'float'`
ECE: average gap between confidence and accuracy across confidence bins (0 = perfectly calibrated).

### `flesch_reading_ease(text: 'str') -> 'float'`
Flesch reading ease with a vowel group syllable heuristic (higher = easier).

### `intent_accuracy(true: 'Sequence[str]', pred: 'Sequence[str]') -> 'float'`


### `reliability_table(confidences, correct, n_bins: 'int' = 10)`
Per bin mean confidence and accuracy (for reliability diagrams).

### `rouge_scores(reference: 'str', candidate: 'str') -> 'Dict[str, float]'`
ROUGE-1, ROUGE-2 and ROUGE-L F1 (no stemming), implemented without extra dependencies.

### `topic_coherence_npmi(topic_words: 'List[List[str]]', documents: 'Iterable[Iterable[str]]') -> 'List[float]'`
NPMI coherence per topic from document co-occurrence (range -1 to 1, higher is better).

### `topic_diversity(topic_words: 'List[List[str]]') -> 'float'`
Share of unique words across all topics' top words (1 = no overlap).

## `src.utils.visualization`
*File:* `src/utils/visualization.py`

Plotting helpers (Matplotlib for static figures, Plotly for interactive ones).

### `plot_bar(series: 'pd.Series', title: 'str', xlabel: 'str' = '', color: 'str' = '#4C72B0', ax=None, horizontal: 'bool' = True)`


### `plot_confusion_matrix(cm, labels: 'Sequence[str]', title: 'str' = 'Confusion matrix', ax=None)`


### `plot_entity_network(graph, title: 'str' = 'Entity knowledge graph', seed: 'int' = 42, ax=None)`


### `plot_reliability(table: 'pd.DataFrame', ax=None, title: 'str' = 'Confidence calibration')`
Reliability diagram: points on the diagonal mean confidence matches accuracy.

### `plot_sentiment_timeline(timeline: 'pd.DataFrame', date_col: 'str' = 'date', group_col: 'Optional[str]' = None, anomalies: 'Optional[pd.DataFrame]' = None, title: 'str' = 'Sentiment over time')`


### `plot_topic_evolution(evolution: 'pd.DataFrame', title: 'str' = 'Topic share over time')`


### `wordcloud_grid(term_weights: 'Dict[str, Dict[str, float]]', cols: 'int' = 3, title: 'str' = '')`


## `src.utils.export`
*File:* `src/utils/export.py`

Report generation: Markdown / HTML insight reports and CSV / JSON exports.

### class `ReportExporter(out_dir='data/results')`
Write analysis results to data/results in several formats.

* `article_report_markdown(analysis: 'Dict') -> 'str'`: Readable Markdown report for one analyzed article.
* `save_html(self, markdown_text: 'str', name: 'str', title: 'str' = 'NewsBot 2.0 report') -> 'Path'`: Minimal HTML wrapper so a report opens in any browser (no extra packages).
* `save_markdown(self, text: 'str', name: 'str') -> 'Path'`
* `to_csv(self, df: 'pd.DataFrame', name: 'str') -> 'Path'`
* `to_json(self, obj, name: 'str') -> 'Path'`

## `src.utils.helpers`
*File:* `src/utils/helpers.py`

Shared helper functions: logging, NLTK/spaCy resource loading, optional imports.

### class `Seq2SeqModel(model_name: 'str')`
Thin wrapper around a Hugging Face encoder-decoder model (BART, T5, MarianMT).

Uses AutoTokenizer + AutoModelForSeq2SeqLM + generate() directly, which works across
transformers versions (task pipelines were reorganised in transformers 5).

* `generate(self, texts, max_new_tokens: 'int' = 128, min_new_tokens: 'int' = 0, num_beams: 'int' = 4, max_input_tokens: 'int' = 1024, batch_size: 'int' = 8, **kwargs)`

### `device_index() -> 'int'`
Return 0 if a CUDA GPU is available (for transformers pipelines), else -1.

### `get_logger(name: 'str', level: 'str' = 'INFO') -> 'logging.Logger'`
Return a module logger with a consistent format.

### `optional_import(module: 'str')`
Import a module if it is installed, otherwise return None (never raises).

### `safe_call(fn, *args, default=None, label: 'Optional[str]' = None, **kwargs)`
Run fn and return default instead of raising; failures are logged, not hidden.

### `truncate(text: 'str', n: 'int' = 200) -> 'str'`
Shorten text for display.
