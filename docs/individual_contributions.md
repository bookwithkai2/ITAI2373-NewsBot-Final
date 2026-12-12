# Individual Contributions

**Kristina Akpan** completed this final project as an individual submission. I was not assigned to a
group in ITAI 2373, so I was the only contributor to every part of NewsBot 2.0.

| Area | Work completed |
|:---|:---|
| Architecture and integration | Modular `src/` package, `NewsBot2System` orchestrator, configuration management, lazy model loading and per-step error handling |
| Data | Loaders and validation for BBC News, HuffPost (dated) and XL-Sum (multilingual), with offline fallbacks |
| Module A: content analysis | Calibrated ensemble classifier with confidence, multi-label output and explanations; sentiment with emotions, aspects, temporal tracking and anomaly detection; entity roles, relation extraction and knowledge graph; LDA/NMF topic modeling with coherence, evolution and spikes |
| Module B: language models | TextRank, DistilBART and multi-document summarization with ROUGE evaluation; FLAN-T5 headlines; semantic search, query expansion, clustering; corpus grounded enhancement, gap detection and figure cross-referencing |
| Module C: multilingual | Language detection with confidence and mixed-language handling; MarianMT translation with round trip quality scores; cross-lingual regional focus, tone, story matching and cultural markers |
| Module D: conversation | Intent classifier, slot extraction, context-aware follow-ups, multi-part questions and response generation |
| Testing and evaluation | 19 pytest tests, edge-case and performance tests, evaluation notebooks for every component |
| Documentation and reports | README, technical documentation, user guide, API reference, deployment guide, executive summary, technical report, presentation and reflective journal |

## AI assistance
As permitted by the course, I used an AI assistant (Claude, by Anthropic) as a coding and writing
aid while building and documenting this project. I reviewed the code, ran every notebook in Google
Colab, and checked the reported results against the notebook outputs.

## External resources
Open source libraries (scikit-learn, spaCy, NLTK, Hugging Face transformers and sentence-transformers,
networkx, Plotly) and public datasets (BBC News, HuffPost News Category, XL-Sum) are credited in the
README and technical documentation.
