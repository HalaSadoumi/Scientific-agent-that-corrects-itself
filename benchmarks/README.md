# Retrieval benchmark

The evaluator compares three chunkers with the same source documents, character target, overlap, query plan, reranker, and relevance judgments:

- `fixed_char`: existing fixed-size character windows (the baseline).
- `sentence`: pack complete sentence units up to the character target; split oversized sentences as a fallback.
- `paragraph`: pack newline-delimited paragraphs up to the target; fall back to sentence splitting for oversized paragraphs.

By default, each chunker is evaluated with both local retrieval baselines: SQLite FTS5 BM25 and an in-memory TF-IDF cosine ranker. Neither sends data to a model service or consumes API tokens. If an embedding model is explicitly requested, the evaluator adds a BM25-plus-embedding row for each model.

It reports macro-average Recall@K, MRR@K, and nDCG@K. Relevance is defined by a judged filename, optional page, and a short exact text snippet. This makes the labels independent of chunk boundaries. Search results should be evaluated on a representative question set, not just the single starter example.

## Prepare judgments

Create a corpus folder, place the PDFs or text files to test in it, and create a JSONL judgment file with one query per line. Each relevant item must identify a source filename and an evidence phrase present in that source. The optional page number is the parser's 1-based page number.

```json
{"query":"Which methods are used to detect exoplanets?","relevant":[{"document":"exoplanet_detection_methods.pdf","page":1,"contains":"radial velocities, astrometry"}]}
```

The starter judgment above is for the arXiv PDF linked from the project guide. Confirm the text and page in the downloaded copy before treating it as a gold label. For a useful comparison, label 20–50 questions spanning different sections, terminology, equations, tables, and paraphrases. A passage counts as relevant only when its evidence is actually sufficient to answer the question.

This checkout also includes `qrels.jsonl`, a ready-to-run set of 10 passage judgments for `exoplanet_detection_methods.pdf` in `benchmarks/corpus`. The snippets and 1-based pages were checked against the downloaded PDF text. Add more questions and judgments there as the evaluation grows.

## Run keyword-only comparison

```powershell
uv run python -m agent.retrieval.benchmark `
  --documents benchmarks/corpus `
  --qrels benchmarks/qrels.jsonl `
  --size 1200 --overlap 180 --k 5
```

The output is CSV. Each row is one chunking/retrieval combination. Higher Recall@K, MRR@K, and nDCG@K are better; `chunks` is included to expose storage/fragmentation tradeoffs.

## Compare embedding models

Configure the `.env` file with an OpenAI-compatible embedding endpoint. For OpenAI, the settings are:

```dotenv
EMBEDDING_API_BASE=https://api.openai.com/v1
EMBEDDING_API_KEY=your_api_key
EMBEDDING_MODEL=text-embedding-3-small
SEMANTIC_WEIGHT=0.5
```

Then run the evaluator with the candidate models:

```powershell
uv run python -m agent.retrieval.benchmark `
  --documents benchmarks/corpus `
  --qrels benchmarks/qrels.jsonl `
  --models text-embedding-3-small,text-embedding-3-large
```

This sends every chunk and each planned query to the configured endpoint for every candidate model and chunk strategy. It can incur provider charges; use non-sensitive documents. No endpoint means the benchmark is keyword-only. Model providers must implement the OpenAI-compatible `/embeddings` request/response shape used by this project.

## Why Word2Vec is not in the default run

Word2Vec is a locally trained word-vector model, so it does not consume provider tokens. This project does not currently bundle a Word2Vec implementation or a pretrained astronomy model. Training on the single example review would not provide a representative astronomy vocabulary; a fair Word2Vec comparison needs a larger local corpus or a suitable pretrained vector file. BM25 and TF-IDF are the zero-cost lexical baselines available immediately.
