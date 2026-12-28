# Scientific Verification Agent

The scientific verification agent turns uploaded documents into cited answers. Users can verify each claim and correct flagged statements while retaining an audit trail. See [BEGINNER_GUIDE.md](BEGINNER_GUIDE.md) for a detailed explanation of every project area and setting.

## Document library and chats

This is a single-user app. Keep the API on localhost because the library lists every upload and chat in the configured catalog.

- Open **Library** or **Choose papers** to preview and check papers. Uploading selects the new files together. **Clear all** lets you use only the checked external sources.
- **New chat** starts with no papers selected. **Conversation history** reopens earlier chats. Each browser remembers the last selection per chat.
- Each new answer saves its paper IDs and names for verification and correction. Renaming changes the display name. Removing hides a paper until you restore it under **Show removed papers**. Both actions preserve the original upload and saved answers.
- Evidence search, statistics and the graph use the current selection. If configured Neo4j is unreachable, the graph can show locally computed links from the same passages.

API clients can list papers and chats with GET `/library`. Send `document_ids` as a JSON array on a draft or answer request. For retrieval, snapshot, graph, graph search or rebuild, pass `?documents=id1,id2`. An empty array or `?documents=` selects no files. Omitting the field keeps the original session behavior for legacy clients.

## What works now

- Upload a question and PDF, DOCX, HTML, TXT, Markdown, or image files to the library.
- Extract and clean document text across supported formats, preserve PDF page numbers and scientific content, and use Tesseract OCR for images or textless PDF pages when Tesseract is installed.
- Search evidence with SQLite FTS5 BM25; optionally add semantic embeddings and hybrid rank fusion through an explicitly configured OpenAI-compatible endpoint.
- Select a free local AstroBERT astronomy embedding backend, keyword-only mode, or an external embeddings API. Local embeddings keep passage text on the computer.
- Open **Graph** to inspect objects, instruments, filters and molecules. Aliases such as JWST and James Webb Space Telescope share one node. Counts reflect distinct indexed passages, including references and overlapping chunks. An edge indicates a shared passage. Select a node to isolate its connections.
- Use **Rebuild graph** (`POST /sessions/{session_id}/graph/rebuild`) after changing recognition rules or enabling Neo4j. It refreshes the session's links from saved passages without uploading again or calling an LLM.
- Use a persistent Q-learning router to choose passage, graph, or combined retrieval; independently verified answer claims provide the learning signal. Neo4j remains optional.
- Plan focused query clauses, rerank by query coverage and caller-supplied source tier, and briefly cache session searches.
- Select SQLite/local files for development or Postgres/pgvector plus Garage S3-compatible object storage for a service-backed setup.
- Queue larger uploads through Redis Streams, run a worker with up to three attempts, and poll job status.
- Ask a question in Chat. The initial response is a prose draft with numbered citations. Select a number to read the source passage. Search arXiv is optional.
- Select **Verify claims** to separate compound statements into individual assertions. Each claim links back to its draft sentence. A different model checks the evidence and the strength of each conclusion. An overstatement is flagged for correction. Unverified means no independent decision was available. Uncertain means the evidence is ambiguous.
- Select a highlighted claim to see the evidence, verifier note and citation review. Each attached passage receives a separate assessment. For supported claims, the app automatically replaces unsuitable references with checked passages from independent retrieval. It checks numerical coverage and displays excerpts taken directly from the source. If no passage qualifies, the citation stays off the answer and the review explains the gap. The original draft retains its references.
- Select **Correct unsupported claims** when an answer contains unsupported or contradicted statements. The application independently checks replacements and rechecks downstream claims in dependency order. It omits unsupported repairs, keeps unaffected claims, and retains the previous version if independent checking fails. Use **Compare versions** to inspect the edits.

API details are available at `/docs` when the server is running.

For manual ingestion and retrieval checks, open `http://127.0.0.1:8000/`. The dashboard has Chat, History, Pipeline, Metrics, Graph, Evidence, and Policy views. It keeps a session ID in the browser, uploads files through the same API endpoint, and shows answer claims with citations and verifier verdicts. History shows the latest version of each answer and links to earlier versions. Regeneration starts a separate draft. Older records remain readable. Regenerate a legacy answer to use the new correction workflow.

## Local setup

Use Python 3.12 and `uv`. Copy `.env.example` to `.env`, adjust local ports or credentials as needed, then:

```powershell
uv sync
uv run uvicorn agent.api.main:app --app-dir src --reload
```

The simplest setup needs no containers: SQLite and local file storage are the defaults. Uploaded originals and the catalog are written beneath `data/`.
The project reads its `.env` and resolves relative data paths from the project directory, so restarting or launching from another working directory uses the same OCR settings and persistent catalog.

To enable the free local AstroBERT encoder and Neo4j support, install their optional packages:

```powershell
uv sync --extra astro-embeddings --extra graph
```

Set `EMBEDDING_BACKEND=local` to use AstroBERT for both document and query vectors. The first use downloads the model. Later runs load it from the local cache. Each process keeps its own model in memory after first use. CPU inference defaults to `LOCAL_EMBEDDING_THREADS=4` and `LOCAL_EMBEDDING_BATCH_SIZE=8`. Set `EMBEDDING_BACKEND=none` for keyword-only search, or choose `api` to send embeddings to a hosted provider.

For existing SQLite uploads, run `.\.venv\Scripts\python.exe -m agent.ingestion.backfill` in the project folder after enabling local embeddings. This command fills missing vectors across sessions and skips passages with existing vectors. It leaves original documents and answer records intact. Use the same embedding model for indexing and querying. Switching to a different model requires regenerating the old vectors. Restart the API and worker after changing the environment, then check **Metrics → Embedded** against **Chunks**.

For Neo4j, create a free AuraDB instance and set `NEO4J_URI`, `NEO4J_USER`, and `NEO4J_PASSWORD`. Graph storage is separate from the SQLite/Postgres catalog and activates only when the URI is configured.

The demo uses Groq Qwen 3.8 27B for drafting, claim decomposition and corrections. Google Gemini 3.1 Flash-Lite independently verifies each batch. If Gemini fails or omits a verdict, Groq GPT-OSS 120B checks outstanding claims. A negative verdict does not trigger fallback.

1. Create keys in [Groq Console](https://console.groq.com/keys) and [Google AI Studio](https://aistudio.google.com/apikey).
2. Put them in `GROQ_API_KEY` and `GEMINI_API_KEY` in the project's ignored `.env`. Keep them out of browser code and Git. Restart the API after editing settings.
3. Check `/capabilities` for configured models and key presence. Confirm actual use on the saved answer card and in Verification details. Free quotas can vary. A failed verification leaves the draft available for retry.

Groq receives questions and evidence. Gemini receives claims and evidence. Use public documents for the demo. Leave both keys blank to keep model calls disabled.

To use the service-backed setup, set `STORAGE_BACKEND=postgres` and `OBJECT_STORAGE_BACKEND=s3` in `.env`, then start services:

```powershell
docker compose up -d postgres redis garage
```

If a port is already in use, change the matching host port in `.env`. Start the API in one terminal and the worker in another:

```powershell
uv run uvicorn agent.api.main:app --app-dir src --reload
uv run python -m agent.ingestion.worker
```

Postgres initializes its tables and pgvector extension on first use. Garage creates the configured bucket on startup. The single-node Garage setup is for local development and has no data redundancy.

## Manual Windows startup

After `uv sync`, set `OBJECT_STORAGE_BACKEND=s3` for Garage uploads. Set a private
`GARAGE_METRICS_TOKEN` in `.env`. Compose supplies it to Garage and Prometheus.
From the project directory run `.\start.ps1` to start Docker Desktop, Garage,
Redis, the Redis exporter, Prometheus, Grafana, the API and the ingestion worker.
The scripts use the SQLite catalog by default. If you select PostgreSQL, start
that database separately.

Open [SATCI](http://127.0.0.1:8000), [Prometheus targets](http://127.0.0.1:19090/targets)
or [Garage and Redis](http://127.0.0.1:3000/d/agent-infrastructure/garage-and-redis).
Host process logs are in `data/logs/`. Run `.\stop.ps1` to stop the stack and
keep its data volumes. The worker gets up to 60 seconds to drain queued jobs.
If work remains, retry the stop command after it finishes.

## MLOps: metrics, dashboards, experiment tracking

The API exposes Prometheus metrics at `GET /metrics` (turn off with `METRICS_ENABLED=false`); the worker serves its own on `127.0.0.1:${WORKER_METRICS_PORT:-19101}`. Metrics cover request rate and latency, retrieval latency per route, cache hit ratio, LLM latency and errors per role/model, claim verdicts, answer supported-ratio, router reward, and ingestion job outcomes. Labels never contain questions, filenames, or session IDs.

Start MLflow, Prometheus, and Grafana (Docker Desktop must be running):

```powershell
uv sync --extra mlops
docker compose --profile mlops up -d mlflow prometheus grafana
```

- MLflow UI: http://127.0.0.1:5000. Log retrieval benchmarks with `uv run python -m agent.retrieval.benchmark --documents benchmarks/corpus --qrels benchmarks/qrels.jsonl --mlflow`. With `MLFLOW_LOG_ANSWERS=true`, every `/answer` is logged as a run with its models, route, verdict counts and supported/flag ratio, plus a `verification_report.md` artifact listing each claim, its verdict and the verifier's notes (evidence passages are not uploaded). Copy answers already in the audit log into MLflow, without any model calls, with `uv run python -m agent.mlops.backfill`.
- Prometheus: http://127.0.0.1:19090 (scrapes the API, worker, Garage, Redis exporter and itself).
- Grafana: http://127.0.0.1:3000 (login from `GRAFANA_ADMIN_USER`/`GRAFANA_ADMIN_PASSWORD`). Both "Agent overview" and "Garage and Redis" are provisioned automatically.

Tracking is best-effort: if MLflow is unreachable the answer or benchmark still completes.

## Evidence sources and trust tiers

Each question can draw on the session's documents (T0) plus any of three external tiers, chosen with the Scholarly / Reference / Web checkboxes in the chat (API: `"external_sources": ["scholarly", "reference", "web"]` on `/draft`):

| Tier | Source | Setup |
|---|---|---|
| T0 user | Uploaded documents | none |
| T1 scholarly | arXiv abstracts + OpenAlex published works | none (optional `OPENALEX_API_KEY`) |
| T2 reference | Wikipedia passages matching the question | none |
| T3 web | Local SearXNG search; the top `WEB_FETCH_PAGES` pages are fetched and reduced to their most relevant passage | `docker compose up -d searxng` (`start.ps1` starts it) |

When verifying, pick one of three methods next to Verify claims: **Classic (documents)** (uploaded documents only), **Web only** (a fresh web search per claim, documents ignored) or **Documents + Web** (the checker receives both for every claim and cites the most direct passage from each relevant tier). Each claim's details list all the evidence the checker read, grouped by tier, and a claim for which the web returned nothing is reported on the answer (API: `include_documents: false` for web only). API: `POST /answers/{id}/verify` with `{"mode": "same"}` (the answer's tiers, re-searched per claim), `{"mode": "classic"}` (uploaded documents only, as before external tiers existed) or `{"mode": "custom", "external_sources": ["web"]}` (documents plus any tiers, even ones the draft did not use). Corrections and their re-checks keep that choice. Both the drafting and the checking step search the chosen tiers independently, and every evidence item carries its tier so the models prefer higher-trust sources when they conflict. A failing source is reported on the answer card instead of failing the answer. Web page fetches refuse private, loopback and link-local addresses, and fetched text is treated as untrusted data. Questions sent to external tiers leave this computer (arXiv, OpenAlex, Wikipedia, and the search engines SearXNG queries).

## Verified articles (n8n automation)

`POST /articles` turns a topic into an article built only from independently verified claims, with numbered references. It runs as a background job: each question is drafted, verified (`verification`: `classic`, `external` or `both`), flagged claims are corrected, and only claims the checker marked **supported** reach the writer. Every article sentence must name the claims it restates, the verification model then checks each sentence against those claims, and any sentence that adds, changes or strengthens information is removed and listed in `removed_sentences`. References are numbered by first use from the evidence behind each claim (document and page, paper, Wikipedia or web page with its link).

This guarantees traceability (sentence → verified claim → cited source), not absolute truth: a source can still be wrong.

```json
POST /articles   (header X-API-Key: <AUTOMATION_API_KEY>)
{"topic": "Luminous blue variable stars",
 "questions": ["What are LBVs?", "Why do LBVs lose so much mass?"],
 "external_sources": ["scholarly", "reference", "web"],
 "verification": "both", "correct_flagged": true,
 "session_id": null, "callback_url": null}
```

`length` sets how much is researched, because an article can only be as long as its verified claims: `short` (the topic or one answer), `standard` (3 planned sub-questions, ~10 requests) or `report` (6 sub-questions with introduction and conclusion, ~25 requests and several minutes on the free tier). Without `questions`, the writer model plans the sub-questions from the topic. `instructions` sets tone and audience only.

Download a finished article with `GET /articles/{job_id}/download?format=pdf` (or `docx`, `md`, `html`); completed jobs list these links under `downloads`. In the interface, **Write article** on a checked answer asks for the length and style, shows progress, and offers PDF, Word, Markdown and HTML downloads.

The response has a `job_id`; poll `GET /articles/{job_id}` until `status` is `completed` (the result holds `markdown`, `sentences`, `references`, `stats` and `removed_sentences`) or `failed`. Give `session_id` to use a session's uploaded documents, and `callback_url` to receive the finished job by POST. Jobs run one at a time (free-tier rate limits) and are saved under `data/articles/`. A two-question article uses roughly 10 to 20 model requests.

**n8n:** `start.ps1` starts a local n8n at http://127.0.0.1:5678 with `AGENT_API_URL` and `AGENT_API_KEY` set. Import `ops/n8n/article-workflow.json` (or run `docker compose exec n8n n8n import:workflow --input=/workflows/article-workflow.json`), edit the topic in **Article request**, and run it: it starts the job, checks every 20 seconds, and ends with the verified article. Add a node after **Verified article** to publish it (Google Docs, WordPress, email, a file).

## Common API calls

Upload synchronously:

```powershell
$session = [guid]::NewGuid().ToString()
curl.exe -X POST "http://127.0.0.1:8000/sessions/$session/inputs" `
  -F "question=What does the paper say about stellar mass?" `
  -F "files=@paper.pdf"
```

Queue files for background processing instead:

```powershell
curl.exe -X POST "http://127.0.0.1:8000/sessions/$session/input-jobs" `
  -F "files=@paper.pdf"
```

The queued response returns a job ID. Poll `GET /sessions/{session_id}/input-jobs/{job_id}` until the status is `completed` or `failed`.

Search ingested passages with `GET /sessions/{session_id}/retrieve?q=stellar%20mass&limit=5`. Search public scholarly metadata with `GET /scholar/search?q=stellar%20mass`. For interactive review, use the following endpoints under `/sessions/{session_id}`.

| Request | Result |
| --- | --- |
| `POST /draft` with `{"question":"What is the measured mass?","include_scholarly":false}` | Saves a draft with sentence IDs, dependencies and citations |
| `POST /answers/{audit_id}/verify` using the draft ID | Returns the checked answer and its new audit ID |
| `POST /answers/{audit_id}/correct` using the checked ID | Returns the corrected answer, changes and rechecks |
| `GET /history` | Lists one entry per answer, including version references |
| `GET /audit/{audit_id}` | Reads the immutable snapshot for that session and version |

Verified segments store `origin_id`, `original_citations`, `citation_checks`, `citation_action`, `overstated` and the current `citations`. The verifier's evidence is kept separately in `verification_citations`. Passage checks and the factual verdict use the same independent model request. Splitting uses a separate model call for likely compound sentences. The verifier must differ from the models that wrote, split or corrected the claim. Semantic splitting and interpretation remain model judgments. The numerical check compares reported values literally and does not convert units.

Verification and correction read their input from the stored audit record. Repeating a completed transition returns its existing result. A correction without flagged claims returns HTTP 409. `POST /answer` still supports clients that want a draft and independent verification in a single call.

Uploads accept an optional multipart `source_tier` (`t0_user`, `t1_scholarly`, `t2_reference`, or `t3_web`; default `t0_user`). This label is caller-provided and is not independently verified. Chunks retain page-relative character offsets and a coarse content kind; DOCX and detectable PDF tables are indexed with row/cell separators. OCR can extract words from embedded PDF figure images when Tesseract is available, but does not interpret chart geometry or visual meaning.

## Optional integrations and data sharing

- OCR needs the Tesseract program and language data installed on the computer. It is separate from Python dependencies.
- Semantic retrieval requires `EMBEDDING_API_BASE` and, for authenticated providers, `EMBEDDING_API_KEY`. When enabled, uploaded text chunks and search queries are sent to that endpoint.
- Set the two direct API keys as described above. Keep them unset for local document ingestion and retrieval only.
- arXiv lookup contacts the public arXiv API only when the scholarly search route is called or `include_scholarly` is requested.

## Current limits

- OCR reads visible words, not chart meaning or plotted values; scanned-document OCR quality depends on the image and installed Tesseract language data.
- The Postgres vector query currently uses exact search without an approximate-nearest-neighbor index. It is suitable for a first deployment, not a large corpus.
- The schema is initialized in code; versioned migrations and a full data-deletion workflow are not yet implemented.
- The job queue has retry and pending-message recovery behavior, but the worker is a separate process that must be run. Parsing is still CPU-bound and should be load-tested for the target document sizes.
- The verifier is a second configured model call over a separate retrieval pass, not a scientific proof system. It can still make mistakes. Automatic surgical correction and cascade/dependency checks are not implemented.
- API authentication, per-user authorization, request quotas, and alerting rules still need to be added before exposing the service to untrusted users.

Run checks with `uv run pytest` and `uv run ruff check src tests`.
