# Scientific Verification Agent

The scientific verification agent turns uploaded documents into cited answers. Users can verify each claim and correct flagged statements while retaining an audit trail. See [BEGINNER_GUIDE.md](BEGINNER_GUIDE.md) for a detailed explanation of every project area and setting.

## What works now

- Upload a question and PDF, DOCX, HTML, TXT, Markdown, or image files to a session.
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

The example `.env` uses OpenRouter's OpenAI-compatible endpoint and separate Qwen models for drafting and verification. Since free model endpoints can be withdrawn, each request tries the configured Qwen model, the other Qwen model, and then OpenRouter's `openrouter/free` router. That last fallback can select a non-Qwen model that supports the required JSON output. Create an OpenRouter API key and put it in `LLM_API_KEY`; never put it in browser code or commit `.env`. OpenRouter's free model access is rate-limited (currently 50 requests per day and 20 per minute), and failed attempts count toward the daily cap. Your questions and evidence leave this computer and are sent through OpenRouter to its selected inference provider; review their data terms before using sensitive documents. For a local-only workflow, leave the chat settings empty; answer generation will remain unavailable until a model endpoint is configured.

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

Open [SATCI](http://127.0.0.1:8000), [Prometheus targets](http://127.0.0.1:9090/targets)
or [Garage and Redis](http://127.0.0.1:3000/d/agent-infrastructure/garage-and-redis).
Host process logs are in `data/logs/`. Run `.\stop.ps1` to stop the stack and
keep its data volumes. The worker gets up to 60 seconds to drain queued jobs.
If work remains, retry the stop command after it finishes.

## MLOps: metrics, dashboards, experiment tracking

The API exposes Prometheus metrics at `GET /metrics` (turn off with `METRICS_ENABLED=false`); the worker serves its own on `127.0.0.1:${WORKER_METRICS_PORT:-9101}`. Metrics cover request rate and latency, retrieval latency per route, cache hit ratio, LLM latency and errors per role/model, claim verdicts, answer supported-ratio, router reward, and ingestion job outcomes. Labels never contain questions, filenames, or session IDs.

Start MLflow, Prometheus, and Grafana (Docker Desktop must be running):

```powershell
uv sync --extra mlops
docker compose --profile mlops up -d mlflow prometheus grafana
```

- MLflow UI: http://127.0.0.1:5000. Log retrieval benchmarks with `uv run python -m agent.retrieval.benchmark --documents benchmarks/corpus --qrels benchmarks/qrels.jsonl --mlflow`. With `MLFLOW_LOG_ANSWERS=true`, every `/answer` is logged as a run with its models, route, verdict counts and supported/flag ratio, plus a `verification_report.md` artifact listing each claim, its verdict and the verifier's notes (evidence passages are not uploaded). Copy answers already in the audit log into MLflow, without any model calls, with `uv run python -m agent.mlops.backfill`.
- Prometheus: http://127.0.0.1:9090 (scrapes the API, worker, Garage, Redis exporter and itself).
- Grafana: http://127.0.0.1:3000 (login from `GRAFANA_ADMIN_USER`/`GRAFANA_ADMIN_PASSWORD`). Both "Agent overview" and "Garage and Redis" are provisioned automatically.

Tracking is best-effort: if MLflow is unreachable the answer or benchmark still completes.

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
- Answering requires `LLM_API_BASE`, `LLM_API_KEY` (if required by the provider), `LLM_MODEL`, and `VERIFICATION_MODEL`. Evidence is sent to the configured model service. Keep those settings unset if evidence must remain local.
- arXiv lookup contacts the public arXiv API only when the scholarly search route is called or `include_scholarly` is requested.

## Current limits

- OCR reads visible words, not chart meaning or plotted values; scanned-document OCR quality depends on the image and installed Tesseract language data.
- The Postgres vector query currently uses exact search without an approximate-nearest-neighbor index. It is suitable for a first deployment, not a large corpus.
- The schema is initialized in code; versioned migrations and a full data-deletion workflow are not yet implemented.
- The job queue has retry and pending-message recovery behavior, but the worker is a separate process that must be run. Parsing is still CPU-bound and should be load-tested for the target document sizes.
- The verifier is a second configured model call over a separate retrieval pass, not a scientific proof system. It can still make mistakes. Automatic surgical correction and cascade/dependency checks are not implemented.
- API authentication, per-user authorization, request quotas, and alerting rules still need to be added before exposing the service to untrusted users.

Run checks with `uv run pytest` and `uv run ruff check src tests`.
