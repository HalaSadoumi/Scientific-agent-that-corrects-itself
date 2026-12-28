"""Prometheus metrics for the API and ingestion worker.

All metrics live in the default registry. The API exposes them at ``GET /metrics``;
the worker, which is a separate process, serves them on ``WORKER_METRICS_PORT``.
Label values are kept low-cardinality (route templates, verdicts, model names),
never session IDs, questions, or filenames.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager

from prometheus_client import Counter, Gauge, Histogram

_LATENCY_BUCKETS = (0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 20, 40, 90)

HTTP_REQUESTS = Counter(
    "agent_http_requests_total",
    "HTTP requests handled by the API",
    ["method", "route", "status"],
)
HTTP_LATENCY = Histogram(
    "agent_http_request_seconds",
    "API request latency",
    ["method", "route"],
    buckets=_LATENCY_BUCKETS,
)

DOCUMENTS_INGESTED = Counter(
    "agent_documents_ingested_total",
    "Documents parsed and indexed",
    ["parser", "source_tier", "path"],
)
CHUNKS_INGESTED = Counter("agent_chunks_ingested_total", "Chunks written to the catalog")
INGESTION_JOBS = Counter(
    "agent_ingestion_jobs_total", "Background ingestion job outcomes", ["outcome"]
)

RETRIEVAL_LATENCY = Histogram(
    "agent_retrieval_seconds",
    "Retrieval latency by selected route",
    ["method"],
    buckets=_LATENCY_BUCKETS,
)
EXTERNAL_EVIDENCE = Counter(
    "agent_external_evidence_total", "External evidence items used, by trust tier", ["tier"]
)
ARTICLES = Counter("agent_articles_total", "Article jobs by outcome", ["outcome"])
ARTICLE_SENTENCES = Counter(
    "agent_article_sentences_total",
    "Article sentences kept or removed by the faithfulness check",
    ["outcome"],
)
RETRIEVAL_CACHE = Counter("agent_retrieval_cache_total", "Retrieval cache lookups", ["result"])

LLM_LATENCY = Histogram(
    "agent_llm_request_seconds",
    "Language-model call latency",
    ["role", "model"],
    buckets=_LATENCY_BUCKETS,
)
LLM_ERRORS = Counter("agent_llm_errors_total", "Failed language-model calls", ["role", "model"])

ANSWERS = Counter("agent_answers_total", "Verified answers produced", ["retrieval_method"])
CLAIM_VERDICTS = Counter(
    "agent_claim_verdicts_total", "Verifier verdicts per answer claim", ["verdict"]
)
ANSWER_SUPPORTED_RATIO = Histogram(
    "agent_answer_supported_ratio",
    "Share of an answer's claims the verifier marked supported",
    buckets=(0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 0.9, 1.0),
)
ROUTER_REWARD = Gauge(
    "agent_router_last_reward", "Most recent Q-learning reward per route action", ["action"]
)


@contextmanager
def timed(histogram: Histogram, **labels: str) -> Iterator[None]:
    """Observe the duration of a block, including blocks that raise."""
    start = time.perf_counter()
    try:
        yield
    finally:
        histogram.labels(**labels).observe(time.perf_counter() - start)
