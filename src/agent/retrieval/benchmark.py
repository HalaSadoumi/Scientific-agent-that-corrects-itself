"""Evaluate chunking and embedding choices against passage-level judgments."""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import sys
import tempfile
from pathlib import Path
from typing import Any
from uuid import uuid4

from agent.config import get_settings
from agent.ingestion.pipeline import (
    SUPPORTED_TYPES,
    chunk_pages_strategy,
    parse_file,
)
from agent.retrieval.classic import tfidf_search
from agent.retrieval.embeddings import embed_texts
from agent.retrieval.planning import plan_queries, rerank
from agent.storage.catalog import Catalog

STRATEGIES = ("fixed_char", "sentence", "paragraph")


def _load_qrels(path: Path) -> list[dict[str, Any]]:
    rows = [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    for row in rows:
        if not isinstance(row.get("query"), str) or not row["query"].strip():
            raise ValueError("Each judgments JSONL row needs a non-empty query")
        if not isinstance(row.get("relevant"), list) or not row["relevant"]:
            raise ValueError(f"Query needs at least one relevant passage: {row.get('query')}")
        for relevant in row["relevant"]:
            if not isinstance(relevant.get("document"), str) or not isinstance(
                relevant.get("contains"), str
            ):
                raise ValueError("Relevant passages need document and contains fields")
    return rows


def _vectors(texts: list[str], api_base: str, api_key: str, model: str) -> list[list[float]]:
    vectors: list[list[float]] = []
    for offset in range(0, len(texts), 128):
        vectors.extend(embed_texts(texts[offset : offset + 128], api_base, api_key, model))
    return vectors


def _hit_is_relevant(hit: dict[str, Any], relevant: dict[str, Any]) -> bool:
    if Path(hit["filename"]).name.casefold() != Path(relevant["document"]).name.casefold():
        return False
    if relevant.get("page") is not None and hit["page"] != relevant["page"]:
        return False
    return relevant["contains"].casefold() in hit["text"].casefold()


def _score_query(
    hits: list[dict[str, Any]], relevant: list[dict[str, Any]], k: int
) -> tuple[float, float, float]:
    top_hits = hits[:k]
    matched: set[int] = set()
    ranks: list[int] = []
    for rank, hit in enumerate(top_hits, start=1):
        for index, judgment in enumerate(relevant):
            if index not in matched and _hit_is_relevant(hit, judgment):
                matched.add(index)
                ranks.append(rank)
                break
    recall = len(matched) / len(relevant)
    mrr = 1 / min(ranks) if ranks else 0.0
    dcg = sum(1 / math.log2(rank + 1) for rank in ranks)
    ideal = sum(1 / math.log2(rank + 1) for rank in range(1, min(len(relevant), k) + 1))
    return recall, mrr, dcg / ideal if ideal else 0.0


def _run_configuration(
    documents: list[tuple[Path, Any]],
    judgments: list[dict[str, Any]],
    strategy: str,
    retriever: str,
    size: int,
    overlap: int,
    model: str | None,
    api_base: str | None,
    api_key: str,
    semantic_weight: float,
    k: int,
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="retrieval-benchmark-", dir=Path.cwd()) as directory:
        catalog = Catalog(Path(directory) / "catalog.sqlite3")
        session_id = uuid4()
        chunk_count = 0
        corpus_chunks: list[dict[str, Any]] = []
        for path, parsed in documents:
            chunks = chunk_pages_strategy(parsed.pages, size, overlap, strategy)
            vectors = (
                _vectors([chunk.text for chunk in chunks], api_base, api_key, model)
                if retriever == "bm25+embedding" and model and api_base and chunks
                else None
            )
            document_id = uuid4()
            chunk_rows = [
                {
                    "document_id": str(document_id),
                    "session_id": str(session_id),
                    "filename": path.name,
                    "sha256": "benchmark",
                    "storage_key": str(path),
                    "parser": parsed.parser,
                    "page": chunk.page,
                    "chunk_order": index,
                    "text": chunk.text,
                    "start_offset": chunk.start_offset,
                    "end_offset": chunk.end_offset,
                    "chunk_kind": chunk.kind,
                    "source_tier": "t0_user",
                    "embedding": vectors[index] if vectors else None,
                    "order": index,
                }
                for index, chunk in enumerate(chunks)
            ]
            corpus_chunks.extend(chunk_rows)
            catalog.add_document(
                {
                    "id": str(document_id),
                    "session_id": str(session_id),
                    "filename": path.name,
                    "mime_type": SUPPORTED_TYPES[path.suffix.lower()],
                    "sha256": "benchmark",
                    "storage_key": str(path),
                    "parser": parsed.parser,
                    "page_count": len(parsed.pages),
                    "created_at": "benchmark",
                    "source_tier": "t0_user",
                },
                chunk_rows,
            )
            chunk_count += len(chunks)

        recalls: list[float] = []
        mrrs: list[float] = []
        ndcgs: list[float] = []
        for judgment in judgments:
            query = judgment["query"]
            candidates: dict[tuple[str, int, int], dict[str, Any]] = {}
            for planned in plan_queries(query):
                candidate_limit = max(k * 5, 25)
                if retriever == "tfidf":
                    planned_hits = tfidf_search(planned, corpus_chunks, candidate_limit)
                else:
                    query_vector = (
                        _vectors([planned], api_base, api_key, model)[0]
                        if retriever == "bm25+embedding" and model and api_base
                        else None
                    )
                    planned_hits = catalog.search(
                        session_id,
                        planned,
                        candidate_limit,
                        query_embedding=query_vector,
                        semantic_weight=semantic_weight,
                    )
                for hit in planned_hits:
                    key = (str(hit["document_id"]), hit["page"], hit["chunk_order"])
                    if key not in candidates or hit["score"] > candidates[key]["score"]:
                        candidates[key] = hit
            hits = rerank(query, list(candidates.values()), k * 5)
            recall, mrr, ndcg = _score_query(hits, judgment["relevant"], k)
            recalls.append(recall)
            mrrs.append(mrr)
            ndcgs.append(ndcg)

        result = {
            "strategy": strategy,
            "retrieval_method": retriever,
            "chunk_size_chars": size,
            "overlap_chars": overlap,
            "embedding_model": model if retriever == "bm25+embedding" else "none",
            "documents": len(documents),
            "chunks": chunk_count,
            "queries": len(judgments),
            f"recall@{k}": round(sum(recalls) / len(recalls), 4),
            f"mrr@{k}": round(sum(mrrs) / len(mrrs), 4),
            f"ndcg@{k}": round(sum(ndcgs) / len(ndcgs), 4),
        }
        del catalog
        gc.collect()
        return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--documents", type=Path, required=True, help="Folder of source files")
    parser.add_argument(
        "--qrels", type=Path, required=True, help="Passage judgments in JSONL format"
    )
    parser.add_argument(
        "--size", type=int, default=1200, help="Chunk character target (default: 1200)"
    )
    parser.add_argument("--overlap", type=int, default=180, help="Chunk overlap (default: 180)")
    parser.add_argument("--k", type=int, default=5, help="Evaluation cutoff (default: 5)")
    parser.add_argument(
        "--retrievers",
        default="bm25,tfidf",
        help="Comma-separated local methods to compare: bm25,tfidf (default: both)",
    )
    parser.add_argument(
        "--models",
        help=(
            "Comma-separated embedding models; use 'none' for keyword-only. "
            "Defaults to the configured model or keyword-only."
        ),
    )
    parser.add_argument(
        "--mlflow",
        action="store_true",
        help="Also log each configuration as an MLflow run (needs MLFLOW_TRACKING_URI)",
    )
    args = parser.parse_args()
    settings = get_settings()
    files = sorted(
        path
        for path in args.documents.rglob("*")
        if path.is_file()
        and path.suffix.lower() in SUPPORTED_TYPES
        and path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"}
    )
    if not files:
        parser.error("No supported PDF, DOCX, HTML, TXT, or Markdown documents found")
    if args.k < 1 or args.size < 100 or args.overlap < 0 or args.overlap >= args.size:
        parser.error("Require k >= 1, size >= 100, and 0 <= overlap < size")
    api_base = settings.embedding_api_base
    api_key = settings.embedding_api_key or ""
    retrievers = [item.strip() for item in args.retrievers.split(",") if item.strip()]
    if not retrievers or any(item not in {"bm25", "tfidf"} for item in retrievers):
        parser.error("--retrievers accepts bm25 and/or tfidf")
    if args.models:
        requested = [item.strip() for item in args.models.split(",") if item.strip()]
        models = [None] if requested == ["none"] else requested
        if any(models) and not api_base:
            parser.error("Set EMBEDDING_API_BASE before requesting embedding models")
    else:
        models = [settings.embedding_model] if api_base else [None]
    parsed_documents = [
        (
            path,
            parse_file(
                path,
                path.name,
                args.size,
                args.overlap,
                ocr_enabled=settings.ocr_enabled,
                ocr_language=settings.ocr_language,
            ),
        )
        for path in files
    ]
    judgments = _load_qrels(args.qrels)
    configurations = [(retriever, None) for retriever in retrievers]
    if any(models):
        configurations.extend(("bm25+embedding", model) for model in models if model)
    rows = [
        _run_configuration(
            parsed_documents,
            judgments,
            strategy,
            retriever,
            args.size,
            args.overlap,
            model,
            api_base,
            api_key,
            settings.semantic_weight,
            args.k,
        )
        for strategy in STRATEGIES
        for retriever, model in configurations
    ]
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    if args.mlflow:
        from agent.mlops.tracking import log_run

        score_keys = (f"recall@{args.k}", f"mrr@{args.k}", f"ndcg@{args.k}")
        for row in rows:
            log_run(
                settings,
                run_name=f"{row['strategy']}-{row['retrieval_method']}",
                params={key: value for key, value in row.items() if key not in score_keys},
                metrics={
                    # MLflow metric names cannot contain '@'.
                    **{key.replace("@", "_at_"): float(row[key]) for key in score_keys},
                    "chunks": float(row["chunks"]),
                },
                tags={"kind": "retrieval_benchmark", "qrels": args.qrels.name},
            )


if __name__ == "__main__":
    main()
