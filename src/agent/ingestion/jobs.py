"""Shared synchronous job that turns one stored upload into searchable chunks."""

from __future__ import annotations

import hashlib
import logging
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID

from agent.config import get_settings
from agent.ingestion.pipeline import chunk_pages_with_metadata, parse_file
from agent.retrieval.embeddings import create_embeddings
from agent.retrieval.graph import GraphServiceError, graph_enabled, index_evidence_batch
from agent.storage.catalog import get_catalog
from agent.storage.objects import ObjectStore

logger = logging.getLogger(__name__)


def process_input_job(payload: dict[str, Any]) -> dict[str, Any]:
    settings = get_settings()
    contents = ObjectStore(
        backend=settings.object_storage_backend,
        data_dir=Path(settings.data_dir),
        endpoint=(
            settings.s3_endpoint
            if "://" in settings.s3_endpoint
            else f"http://{settings.s3_endpoint}"
        ),
        bucket=settings.s3_bucket,
        access_key=settings.s3_access_key,
        secret_key=settings.s3_secret_key,
        region=settings.s3_region,
    ).load(payload["storage_key"])
    if hashlib.sha256(contents).hexdigest() != payload["sha256"]:
        raise ValueError("Stored upload checksum did not match the submitted file")

    with tempfile.TemporaryDirectory(prefix="science-ingest-") as temporary_directory:
        path = Path(temporary_directory) / Path(payload["filename"]).name
        path.write_bytes(contents)
        parsed = parse_file(
            path,
            payload["filename"],
            settings.chunk_size_chars,
            settings.chunk_overlap_chars,
            settings.ocr_enabled,
            settings.ocr_language,
            getattr(settings, "tesseract_cmd", None),
        )
    pieces = chunk_pages_with_metadata(
        parsed.pages, settings.chunk_size_chars, settings.chunk_overlap_chars
    )
    vectors = create_embeddings([piece.text for piece in pieces], settings) if pieces else None
    document_id = UUID(payload["document_id"])
    session_id = UUID(payload["session_id"])
    document = {
        "id": str(document_id),
        "session_id": str(session_id),
        "filename": payload["filename"],
        "mime_type": payload["mime_type"],
        "sha256": payload["sha256"],
        "storage_key": payload["storage_key"],
        "parser": parsed.parser,
        "page_count": len(parsed.pages),
        "created_at": datetime.now(UTC).isoformat(),
        "source_tier": payload.get("source_tier", "t0_user"),
    }
    get_catalog(settings).add_document(
        document,
        [
            {
                "page": piece.page,
                "order": i,
                "text": piece.text,
                "start_offset": piece.start_offset,
                "end_offset": piece.end_offset,
                "kind": piece.kind,
                "embedding": vectors[i] if vectors else None,
            }
            for i, piece in enumerate(pieces)
        ],
    )
    if graph_enabled(settings):
        try:
            _index_graph(settings, payload, parsed.parser, pieces, document_id, session_id)
        except GraphServiceError:
            logger.warning(
                "Neo4j indexing failed; document kept without graph links", exc_info=True
            )
    return {
        "document_id": str(document_id),
        "parser": parsed.parser,
        "page_count": len(parsed.pages),
        "chunk_count": len(pieces),
        "text_extracted": any(page.text.strip() for page in parsed.pages),
        "ocr_status": parsed.ocr_status,
        "source_tier": payload.get("source_tier", "t0_user"),
    }


def _index_graph(
    settings: Any,
    payload: dict[str, Any],
    parser: str,
    pieces: Any,
    document_id: UUID,
    session_id: UUID,
) -> None:
    index_evidence_batch(
        settings,
        [
            {
                "id": f"{document_id}:{piece.page}:{index}",
                "session_id": str(session_id),
                "document_id": str(document_id),
                "filename": payload["filename"],
                "page": piece.page,
                "chunk_order": index,
                "text": piece.text,
                "sha256": payload["sha256"],
                "parser": parser,
                "source_tier": payload.get("source_tier", "t0_user"),
            }
            for index, piece in enumerate(pieces)
        ],
    )
