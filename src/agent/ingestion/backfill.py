"""Fill missing SQLite passage vectors using the configured local model."""

from __future__ import annotations

import json
import time
from contextlib import closing
from pathlib import Path

from agent.config import Settings, get_settings
from agent.retrieval.embeddings import create_embeddings, selected_backend
from agent.storage.catalog import Catalog


def backfill(settings: Settings) -> tuple[int, int]:
    """Embed identical texts once, updating only rows that still need vectors."""
    if settings.storage_backend != "sqlite" or selected_backend(settings) != "local":
        raise ValueError("Backfill requires SQLite and EMBEDDING_BACKEND=local")
    path = Path(settings.data_dir) / "catalog.sqlite3"
    if not path.is_file():
        raise FileNotFoundError(path)
    catalog = Catalog(path)
    with closing(catalog.connect()) as db:
        pending: dict[str, list[int]] = {}
        for row in db.execute("SELECT id, text FROM chunks WHERE embedding IS NULL"):
            pending.setdefault(row["text"], []).append(row["id"])
        if not pending:
            return 0, 0
        # Don't hold a write transaction during model loading or inference.
        texts = sorted(pending, key=len)
        vectors = create_embeddings(texts, settings)
        if vectors is None or len(vectors) != len(texts):
            raise RuntimeError("Missing vectors for some passages")
        with db:
            for text, vector in zip(texts, vectors, strict=True):
                if not vector or len(vector) != len(vectors[0]) or not any(vector):
                    raise RuntimeError("Invalid vector. Rolling back the backfill.")
                encoded = json.dumps(vector, allow_nan=False, separators=(",", ":"))
                db.executemany(
                    "UPDATE chunks SET embedding=? WHERE id=? AND text=? AND embedding IS NULL",
                    [(encoded, chunk_id, text) for chunk_id in pending[text]],
                )
        return db.total_changes, len(texts)


if __name__ == "__main__":
    start = time.perf_counter()
    updated, distinct = backfill(get_settings())
    print(
        f"Embedded {distinct} unique passages, filled {updated} rows in "
        f"{time.perf_counter() - start:.2f}s."
    )
