import json
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest

from agent.config import Settings
from agent.ingestion import backfill
from agent.retrieval import embeddings
from agent.storage.catalog import Catalog


def test_local_cpu_settings_are_forwarded(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []

    def encode(texts: list[str], model: str, *, threads: int, batch_size: int) -> list[list[float]]:
        calls.append((model, threads, batch_size))
        return [[0.5] for _ in texts]

    monkeypatch.setattr(embeddings, "embed_local", encode)
    settings = SimpleNamespace(embedding_backend="local")
    embeddings.create_embeddings(["a"], settings)
    settings.local_embedding_threads = 2
    settings.local_embedding_batch_size = 3
    embeddings.create_embeddings(["b"], settings)
    assert calls == [
        ("NeuML/astrobert-small-embeddings", 4, 8),
        ("NeuML/astrobert-small-embeddings", 2, 3),
    ]


def test_backfill_only_missing_rows_is_atomic_and_repeatable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = Settings(data_dir=str(tmp_path), storage_backend="sqlite", embedding_backend="local")
    catalog = Catalog(tmp_path / "catalog.sqlite3")
    for text in ("duplicate", "duplicate", "unrelated"):
        catalog.add_document(
            {
                "id": str(uuid4()),
                "session_id": str(uuid4()),
                "filename": "paper.txt",
                "mime_type": "text/plain",
                "sha256": "test",
                "storage_key": "x",
                "parser": "text",
                "page_count": 1,
                "created_at": "2026-01-01",
            },
            [
                {"page": 1, "order": 0, "text": text},
                {"page": 1, "order": 1, "text": "existing", "embedding": [1.0, 0.0]},
            ],
        )
    calls = []

    def encode(texts: list[str], config: Settings) -> list[list[float]]:
        calls.append(texts)
        return [[0.0, 1.0] if text == "duplicate" else [0.6, 0.8] for text in texts]

    monkeypatch.setattr(backfill, "create_embeddings", lambda *a: [[1.0, 0.0], [0.0, 0.0]])
    with pytest.raises(RuntimeError):
        backfill.backfill(settings)
    with catalog.connect() as db:
        assert db.execute("SELECT count(embedding) FROM chunks").fetchone()[0] == 3
    monkeypatch.setattr(backfill, "create_embeddings", encode)
    assert backfill.backfill(settings) == (3, 2)
    assert backfill.backfill(settings) == (0, 0)
    assert len(calls) == 1
    with catalog.connect() as db:
        for text, vec in db.execute("SELECT text, embedding FROM chunks"):
            assert (
                json.loads(vec)
                == {"duplicate": [0, 1], "unrelated": [0.6, 0.8], "existing": [1, 0]}[text]
            )
    with pytest.raises(ValueError):
        backfill.backfill(settings.model_copy(update={"embedding_backend": "api"}))
