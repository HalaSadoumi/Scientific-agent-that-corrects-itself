from types import SimpleNamespace

import pytest

from agent.retrieval.embeddings import create_embeddings
from agent.retrieval.graph import GraphServiceError, extract_entities, snapshot
from agent.retrieval.routing import choose_route


def test_router_chooses_graph_hybrid_for_relational_astronomy_question() -> None:
    route = choose_route(
        "How is NGC 123 related to Chandra observations?", embeddings=True, graph=True
    )
    assert route.method == "graph_hybrid"
    assert "links" in route.reason


def test_router_uses_keyword_fallback_without_optional_services() -> None:
    route = choose_route("stellar mass", embeddings=False, graph=False)
    assert route.method == "sqlite_fts5_bm25"
    assert "keyword" in route.reason


def test_entity_extraction_is_astronomy_specific_and_deduplicated() -> None:
    assert extract_entities("NGC 123 was observed by Chandra; NGC 123 is bright.") == [
        "NGC 123",
        "Chandra",
    ]


def test_embedding_backend_none_does_not_call_a_provider() -> None:
    settings = SimpleNamespace(embedding_backend="none")
    assert create_embeddings(["a passage"], settings) is None


def test_graph_rejects_a_template_uri_with_a_helpful_error() -> None:
    settings = SimpleNamespace(
        neo4j_uri="neo4j+s://YOUR_INSTANCE.databases.neo4j.io",
        neo4j_user="neo4j",
        neo4j_password="redacted-test-value",
    )
    with pytest.raises(GraphServiceError, match="template hostname"):
        snapshot(settings, "session-id")


def test_empty_graph_only_search_falls_back_to_passages(monkeypatch) -> None:
    from uuid import uuid4

    from agent.api import main
    from agent.retrieval.routing import Route

    passage = {"document_id": "d", "page": 1, "chunk_order": 0, "text": "stars", "score": 1.0}
    monkeypatch.setattr(main, "graph_search", lambda *args, **kwargs: [])
    monkeypatch.setattr(main, "_query_embedding", lambda query: None)
    monkeypatch.setattr(
        main,
        "_catalog",
        lambda: type("C", (), {"search": lambda self, *a, **k: [dict(passage)]})(),
    )
    hits = main._retrieve_uncached(uuid4(), "what are stars?", 3, Route("graph_only", "test"))
    assert [hit["text"] for hit in hits] == ["stars"]


def test_exoplanet_names_normalize_separators_without_inventing_a_host() -> None:
    assert extract_entities("TRAPPIST‑1b, TRAPPIST1 b, Trappist-1 b") == ["TRAPPIST-1 b"]
    assert extract_entities("TRAPPIST-1 hosts TRAPPIST-1 b and TRAPPIST-1h.") == [
        "TRAPPIST-1",
        "TRAPPIST-1 b",
        "TRAPPIST-1 h",
    ]
    assert extract_entities("LHS 3844b, WASP-43 b, Kepler-22b, TOI 123.01") == [
        "LHS 3844 b",
        "WASP-43 b",
        "Kepler-22 b",
        "TOI-123.01",
    ]


def test_graph_aliases_and_spectral_classes() -> None:
    text = (
        "The James Webb Space Telescope (JWST) used the Mid-Infrared Instrument "
        "(MIRI) F1500W and F1280W. Spitzer Space Telescope, HST, Hubble Space Telescope. "
        "CO₂ (carbon dioxide), O2, H₂O and N₂. M6-L0 dwarfs, M5 dwarfs, Messier 6."
    )
    assert extract_entities(text) == [
        "JWST",
        "MIRI",
        "F1500W",
        "F1280W",
        "Spitzer",
        "HST",
        "CO2",
        "O2",
        "H2O",
        "N2",
        "M6",
    ]
    assert extract_entities("CO2, M6–L0 dwarfs, M6 star, M123") == ["CO2"]
    assert extract_entities("M31 and Gaia DR3") == ["M31", "Gaia DR3"]


def test_rebuild_uses_only_stored_session_passages(tmp_path, monkeypatch) -> None:
    from uuid import uuid4

    from fastapi.testclient import TestClient

    from agent.api import main

    settings = main.get_settings().model_copy(
        update={
            "data_dir": str(tmp_path),
            "storage_backend": "sqlite",
            "object_storage_backend": "local",
            "embedding_backend": "none",
            "neo4j_uri": None,
        }
    )
    monkeypatch.setattr(main, "get_settings", lambda: settings)
    client = TestClient(main.app)
    sid = uuid4()
    path = f"/sessions/{sid}"
    doc = (
        client.post(path + "/inputs", files={"files": ("paper.txt", b"TRAPPIST-1 b with JWST.")})
        .raise_for_status()
        .json()["documents"][0]
    )
    client.post(
        f"/sessions/{uuid4()}/inputs", files={"files": ("other.txt", b"Other session.")}
    ).raise_for_status()
    endpoint = path + "/graph/rebuild"
    assert client.post(endpoint).status_code == 503
    captured = []
    monkeypatch.setattr(main, "graph_enabled", lambda settings: True)
    monkeypatch.setattr(main, "index_evidence_batch", lambda settings, rows: captured.extend(rows))
    monkeypatch.setattr(main, "graph_snapshot", lambda settings, session: {"enabled": True})
    assert client.post(f"/sessions/{uuid4()}/graph/rebuild").status_code == 404
    for _ in range(2):
        assert client.post(endpoint).raise_for_status().json()["enabled"]
    assert len(captured) == 2 and captured[0] == captured[1]
    assert captured[0]["id"] == f"{doc['id']}:1:0"
    assert captured[0]["session_id"] == str(sid)
    assert captured[0]["text"] == "TRAPPIST-1 b with JWST."
    assert client.get(path + "/snapshot").json()["document_count"] == 1


def test_local_graph_for_selected_papers():
    from agent.retrieval.graph import local_search, local_snapshot

    rows = [{"text": "LIGO observed GW150914."}, {"text": "JWST studied TRAPPIST-1 b."}]
    assert local_snapshot([])["entity_count"] == 0
    assert local_snapshot(rows)["relationship_count"] == 2
    assert [h["text"] for h in local_search(rows, "GW150914", 5)] == [rows[0]["text"]]
    assert not local_search(rows[1:], "GW150914", 5)
