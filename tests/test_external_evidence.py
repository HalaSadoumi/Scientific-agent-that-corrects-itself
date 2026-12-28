import json
from uuid import uuid4

from fastapi.testclient import TestClient

from agent.api import main
from agent.api.main import _requested_sources, app
from agent.retrieval import external
from agent.retrieval.scholar import ScholarServiceError


def test_best_passage_trims_unrelated_banner_and_needs_two_terms() -> None:
    text = (
        "Overnight maintenance: all users must reset their password.\n"
        "Cepheid variables pulsate with a period tied to luminosity.\n"
        "Comparing that luminosity with apparent brightness gives the distance.\n"
        "Subscribe to our newsletter."
    )
    passages = external.best_passages(text, "How do Cepheid variables give distance?")
    assert passages == [
        "Cepheid variables pulsate with a period tied to luminosity. "
        "Comparing that luminosity with apparent brightness gives the distance."
    ]
    assert external.best_passages("Only one users word here.", "Cepheid users distance") == []


def test_html_to_text_skips_scripts_and_navigation() -> None:
    text, title = external.html_to_text(
        "<html><head><title>Stars</title><script>steal()</script></head><body>"
        "<nav>Home | About</nav><p>Stars fuse hydrogen.</p><footer>(c) site</footer></body></html>"
    )
    assert title == "Stars"
    assert text == "Stars fuse hydrogen."


def test_private_and_loopback_hosts_are_refused() -> None:
    assert external._is_public_host("127.0.0.1") is False
    assert external._is_public_host("192.168.1.10") is False
    assert external._is_public_host("169.254.169.254") is False


def test_requested_sources_maps_legacy_flag_and_orders_tiers() -> None:
    assert _requested_sources(True, []) == ["scholarly"]
    assert _requested_sources(False, ["web", "reference"]) == ["reference", "web"]
    assert _requested_sources(True, ["scholarly", "web"]) == ["scholarly", "web"]


def test_search_web_fetches_page_passage_and_falls_back_to_snippet(monkeypatch) -> None:
    searx = {
        "results": [
            {"url": "https://example.org/a", "title": "A", "content": "snippet a"},
            {"url": "https://example.org/a", "title": "dup", "content": "duplicate"},
            {"url": "ftp://example.org/b", "title": "B", "content": "not http"},
            {"url": "https://example.org/c", "title": "C", "content": "Cepheid distance snippet"},
        ]
    }

    def fake_get(url, *, timeout=15, public_only=False, limit=0):
        if "/search?" in url:
            return json.dumps(searx).encode()
        if url.endswith("/a"):
            return b"<p>Cepheid variables reveal distance through their period.</p>"
        raise external.ExternalSourceError("blocked")

    monkeypatch.setattr(external, "_get", fake_get)
    monkeypatch.setattr(external, "_is_public_host", lambda host: True)
    items = external.search_web("Cepheid distance", 5, "http://searx.test", fetch_pages=3)
    assert [i["url"] for i in items] == ["https://example.org/a", "https://example.org/c"]
    assert items[0]["excerpt"] == "page passage"
    assert items[1]["excerpt"] == "search snippet"
    assert items[1]["text"] == "Cepheid distance snippet"
    assert {i["source_tier"] for i in items} == {"t3_web"}


def test_failing_services_become_warnings_not_errors(monkeypatch) -> None:
    def broken_arxiv(query, limit):
        raise ScholarServiceError("down")

    def broken(*args, **kwargs):
        raise external.ExternalSourceError("service down")

    monkeypatch.setattr(external, "search_arxiv", broken_arxiv)
    monkeypatch.setattr(external, "search_openalex", broken)
    monkeypatch.setattr(external, "search_wikipedia", broken)
    monkeypatch.setattr(external, "search_web", broken)
    external._cache.clear()
    settings = main.get_settings().model_copy(update={"external_cache_seconds": 0})
    items, warnings = external.gather_external("q", ["scholarly", "reference", "web"], settings)
    assert items == []
    assert len(warnings) == 4


def test_draft_uses_chosen_tiers_and_labels_evidence(tmp_path, monkeypatch) -> None:
    settings = main.get_settings().model_copy(
        update={
            "data_dir": str(tmp_path),
            "storage_backend": "sqlite",
            "neo4j_uri": None,
            "embedding_backend": "none",
            "object_storage_backend": "local",
            "llm_model": "writer",
            "verification_model": "checker",
            "llm_api_base": "http://local.test",
            "llm_api_key": "test",
            "mlflow_log_answers": False,
        }
    )
    monkeypatch.setattr(main, "get_settings", lambda: settings)
    requested = []

    def fake_gather(query, tiers, _settings, per_source=3):
        requested.append(list(tiers))
        return (
            [
                {
                    "id": "wiki:Star#1",
                    "title": "Star (Wikipedia)",
                    "url": "https://w/Star",
                    "text": "A star is a luminous plasma sphere.",
                    "source": "Wikipedia",
                    "source_tier": "t2_reference",
                },
            ],
            ["SearXNG web search failed"],
        )

    seen_evidence = []

    def fake_chat(**kwargs):
        payload = json.loads(kwargs["user"])
        seen_evidence.extend(payload["evidence"])
        return {
            "segments": [
                {
                    "text": "A star is a luminous plasma sphere.",
                    "citations": ["wiki:Star#1"],
                    "depends_on": [],
                }
            ]
        }

    monkeypatch.setattr(main, "gather_external", fake_gather)
    monkeypatch.setattr(main, "chat_json", fake_chat)
    response = TestClient(app).post(
        f"/sessions/{uuid4()}/draft",
        json={"question": "What is a star?", "external_sources": ["web", "reference"]},
    )
    assert response.status_code == 200, response.text
    data = response.json()
    assert requested == [["reference", "web"]]
    assert seen_evidence == [
        {
            "id": "wiki:Star#1",
            "tier": "t2_reference",
            "text": "Star (Wikipedia)\nA star is a luminous plasma sphere.",
        }
    ]
    assert data["sources"]["wiki:Star#1"]["source_tier"] == "t2_reference"
    assert data["external_sources"] == ["reference", "web"]
    assert data["evidence_warnings"] == ["SearXNG web search failed"]


def _content(mode):
    from agent.answers import AnswerContent

    return AnswerContent(
        stage="draft",
        question="What is a star?",
        external_sources=["web"],
        verification_mode=mode,
        segments=[],
        sources={},
        generation_model="writer",
    )


def test_saved_history_retains_uncited_evidence_and_rechecks(tmp_path, monkeypatch):
    settings = main.get_settings().model_copy(
        update={"data_dir": str(tmp_path), "storage_backend": "sqlite"}
    )
    monkeypatch.setattr(main, "get_settings", lambda: settings)
    session = uuid4()
    content = _content("custom")
    content.stage = "corrected"
    content.segments = [
        main.AnswerSegment(
            id="c1", text="Stars shine.", citations=["doc"], evidence_considered=["doc", "web"]
        )
    ]
    content.changes = [{"recheck": {"evidence_considered": ["extra"]}}]
    content.sources = {
        "doc": {"text": "Stars shine.", "source_tier": "t0_user"},
        "web": {"text": "Uncited.", "source_tier": "t3_web", "url": "https://example.org"},
        "extra": {"text": "Rechecked.", "source_tier": "t2_reference"},
        "unused": {"text": "Not retrieved for the verifier."},
    }
    saved = main._save_version(session, content)
    client = TestClient(app)
    item = client.get(f"/sessions/{session}/history").json()["items"][0]
    assert item["sources"] == saved.sources
    assert set(saved.sources) == {"doc", "web", "extra"}
    assert saved.sources["web"]["text"] == "Uncited."
    assert saved.segments[0].citations == ["doc"]


def test_same_url_preserves_different_passages(monkeypatch):
    def gather(q, *args):
        return [
            {"id": "web:x", "url": "https://example.org", "text": q, "source_tier": "t3_web"}
        ], []

    monkeypatch.setattr(main, "gather_external", gather)
    sources, evidence = {}, []
    for query in ("First", "Second", "Second"):
        main._add_external(query, ["web"], 1, sources, evidence, [])
    assert len(sources) == 2
    assert [sources[e["id"]]["text"] for e in evidence] == ["First", "Second", "Second"]


def test_web_only_excludes_draft_document_even_from_citation_review(monkeypatch):
    content = _content("custom")
    content.verification_documents = False
    content.verification_sources = ["web"]
    content.sources = {"doc": {"document_id": "a", "text": "Uploaded text"}}
    content.segments = [main.AnswerSegment(id="c1", text="Test", citations=["doc"])]
    monkeypatch.setattr(main, "_evidence_for", lambda *args: [])
    batches = []
    monkeypatch.setattr(main, "_check_batch", lambda batch, *args: batches.append(batch) or [])
    main._check_segments(uuid4(), content, content.segments)
    assert batches[0][0]["citation_only"] == []


def test_claim_evidence_follows_verification_mode(monkeypatch) -> None:
    fetched = []

    def fake_gather(query, tiers, _settings, per_source=3):
        fetched.append(list(tiers))
        return [
            {
                "id": "web:abc",
                "title": "T",
                "url": "https://x",
                "text": "Stars shine.",
                "source": "x",
                "source_tier": "t3_web",
            }
        ], []

    monkeypatch.setattr(main, "gather_external", fake_gather)
    monkeypatch.setattr(main, "_retrieve", lambda session, text, limit: ([], None))
    same = main._evidence_for(uuid4(), _content("same"), "Stars shine.")
    classic = main._evidence_for(uuid4(), _content("classic"), "Stars shine.")
    assert fetched == [["web"]]
    assert [e["tier"] for e in same] == ["t3_web"]
    assert classic == []


def test_classic_verification_needs_uploaded_documents(tmp_path, monkeypatch) -> None:
    settings = main.get_settings().model_copy(
        update={
            "data_dir": str(tmp_path),
            "storage_backend": "sqlite",
            "neo4j_uri": None,
            "embedding_backend": "none",
            "object_storage_backend": "local",
            "llm_model": "writer",
            "verification_model": "checker",
            "llm_api_base": "http://local.test",
            "llm_api_key": "test",
            "mlflow_log_answers": False,
        }
    )
    monkeypatch.setattr(main, "get_settings", lambda: settings)
    monkeypatch.setattr(
        main,
        "gather_external",
        lambda q, t, s, per_source=3: (
            [
                {
                    "id": "web:abc",
                    "title": "T",
                    "url": "https://x",
                    "text": "Stars shine.",
                    "source": "x",
                    "source_tier": "t3_web",
                }
            ],
            [],
        ),
    )
    monkeypatch.setattr(
        main,
        "chat_json",
        lambda **kw: {
            "segments": [{"text": "Stars shine.", "citations": ["web:abc"], "depends_on": []}]
        },
    )
    client = TestClient(app)
    path = f"/sessions/{uuid4()}"
    draft = client.post(path + "/draft", json={"question": "Q?", "external_sources": ["web"]})
    assert draft.status_code == 200, draft.text
    audit_id = draft.json()["audit_log_id"]
    response = client.post(f"{path}/answers/{audit_id}/verify", json={"mode": "classic"})
    assert response.status_code == 422
    assert "uploaded documents only" in response.json()["detail"]


def test_documents_only_draft_can_be_checked_on_the_web(monkeypatch) -> None:
    fetched = []

    def fake_gather(query, tiers, _settings, per_source=3):
        fetched.append(list(tiers))
        return [], []

    monkeypatch.setattr(main, "gather_external", fake_gather)
    monkeypatch.setattr(main, "_retrieve", lambda session, text, limit: ([], None))
    content = _content("custom")
    content.external_sources = []
    content.verification_sources = ["web", "reference"]
    main._evidence_for(uuid4(), content, "Stars shine.")
    assert fetched == [["reference", "web"]]


def _doc_hit():
    return {
        "document_id": "d1",
        "page": 1,
        "chunk_order": 0,
        "filename": "paper.pdf",
        "text": "OBe stars rotate rapidly.",
        "source_tier": "t0_user",
        "sha256": "0" * 64,
    }


def _web_item():
    return {
        "id": "web:abc",
        "title": "T",
        "url": "https://x",
        "text": "OBe stars spin fast.",
        "source": "x",
        "source_tier": "t3_web",
    }


def test_documents_plus_web_gives_checker_both_and_web_only_skips_documents(monkeypatch):
    monkeypatch.setattr(main, "gather_external", lambda q, t, s, per_source=3: ([_web_item()], []))
    monkeypatch.setattr(main, "_retrieve", lambda session, text, limit: ([_doc_hit()], None))
    both = _content("custom")
    both.verification_sources = ["web"]
    web_only = _content("custom")
    web_only.verification_sources = ["web"]
    web_only.verification_documents = False
    tiers_both = [e["tier"] for e in main._evidence_for(uuid4(), both, "OBe stars rotate.")]
    tiers_web = [e["tier"] for e in main._evidence_for(uuid4(), web_only, "OBe stars rotate.")]
    assert tiers_both == ["t0_user", "t3_web"]
    assert tiers_web == ["t3_web"]


def test_claim_without_web_evidence_is_reported(monkeypatch):
    monkeypatch.setattr(main, "gather_external", lambda q, t, s, per_source=3: ([], []))
    monkeypatch.setattr(main, "_retrieve", lambda session, text, limit: ([_doc_hit()], None))
    content = _content("custom")
    content.verification_sources = ["web"]
    main._evidence_for(uuid4(), content, "OBe stars rotate.")
    assert content.evidence_warnings == [
        "No web evidence was found for the claim: OBe stars rotate."
    ]


def test_empty_web_results_retry_keywords_and_are_never_cached(monkeypatch):
    queries = []

    def fake_get(url, *, timeout=15, public_only=False, limit=0):
        queries.append(url)
        return json.dumps({"results": [], "unresponsive_engines": [["google", "CAPTCHA"]]}).encode()

    monkeypatch.setattr(external, "_get", fake_get)
    external._cache.clear()
    settings = main.get_settings().model_copy(update={"external_cache_seconds": 3600})
    items, warnings = external.gather_external(
        "Classical OBe stars are rapidly rotating.", ["web"], settings, 2
    )
    assert items == []
    assert len(queries) == 2  # the full sentence, then its key terms
    assert "unresponsive: google" in warnings[0]
    assert not external._cache  # an empty result must not hide the web next time


def test_saved_answer_keeps_passages_the_checker_read_but_did_not_cite(monkeypatch):
    from agent.answers import AnswerSegment

    saved = {}

    class FakeCatalog:
        def add_audit(self, session_id, event, details, created_at, *args, **kwargs):
            saved.update(details)
            return uuid4()

        def get_audit(self, session_id, audit_id):
            return {"event": "answer_verified", "details": saved, "created_at": "2026-12-22"}

    monkeypatch.setattr(main, "_catalog", lambda: FakeCatalog())
    content = _content("custom")
    content.stage = "verified"
    content.segments = [
        AnswerSegment(
            id="c1",
            text="LBVs are hot.",
            citations=["doc:1:1"],
            verification_citations=["doc:1:1"],
            evidence_considered=["doc:1:1", "web:abc"],
            verdict="supported",
        )
    ]
    content.sources = {
        "doc:1:1": {"text": "LBVs are hot.", "source_tier": "t0_user"},
        "web:abc": {"text": "LBVs are very hot.", "source_tier": "t3_web"},
        "web:unused": {"text": "Unrelated.", "source_tier": "t3_web"},
    }
    main._save_version(uuid4(), content)
    assert set(saved["sources"]) == {"doc:1:1", "web:abc"}
