import json
import time
from uuid import uuid4

from fastapi.testclient import TestClient

from agent.answers import AnswerResponse, AnswerSegment
from agent.api import articles, main
from agent.api.main import app
from agent.articles import build_references, collect_claims, render_markdown, valid_sentences

SOURCES = {
    "doc1:3:0": {
        "filename": "paper.pdf",
        "page": 3,
        "document_id": "doc1",
        "text": "LBVs are hot and highly variable.",
        "source_tier": "t0_user",
    },
    "doc1:3:1": {
        "filename": "paper.pdf",
        "page": 3,
        "document_id": "doc1",
        "text": "LBVs lose mass in eruptions.",
        "source_tier": "t0_user",
    },
    "web:abc": {
        "title": "LBV stars",
        "source": "example.org",
        "url": "https://example.org/lbv",
        "text": "LBVs are rare massive stars.",
        "source_tier": "t3_web",
    },
}


def _answer(*segments: AnswerSegment) -> AnswerResponse:
    return AnswerResponse(
        stage="verified",
        question="What are LBVs?",
        segments=list(segments),
        sources=SOURCES,
        generation_model="writer",
        audit_log_id=uuid4(),
        session_id=uuid4(),
        created_at="2026-12-28",
    )


def _segment(cid: str, text: str, verdict: str, cites: list[str]) -> AnswerSegment:
    return AnswerSegment(
        id=cid,
        text=text,
        citations=cites,
        verification_citations=cites,
        verdict=verdict,
        independent_verification=True,
    )


ANSWER = _answer(
    _segment("c1", "LBVs are hot, highly variable stars.", "supported", ["doc1:3:0"]),
    _segment("c2", "LBVs are rare massive stars.", "supported", ["web:abc"]),
    _segment("c3", "LBVs are cold.", "contradicted", ["doc1:3:0"]),
    _segment("c4", "LBVs lose mass in eruptions.", "supported", ["doc1:3:1"]),
)


def test_only_supported_independently_verified_claims_are_collected() -> None:
    claims, checked = collect_claims([ANSWER])
    assert checked == 4
    assert [c["id"] for c in claims] == ["q1c1", "q1c2", "q1c4"]
    assert claims[0]["evidence"] == ["doc1:3:0"]


def test_sentences_without_known_claims_are_dropped() -> None:
    article = {
        "sections": [
            {
                "heading": "What they are",
                "sentences": [
                    {"text": "LBVs are hot.", "claim_ids": ["q1c1"]},
                    {"text": "LBVs are made of cheese.", "claim_ids": ["q9c9"]},
                    {"text": "No citation.", "claim_ids": []},
                ],
            }
        ]
    }
    kept, dropped = valid_sentences(article, {"q1c1"})
    assert [s["text"] for s in kept] == ["LBVs are hot."]
    assert len(dropped) == 2


def test_references_are_numbered_by_first_use_and_pages_merge() -> None:
    claims = {c["id"]: c for c in collect_claims([ANSWER])[0]}
    sentences = [
        {
            "id": "s1",
            "heading": "A",
            "text": "LBVs are rare, hot stars.",
            "claim_ids": ["q1c2", "q1c1"],
        },
        {"id": "s2", "heading": "B", "text": "They lose mass in eruptions", "claim_ids": ["q1c4"]},
    ]
    references, numbers = build_references(sentences, claims)
    assert [r["label"] for r in references] == [
        "LBV stars. example.org (Web)",
        "paper.pdf, page 3 (User document)",
    ]
    assert numbers == {"s1": [1, 2], "s2": [2]}
    markdown = render_markdown("LBVs", "", sentences, references, numbers)
    assert "LBVs are rare, hot stars [1][2]." in markdown
    assert "They lose mass in eruptions [2]." in markdown
    assert "1. LBV stars. example.org (Web) <https://example.org/lbv>" in markdown


def test_article_job_keeps_only_faithful_sentences(tmp_path, monkeypatch) -> None:
    settings = main.get_settings().model_copy(
        update={
            "data_dir": str(tmp_path),
            "storage_backend": "sqlite",
            "neo4j_uri": None,
            "llm_model": "writer",
            "verification_model": "checker",
            "verification_model_fallbacks": None,
            "llm_model_fallbacks": None,
            "llm_api_base": "http://local.test",
            "llm_api_key": "k",
            "groq_api_key": "k",
            "automation_api_key": "secret",
            "mlflow_log_answers": False,
        }
    )
    monkeypatch.setattr(main, "get_settings", lambda: settings)
    monkeypatch.setattr(articles, "_research", lambda job, request, session, qs: [ANSWER])
    calls = []

    def fake_chat(**kwargs):
        calls.append(kwargs["model"])
        if kwargs["model"] == "writer":
            return {
                "title": "Luminous blue variables",
                "summary": "LBVs are hot.",
                "sections": [
                    {
                        "heading": "Nature",
                        "sentences": [
                            {"text": "LBVs are hot, highly variable stars.", "claim_ids": ["q1c1"]},
                            {"text": "LBVs are the most common stars.", "claim_ids": ["q1c2"]},
                        ],
                    },
                ],
            }
        items = json.loads(kwargs["user"])["items"]
        return {
            "_model_used": "checker",
            "results": [
                {"id": items[0]["id"], "faithful": True, "notes": "Restates the claim."},
                {"id": items[1]["id"], "faithful": False, "notes": "Claim says rare, not common."},
            ],
        }

    monkeypatch.setattr(articles, "chat_json", fake_chat)
    client = TestClient(app)
    body = {"topic": "Luminous blue variables", "external_sources": ["web"], "length": "short"}
    assert client.post("/articles", json=body).status_code == 401
    started = client.post("/articles", json=body, headers={"X-API-Key": "secret"})
    assert started.status_code == 202, started.text
    job_id = started.json()["job_id"]
    for _ in range(100):
        job = client.get(f"/articles/{job_id}", headers={"X-API-Key": "secret"}).json()
        if job["status"] in {"completed", "failed"}:
            break
        time.sleep(0.05)
    assert job["status"] == "completed", job
    result = job["result"]
    assert calls == ["writer", "checker"]
    assert [s["text"] for s in result["sentences"]] == ["LBVs are hot, highly variable stars."]
    assert result["removed_sentences"][0]["reason"] == "Claim says rare, not common."
    assert result["summary"] == ""  # not kept when any body sentence was removed
    assert result["stats"]["claims_supported"] == 3
    assert result["references"] == [
        {
            "number": 1,
            "label": "paper.pdf, page 3 (User document)",
            "url": None,
            "tier": "t0_user",
            "source_id": "doc1:3:0",
        }
    ]
    assert "LBVs are hot, highly variable stars [1]." in result["markdown"]
    # Survives an API restart: the job is also stored on disk.
    articles._jobs.clear()
    stored = client.get(f"/articles/{job_id}", headers={"X-API-Key": "secret"}).json()
    assert stored["status"] == "completed"


def test_article_refuses_classic_verification_without_documents(tmp_path, monkeypatch) -> None:
    settings = main.get_settings().model_copy(
        update={
            "data_dir": str(tmp_path),
            "storage_backend": "sqlite",
            "llm_model": "writer",
            "llm_api_base": "http://local.test",
            "llm_api_key": "k",
            "groq_api_key": "k",
            "automation_api_key": None,
        }
    )
    monkeypatch.setattr(main, "get_settings", lambda: settings)
    response = TestClient(app).post("/articles", json={"topic": "Stars", "verification": "classic"})
    assert response.status_code == 422


def test_interface_article_from_checked_answer_routes_gemini_checker(tmp_path, monkeypatch):
    settings = main.get_settings().model_copy(
        update={
            "data_dir": str(tmp_path),
            "storage_backend": "sqlite",
            "neo4j_uri": None,
            "llm_model": "writer",
            "verification_model": "gemini-3.1-flash-lite",
            "verification_model_fallbacks": "openai/gpt-oss-120b",
            "llm_model_fallbacks": None,
            "llm_api_base": "http://local.test",
            "llm_api_key": "k",
            "groq_api_key": "k",
            "gemini_api_key": "g",
            "mlflow_log_answers": False,
        }
    )
    monkeypatch.setattr(main, "get_settings", lambda: settings)
    monkeypatch.setattr(main, "_load_answer", lambda session, audit: ANSWER)

    def fake_writer(**kwargs):
        assert kwargs["model"] == "writer"
        return {
            "title": "LBVs",
            "summary": "LBVs are hot variable stars.",
            "sections": [
                {
                    "heading": "",
                    "sentences": [
                        {"text": "LBVs are hot, highly variable stars.", "claim_ids": ["q1c1"]}
                    ],
                }
            ],
        }

    gemini_calls = []

    def fake_gemini(**kwargs):
        gemini_calls.append(kwargs["model"])
        items = json.loads(kwargs["user"])["items"]
        return {"results": [{"id": items[0]["id"], "faithful": True, "notes": "ok"}]}

    monkeypatch.setattr(articles, "chat_json", fake_writer)
    monkeypatch.setattr(articles, "gemini_json", fake_gemini)
    response = TestClient(app).post(f"/sessions/{uuid4()}/answers/{uuid4()}/article")
    assert response.status_code == 200, response.text
    data = response.json()
    assert gemini_calls == ["gemini-3.1-flash-lite"]
    assert data["models"]["checker"] == "gemini-3.1-flash-lite"
    assert data["summary"] == "LBVs are hot variable stars."
    assert data["markdown"].startswith("# LBVs")


def test_report_plans_sub_questions_and_downloads_pdf_and_word(tmp_path, monkeypatch) -> None:
    import io

    import docx
    import pymupdf

    settings = main.get_settings().model_copy(
        update={
            "data_dir": str(tmp_path),
            "storage_backend": "sqlite",
            "neo4j_uri": None,
            "llm_model": "writer",
            "verification_model": "checker",
            "verification_model_fallbacks": None,
            "llm_model_fallbacks": None,
            "llm_api_base": "http://local.test",
            "llm_api_key": "k",
            "groq_api_key": "k",
            "mlflow_log_answers": False,
        }
    )
    monkeypatch.setattr(main, "get_settings", lambda: settings)
    web_answer = ANSWER.model_copy(update={"external_sources": ["web"]})
    monkeypatch.setattr(main, "_load_answer", lambda session, audit: web_answer)
    researched = []

    def fake_research(job, request, session, questions):
        researched.extend(questions)
        return []

    monkeypatch.setattr(articles, "_research", fake_research)
    prompts = []

    def fake_chat(**kwargs):
        prompts.append(kwargs["system"])
        if kwargs["system"].startswith("Plan research"):
            assert "exactly 5" in kwargs["system"]  # report = 6, minus the existing answer
            return {
                "questions": [
                    "What are LBVs?",
                    "How do LBVs erupt?",
                    "Where are LBVs?",
                    "How massive are LBVs?",
                    "What happens after LBVs?",
                ]
            }
        if kwargs["model"] == "writer":
            assert "Introduction" in kwargs["system"] and "formal tone" in kwargs["system"]
            return {
                "title": "LBV report",
                "summary": "",
                "sections": [
                    {
                        "heading": "Introduction",
                        "sentences": [
                            {"text": "LBVs are hot, highly variable stars.", "claim_ids": ["q1c1"]}
                        ],
                    },
                    {
                        "heading": "Conclusion",
                        "sentences": [
                            {"text": "LBVs lose mass in eruptions.", "claim_ids": ["q1c4"]}
                        ],
                    },
                ],
            }
        items = json.loads(kwargs["user"])["items"]
        return {"results": [{"id": i["id"], "faithful": True, "notes": "ok"} for i in items]}

    monkeypatch.setattr(articles, "chat_json", fake_chat)
    client = TestClient(app)
    session = uuid4()
    started = client.post(
        f"/sessions/{session}/articles",
        json={"answer_id": str(uuid4()), "length": "report", "instructions": "formal tone"},
    )
    assert started.status_code == 202, started.text
    job_id = started.json()["job_id"]
    for _ in range(100):
        job = client.get(f"/sessions/{session}/articles/{job_id}").json()
        if job["status"] in {"completed", "failed"}:
            break
        time.sleep(0.05)
    assert job["status"] == "completed", job
    # The answer's own question ("What are LBVs?") is not researched twice.
    assert researched == [
        "How do LBVs erupt?",
        "Where are LBVs?",
        "How massive are LBVs?",
        "What happens after LBVs?",
    ]
    assert job["result"]["length_label"] == "Detailed report"
    assert set(job["downloads"]) == {"pdf", "docx", "md", "html"}
    pdf = client.get(f"/sessions/{session}/articles/{job_id}/download?format=pdf")
    assert pdf.headers["content-type"] == "application/pdf"
    assert 'filename="LBV-report.pdf"' in pdf.headers["content-disposition"]
    text = pymupdf.open(stream=pdf.content, filetype="pdf")[0].get_text()
    assert "Introduction" in text and "References" in text
    word = client.get(f"/sessions/{session}/articles/{job_id}/download?format=docx")
    paragraphs = [p.text for p in docx.Document(io.BytesIO(word.content)).paragraphs]
    assert paragraphs[0] == "LBV report" and "Conclusion" in paragraphs
    # Another session cannot read or download it.
    assert client.get(f"/sessions/{uuid4()}/articles/{job_id}").status_code == 404


def test_article_job_can_be_cancelled_between_steps(tmp_path, monkeypatch) -> None:
    import threading

    settings = main.get_settings().model_copy(
        update={
            "data_dir": str(tmp_path),
            "storage_backend": "sqlite",
            "neo4j_uri": None,
            "llm_model": "writer",
            "verification_model": "checker",
            "llm_api_base": "http://local.test",
            "llm_api_key": "k",
            "groq_api_key": "k",
            "automation_api_key": None,
        }
    )
    monkeypatch.setattr(main, "get_settings", lambda: settings)
    started, release = threading.Event(), threading.Event()

    def slow_research(job, request, session, questions):
        started.set()
        release.wait(5)
        articles._update(job, step="Verifying question 2/3")  # next safe point
        raise AssertionError("should have stopped before this")

    monkeypatch.setattr(articles, "_plan", lambda job, request, count: ["Q1", "Q2", "Q3"])
    monkeypatch.setattr(articles, "_research", slow_research)
    client = TestClient(app)
    job_id = client.post("/articles", json={"topic": "Stars", "external_sources": ["web"]}).json()[
        "job_id"
    ]
    assert started.wait(5)
    assert client.post(f"/articles/{job_id}/cancel").json()["status"] == "cancelling"
    release.set()
    for _ in range(100):
        job = client.get(f"/articles/{job_id}").json()
        if job["status"] in {"cancelled", "failed", "completed"}:
            break
        time.sleep(0.05)
    assert job["status"] == "cancelled", job
