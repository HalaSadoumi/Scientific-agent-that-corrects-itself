"""Direct Groq and Gemini routing without real keys or network traffic."""

import json
from io import BytesIO
from urllib.error import HTTPError

import pytest

from agent import generation
from agent.answers import AnswerSegment, needs_split, review_citations
from agent.api import main
from agent.config import GROQ_BASE, Settings

WRITER = "qwen/qwen3.8-27b"
PRIMARY = "gemini-3.1-flash-lite"
BACKUP = "openai/gpt-oss-120b"


def settings():
    return Settings(
        _env_file=None,
        llm_api_base=GROQ_BASE,
        llm_api_key="inactive",
        groq_api_key="groq-test",
        gemini_api_key="google-test",
        llm_model=WRITER,
        verification_model=PRIMARY,
        verification_model_fallbacks=BACKUP,
    )


def batch():
    return [
        {
            "id": key,
            "text": "The measured temperature was 900 K.",
            "citations": ["p1"],
            "evidence": [{"id": "p1", "text": "The temperature was 503 ± 26 K."}],
        }
        for key in ["c1", "c2"]
    ]


def result(key):
    return {
        "id": key,
        "verdict": "contradicted",
        "citations": ["p1"],
        "overstated": False,
        "notes": "Different measurement.",
        "citation_checks": [
            {"id": "p1", "status": "contradicts", "quote": "503 ± 26 K", "reason": "Mismatch"}
        ],
    }


@pytest.mark.parametrize("mode", ["normal", "partial", "429", "bad_json", "unknown", "self"])
def test_direct_provider_routing(monkeypatch, mode):
    calls = []

    def send(request, timeout):
        body = json.loads(request.data)
        headers = dict(request.header_items())
        if request.host == "generativelanguage.googleapis.com":
            calls.append("gemini")
            assert headers["X-goog-api-key"] == "google-test"
            assert "Authorization" not in headers
            assert body["generationConfig"]["responseJsonSchema"] == main.BATCH_VERIFICATION_SCHEMA
            assert "±" in body["contents"][0]["parts"][0]["text"]
            if mode == "429":
                raise HTTPError(request.full_url, 429, "Busy", {}, BytesIO())
            rows = [result("c1")]
            if mode != "partial":
                rows.append(result("c2"))
            text = json.dumps({"results": rows, "_model_used": "fabricated"})
            if mode == "bad_json":
                text = "broken"
            version = {"unknown": "", "self": WRITER}.get(mode, PRIMARY)
            response = {
                "modelVersion": version,
                "candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": text}]}}],
            }
        else:
            calls.append("groq")
            assert request.host == "api.groq.com"
            assert headers["Authorization"] == "Bearer groq-test"
            assert "X-goog-api-key" not in headers
            assert body["model"] == BACKUP
            claims = json.loads(body["messages"][1]["content"])["claims"]
            ids = [item["id"] for item in claims]
            assert ids == (["c2"] if mode == "partial" else ["c1", "c2"])
            content = json.dumps({"results": [result(key) for key in ids]})
            response = {"model": BACKUP, "choices": [{"message": {"content": content}}]}
        return BytesIO(json.dumps(response).encode())

    monkeypatch.setattr(generation, "urlopen", send)
    first, second = main._check_batch(batch(), WRITER, [PRIMARY, BACKUP], settings())
    assert calls == (["gemini"] if mode == "normal" else ["gemini", "groq"])
    assert first.verification_model == (PRIMARY if mode in ("normal", "partial") else BACKUP)
    assert second.verification_model == (PRIMARY if mode == "normal" else BACKUP)
    assert first.verdict == second.verdict == "contradicted"
    assert first.independent_verification and second.independent_verification


def test_missing_gemini_key_and_failed_backup(monkeypatch):
    config = settings()
    config.gemini_api_key = None

    def fail(**kwargs):
        assert kwargs["model"] == BACKUP
        raise generation.ModelServiceError("HTTP 429")

    monkeypatch.setattr(main, "chat_json", fail)
    with pytest.raises(main.HTTPException) as info:
        main._check_batch(batch(), WRITER, [PRIMARY, BACKUP], config)
    assert "GEMINI_API_KEY" in info.value.detail and "HTTP 429" in info.value.detail
    assert "groq-test" not in info.value.detail


def test_qualifier_is_not_two_conclusions():
    assert not needs_split("This suggests little to no heat redistribution.")
    assert needs_split("It was hot and showed little to no heat redistribution.")


@pytest.mark.parametrize(
    "claim,source",
    [("861 1 99 ppm", "861 ± 99 ppm"), ("503+26 1 27 K", "503+26 −27 K")],
)
def test_uncertainty_corruption_cannot_pass_as_supported(claim, source):
    segment = AnswerSegment(text=claim, citations=["p1"], verdict="supported")
    review_citations(segment, {"p1": source}, [{"id": "p1", "status": "supports", "quote": source}])
    assert segment.verdict == "unsupported"
    assert segment.citations == []
