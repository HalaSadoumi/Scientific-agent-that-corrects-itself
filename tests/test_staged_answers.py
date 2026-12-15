import json
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from agent.answers import draft_segments, verification_hits
from agent.api import main
from agent.api.main import app


def test_retrieval_preserves_missing_numerical_evidence():
    ranked = [{"text": "861 ppm, 99 ppm"} for _ in range(7)]
    ranked.extend([{"text": "8.75 sigma"}, {"text": "a combined 8.7-sigma confidence"}])
    selected = verification_hits("Depth 861 ± 99 ppm, confidence 8.7 sigma", ranked)
    assert selected == [*ranked[:4], ranked[-1]]
    assert verification_hits("Confidence 8.7σ", ranked) == selected


def test_dependency_ids_are_acyclic_and_deduplicated():
    segments = draft_segments(
        [
            {"text": "First.", "depends_on": ["c1", "c3"]},
            {"text": "FIRST"},
            {"text": "Second.", "depends_on": ["c2", "c1", "c5", "bad"]},
        ],
        set(),
    )
    assert [s.id for s in segments] == ["c1", "c2"]
    assert [s.depends_on for s in segments] == [[], ["c1"]]


@pytest.mark.parametrize("mode", ["replace", "remove", "bad_reference", "self_check", "reject"])
def test_staged_review_preserves_history_and_rechecks_only_dependencies(
    tmp_path, monkeypatch, mode
):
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
            "verification_model_fallbacks": "family/actual,openrouter/free",
            "verify_batch_size": 4,
            "mlflow_log_answers": False,
        }
    )
    monkeypatch.setattr(main, "get_settings", lambda: settings)
    client = TestClient(app)
    path = f"/sessions/{uuid4()}"
    paper = b"TRAPPIST-1 b shows a brightness temperature of 503 K. A thin atmosphere is possible."
    upload = client.post(path + "/inputs", files={"files": ("paper.txt", paper)})
    citation = upload.json()["documents"][0]["id"] + ":1:0"

    calls = []
    checking_repair = False

    def respond(*, model, user, **kwargs):
        nonlocal checking_repair
        payload = json.loads(user)
        if "evidence" in payload:
            calls.append("draft")
            return {
                "_model_used": "writer",
                "segments": [
                    {"text": "TRAPPIST-1 b was measured at 900 K.", "citations": [citation]},
                    {
                        "text": "TRAPPIST-1 b has a measured temperature.",
                        "depends_on": ["c1"],
                        "citations": [citation],
                    },
                    {
                        "text": "The measurement constrains its atmosphere.",
                        "depends_on": ["c2"],
                        "citations": [citation],
                    },
                    {"text": "TRAPPIST-1 b has an uncertain atmosphere.", "citations": [citation]},
                    {"text": "A thin atmosphere is possible.", "citations": [citation]},
                ],
            }
        claims = payload["claims"]
        ids = [c["id"] for c in claims]
        if model == "writer":
            assert ids == ["c1"]
            calls.append("patch")
            checking_repair = True
            return {
                "_model_used": "patcher",
                "patches": [
                    {
                        "id": "c1",
                        "text": "" if mode == "remove" else "TRAPPIST-1 b was measured at 503 K.",
                        "citations": ["invented" if mode == "bad_reference" else citation],
                    },
                    {"id": "c5", "text": "Do not overwrite valid claims.", "citations": [citation]},
                ],
            }
        calls.append(ids)
        if checking_repair and ids == ["c2"]:
            assert claims[0]["context"] == (
                [] if mode in ("remove", "reject") else ["TRAPPIST-1 b was measured at 503 K."]
            )
        verdicts = {"c4": "uncertain"}
        if not checking_repair:
            verdicts["c1"] = "unsupported" if mode == "remove" else "contradicted"
        elif mode == "reject":
            verdicts["c1"] = "uncertain"
        used = "patcher:free" if checking_repair and mode == "self_check" else "independent"
        return {
            "_model_used": used,
            "results": [
                {
                    "id": key,
                    "verdict": verdicts.get(key, "supported"),
                    "citations": [citation],
                    "notes": "checked",
                    "overstated": False,
                    "citation_checks": [
                        {"id": citation, "status": "supports", "quote": "503 K", "reason": "test"}
                    ],
                }
                for key in ids
            ],
        }

    monkeypatch.setattr(main, "chat_json", respond)
    draft = (
        client.post(path + "/draft", json={"question": "TRAPPIST-1 b?"}).raise_for_status().json()
    )
    assert calls == ["draft"]
    assert all(s["verdict"] == "pending" for s in draft["segments"])
    assert client.get(path + "/history").json()["items"] == [draft]
    step = "/answers/" + draft["audit_log_id"]
    assert client.post(f"/sessions/{uuid4()}" + step + "/verify").status_code == 404
    assert client.post(path + step + "/correct").status_code == 409
    checked = client.post(path + step + "/verify").raise_for_status().json()
    assert checked["stage"] == "verified"
    assert checked["segments"][3]["verdict"] == "uncertain"
    assert client.post(path + step + "/verify").json() == checked
    assert len(calls) == 3
    fix = path + "/answers/" + checked["audit_log_id"] + "/correct"
    result = client.post(fix)
    if mode in ("bad_reference", "self_check"):
        assert result.status_code == 502
        assert client.get(path + "/history").json()["items"] == [checked]
        return
    corrected = result.raise_for_status().json()
    assert calls[3:] == ["patch", *([["c1"]] if mode != "remove" else []), ["c2"], ["c3"]]
    assert corrected["stage"] == "corrected"
    assert corrected["segments"][-2:] == checked["segments"][-2:]
    if mode == "replace":
        assert "503 K" in corrected["segments"][0]["text"]
    else:
        assert corrected["segments"][0]["id"] == "c2"
        assert corrected["segments"][0]["depends_on"] == []
    assert [v["stage"] for v in corrected["versions"]] == ["draft", "verified"]
    assert client.post(fix).json() == corrected
    assert client.get(path + "/history?limit=1").json()["items"] == [corrected]
    assert len(client.get(path + "/history").json()["items"]) == 1
    for prior in [draft, checked]:
        audit = client.get(path + "/audit/" + prior["audit_log_id"]).json()
        assert audit["details"]["segments"] == prior["segments"]
