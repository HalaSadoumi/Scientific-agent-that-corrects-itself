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

    request = {"question": "TRAPPIST-1 b?"}
    if mode == "replace":
        # Answer in another chat that already contains a conflicting paper.
        path = f"/sessions/{uuid4()}"
        other = client.post(
            path + "/inputs",
            files={
                "files": (
                    "paper.txt",
                    b"TRAPPIST-1 b shows a brightness temperature of 900 K. EXCLUDED_PAPER",
                )
            },
        )
        excluded = other.raise_for_status().json()["documents"][0]["id"]
        request["document_ids"] = [citation.split(":")[0]]

    calls = []
    checking_repair = False

    def respond(*, model, user, **kwargs):
        nonlocal checking_repair
        if mode == "replace":
            assert excluded not in user and "EXCLUDED_PAPER" not in user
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
    draft = client.post(path + "/draft", json=request).raise_for_status().json()
    if mode == "replace":
        selected = request["document_ids"][0]
        assert draft["document_ids"] == [selected]
        client.patch("/library/" + selected, json={"archived": True}).raise_for_status()
        assert client.get(path + "/snapshot?documents=" + excluded).json()["document_count"] == 1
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
        assert corrected["document_ids"] == [selected]
        assert {s["document_id"] for s in corrected["sources"].values()} == {selected}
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


def test_library_selection_and_restoration(tmp_path, monkeypatch):
    settings = main.get_settings().model_copy(
        update={
            "data_dir": str(tmp_path),
            "storage_backend": "sqlite",
            "neo4j_uri": None,
            "embedding_backend": "none",
            "object_storage_backend": "local",
        }
    )
    monkeypatch.setattr(main, "get_settings", lambda: settings)
    client = TestClient(app)
    path = f"/sessions/{uuid4()}"
    files = [
        ("files", ("same.txt", f"Jupiter observations by {name}".encode()))
        for name in ("Alpha", "Beta")
    ]
    upload = client.post(path + "/inputs", files=files).raise_for_status().json()
    a, b = [d["id"] for d in upload["documents"]]
    assert len(client.get("/library").json()["documents"]) == 2
    assert client.get(path + "/snapshot").json()["document_count"] == 2
    chat = f"/sessions/{uuid4()}"
    for selected in ([a], [b], [a, b], [], [a]):
        scope = "&documents=" + ",".join(selected)
        hits = client.get(chat + "/retrieve?q=Jupiter" + scope).raise_for_status().json()["hits"]
        assert {h["document_id"] for h in hits} == set(selected)
        assert client.get(chat + "/snapshot?" + scope).json()["document_count"] == len(selected)
    assert client.get(chat + "/snapshot?documents=" + str(uuid4())).status_code == 422
    url = "/library/" + a
    assert "Alpha" in client.get(url + "/preview").json()["passages"][0]["text"]
    client.patch(url, json={"name": "Alpha"}).raise_for_status()
    assert (
        client.get(chat + "/snapshot?documents=" + a).json()["documents"][0]["filename"] == "Alpha"
    )
    client.patch(url, json={"archived": True}).raise_for_status()
    assert client.get(chat + "/snapshot?documents=" + a).status_code == 422
    assert client.get(path + "/snapshot").json()["document_count"] == 2
    client.patch(url, json={"archived": False}).raise_for_status()
    assert client.get(chat + "/snapshot?documents=" + a).json()["document_count"] == 1
