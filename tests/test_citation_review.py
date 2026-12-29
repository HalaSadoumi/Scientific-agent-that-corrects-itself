import json
from types import SimpleNamespace

import pytest

from agent.answers import AnswerSegment, expand_claims, review_citations, source_excerpt
from agent.api import main


def assessment(key, quote, status="supports"):
    return {"id": key, "status": status, "quote": quote, "reason": "checked separately"}


def test_replaces_only_bad_reference_even_if_verifier_calls_it_supporting():
    claim = AnswerSegment(
        id="c1",
        text="TRAPPIST‑1 b's eclipse depth was 861 ± 99 ppm.",
        citations=["4:9", "3:7"],
        verification_citations=["4:8", "3:7"],
        verdict="supported",
    )
    text = "The measured eclipse depth is 861 ± 99 ppm."
    sources = {"4:9": "The temperature was 503 K.", "4:8": text, "3:7": text}
    review_citations(
        claim,
        sources,
        [
            assessment("4:9", "503 K"),
            assessment("3:7", "861 ± 99 ppm"),
            assessment("4:8", "861 ± 99 ppm"),
            assessment("fake", "861 ± 99 ppm"),
        ],
    )
    assert claim.verdict == "supported"
    assert claim.original_citations == ["4:9", "3:7"]
    assert claim.citations == ["3:7", "4:8"]
    assert claim.citation_action == "repaired"
    assert claim.citation_checks[0].status == "partial"


@pytest.mark.parametrize(
    "text,quote",
    [
        ("The depth is 861 ppm.", "861 ppm"),
        ("The depth is 861 ± 99 ppm.", "Fake quote"),
        ("The depth is 861 ± 99 ppm.", ""),
        ("The depth is 1861 ± 99 ppm.", "1861 ± 99 ppm"),
    ],
)
def test_never_promote_incomplete_or_untraceable_measurement(text, quote):
    claim = AnswerSegment(
        text="Depth is 861 ± 99 ppm.",
        citations=["a"],
        verification_citations=["b"],
        verdict="supported",
    )
    review_citations(
        claim,
        {"a": "Unrelated.", "b": text},
        [
            assessment("a", "", "irrelevant"),
            assessment("b", quote),
        ],
    )
    assert claim.citations == []
    assert claim.citation_action == "removed"
    assert claim.verdict == "supported"


def test_split_redirects_dependencies_and_preserves_measurement_errors():
    original = [
        AnswerSegment(
            id="c1",
            text="Observed 503 +26 −27 K, whereas a model predicts 400 K.",
            citations=["3:7", "5:10"],
        ),
        AnswerSegment(
            id="c2", text="Poor transport is favored.", citations=["5:12"], depends_on=["c1"]
        ),
    ]
    split = [{"id": "c1", "claims": ["Observed 503 +26 −27 K.", "A model predicts 400 K."]}]
    atoms = expand_claims(original, split)
    assert [s.origin_id for s in atoms] == ["c1", "c1", "c2"]
    assert atoms[-1].depends_on == ["c1", "c2"]
    assert atoms[1].citations == original[0].citations
    assert original[1].depends_on == ["c1"]
    with pytest.raises(ValueError):
        expand_claims(original, [])
    with pytest.raises(ValueError):
        expand_claims(original, [{"id": "c1", "claims": ["Observed 503 K.", "Model 400 K."]}])


def test_overstatement_and_citation_only_passage_do_not_become_independent_support(monkeypatch):
    claim = {
        "id": "c1",
        "text": "The atmosphere is conclusively ruled out.",
        "citations": ["original"],
        "evidence": [{"id": "new", "text": "A thin atmosphere is possible."}],
        "citation_only": [{"id": "original", "text": "The atmosphere is disfavored."}],
    }

    def respond(**kwargs):
        data = json.loads(kwargs["user"])["claims"][0]
        assert data["attached_ids"] == ["original"]
        assert data["citation_only"] == claim["citation_only"]
        return {
            "_model_used": "checker",
            "results": [
                {
                    "id": "c1",
                    "verdict": "supported",
                    "overstated": True,
                    "citations": ["new", "original", "invented"],
                    "notes": "A possibility remains.",
                    "citation_checks": [
                        assessment("original", "", "partial"),
                        assessment("new", "", "contradicts"),
                    ],
                }
            ],
        }

    monkeypatch.setattr(main, "chat_json", respond)
    config = SimpleNamespace(llm_api_base="http://local.test", llm_api_key="test")
    (result,) = main._check_batch([claim], "writer", ["checker"], config)
    assert result.verdict == "unsupported"
    assert result.overstated
    assert result.verification_citations == ["new"]
    assert not result.citations


def test_decomposition_model_may_not_verify_its_own_rewrites(monkeypatch):
    monkeypatch.setattr(
        main, "chat_json", lambda **kw: {"_model_used": "splitter:free", "results": []}
    )
    claim = {"id": "c1", "text": "Some claim.", "citations": [], "evidence": []}
    config = SimpleNamespace(llm_api_base="http://local.test", llm_api_key="test")
    (result,) = main._check_batch([claim], "writer", ["router"], config, decomposer="splitter")
    assert result.verdict == "unverified"
    assert all(a.outcome == "same_model" for a in result.verification_attempts)


def test_quotes_use_the_actual_pdf_characters_and_ignore_model_ellipsis():
    passage = "The eclipse depth Fp/F⋆= 861 ± 99 ppm. The observation was repeated."
    assert source_excerpt("Fp/F* = 861 ± 99 ppm", passage) == "Fp/F⋆= 861 ± 99 ppm"
    assert source_excerpt("eclipse depth ... Fp/F* = 861 ± 99 ppm", passage) == (
        "Fp/F⋆= 861 ± 99 ppm"
    )
    assert not source_excerpt("The eclipse depth Fp/F* = 869 ± 99 ppm", passage)
    assert not source_excerpt("861 ± 99 ppm", "1861 ± 99 ppm")


def test_trappist_review_to_correction(tmp_path, monkeypatch):
    from uuid import uuid4

    from fastapi.testclient import TestClient

    settings = main.get_settings().model_copy(
        update={
            "data_dir": str(tmp_path),
            "storage_backend": "sqlite",
            "neo4j_uri": None,
            "object_storage_backend": "local",
            "embedding_backend": "none",
            "llm_model": "writer",
            "verification_model": "checker",
            "llm_api_key": "local",
            "llm_api_base": "http://local.test",
            "verify_batch_size": 4,
            "mlflow_log_answers": False,
        }
    )
    monkeypatch.setattr(main, "get_settings", lambda: settings)
    path = f"/sessions/{uuid4()}"
    client = TestClient(main.app)
    texts = [
        "The eclipse depth is 861 ± 99 ppm.",
        "Dayside brightness temperature was 503 +26 −27 K.",
        "Uniform heat redistribution predicts 400 K.",
        "A thin atmosphere remains possible.",
    ]
    files = [("files", (f"p{i}.txt", t.encode())) for i, t in enumerate(texts)]
    docs = client.post(path + "/inputs", files=files).raise_for_status().json()["documents"]
    ids = [d["id"] + ":1:0" for d in docs]

    def respond(*, user, **kwargs):
        data = json.loads(user)
        if "evidence" in data:
            return {
                "_model_used": "writer",
                "segments": [
                    {"text": texts[0], "citations": [ids[1]]},
                    {"text": texts[1][:-1] + ", whereas " + texts[2], "citations": ids[1:3]},
                    {
                        "text": "This conclusively excludes every atmosphere.",
                        "citations": [ids[3]],
                        "depends_on": ["c2"],
                    },
                ],
            }
        if "requested_ids" in data:
            assert data["requested_ids"] == ["c2"]
            return {"_model_used": "splitter", "groups": [{"id": "c2", "claims": texts[1:3]}]}
        if "question" in data:
            assert [s["id"] for s in data["claims"]] == ["c4"]
            return {
                "_model_used": "writer",
                "patches": [{"id": "c4", "text": texts[3], "citations": [ids[3]]}],
            }
        results = []
        for c in data["claims"]:
            i = int(c["id"][1:]) - 1
            assert ids[i] in {v["id"] for v in c["evidence"]}
            strong = "conclusively" in c["claim"]
            checks = [
                assessment(
                    k,
                    texts[i] if k == ids[i] else "",
                    ("contradicts" if strong else "supports") if k == ids[i] else "partial",
                )
                for k in dict.fromkeys(c["attached_ids"] + [ids[i]])
            ]
            results.append(
                {
                    "id": c["id"],
                    "verdict": "supported",
                    "notes": "reviewed",
                    "overstated": strong,
                    "citations": [ids[i]],
                    "citation_checks": checks,
                }
            )
        return {"_model_used": "checker", "results": results}

    monkeypatch.setattr(main, "chat_json", respond)
    draft = (
        client.post(
            path + "/draft",
            json={
                "question": "What was the measured secondary eclipse depth of TRAPPIST-1 b, "
                "and how does its observed brightness temperature compare with the temperature "
                "expected under uniform heat redistribution? What does this difference imply "
                "about the planet’s atmosphere?"
            },
        )
        .raise_for_status()
        .json()
    )

    def step(obj, action):
        return (
            client.post(path + "/answers/" + obj["audit_log_id"] + "/" + action)
            .raise_for_status()
            .json()
        )

    checked = step(draft, "verify")
    assert checked["decomposition_model"] == "splitter"
    assert [v["citations"] for v in checked["segments"]] == [[k] for k in ids[:3]] + [[]]
    assert checked["segments"][3]["verdict"] == "unsupported"
    assert checked["segments"][3]["depends_on"] == ["c2", "c3"]
    assert checked["segments"][0]["original_citations"] == [ids[1]]
    assert checked["sources"][ids[1]]["text"] == texts[1]
    fixed = step(checked, "correct")
    assert fixed["segments"][:3] == checked["segments"][:3]
    assert fixed["segments"][3]["text"] == texts[3]
    assert fixed["segments"][3]["verdict"] == "supported"
    assert fixed["segments"][3]["citations"] == [ids[3]]
    old = client.get(path + "/audit/" + draft["audit_log_id"]).json()["details"]
    assert old["segments"] == draft["segments"]


def test_split_preserves_inference_and_deduplicates_the_premise():
    parent = AnswerSegment(
        id="c1",
        citations=["5:12"],
        text="The offset indicates that TRAPPIST‑1 b transports little heat, "
        "implying a thin atmosphere.",
    )
    claims = expand_claims(
        [parent],
        [
            {
                "id": "c1",
                "claims": [
                    "The offset indicates that TRAPPIST‑1 b transports little heat.",
                    "TRAPPIST-1 b transports little heat.",
                    "The atmosphere is thin.",
                ],
            }
        ],
    )
    assert [c.text for c in claims] == [
        "The offset indicates that TRAPPIST‑1 b transports little heat.",
        "The evidence suggests that the atmosphere is thin.",
    ]


def test_decomposition_does_not_resubmit_a_rate_limited_request(monkeypatch):
    calls = []

    def limited(**kwargs):
        calls.append(kwargs["model"])
        raise main.ModelServiceError("HTTP 429: daily limit")

    settings = main.get_settings().model_copy(
        update={"llm_model": "writer", "llm_api_base": "http://local.test"}
    )
    monkeypatch.setattr(main, "get_settings", lambda: settings)
    monkeypatch.setattr(main, "chat_json", limited)
    draft = main.AnswerContent(
        stage="draft",
        question="What happened?",
        sources={},
        generation_model="writer",
        segments=[AnswerSegment(id="c1", text="A happened and B followed.", citations=[])],
    )
    with pytest.raises(main.HTTPException, match="HTTP 429"):
        main._atomic_claims(draft)
    assert calls == ["writer"]


def test_list_sentence_may_split_into_more_than_six_claims():
    text = "Astronomers measure mass, age, metallicity, variability, distance, radius and spin."
    segment = AnswerSegment(id="c1", text=text, citations=["1:1"])
    parts = [
        f"Astronomers measure {p}."
        for p in ["mass", "age", "metallicity", "variability", "distance", "radius", "spin"]
    ]
    assert len(expand_claims([segment], [{"id": "c1", "claims": parts}])) == 7


def test_bad_split_keeps_only_that_sentence_whole_when_lenient():
    good = AnswerSegment(
        id="c1", text="Stars fuse hydrogen, and they emit light.", citations=["1:1"]
    )
    bad = AnswerSegment(
        id="c2", text="Observed 503 K, whereas a model predicts 400 K.", citations=["1:2"]
    )
    groups = [
        {"id": "c1", "claims": ["Stars fuse hydrogen.", "Stars emit light."]},
        {"id": "c2", "claims": [f"Part {i}." for i in range(12)]},  # too many parts
    ]
    with pytest.raises(ValueError):
        expand_claims([good, bad], groups)  # strict by default: caller retries
    kept: list[str] = []
    atoms = expand_claims([good, bad], groups, kept)
    assert kept == ["c2"]
    assert [a.text for a in atoms] == ["Stars fuse hydrogen.", "Stars emit light.", bad.text]
    # A split that changes a number is also kept whole rather than trusted.
    kept = []
    atoms = expand_claims(
        [bad], [{"id": "c2", "claims": ["Observed 500 K.", "Model 400 K."]}], kept
    )
    assert kept == ["c2"] and [a.text for a in atoms] == [bad.text]


def test_verification_continues_when_decomposition_fails_twice(monkeypatch):
    from agent.answers import AnswerContent
    from agent.api import main

    settings = main.get_settings().model_copy(
        update={
            "llm_api_base": "http://local.test",
            "llm_model": "writer",
            "llm_api_key": "k",
            "groq_api_key": "k",
        }
    )
    monkeypatch.setattr(main, "get_settings", lambda: settings)
    calls = []

    def too_many_parts(**kwargs):
        calls.append(1)
        return {
            "_model_used": "writer",
            "groups": [{"id": "c1", "claims": [f"Part {i}." for i in range(12)]}],
        }

    monkeypatch.setattr(main, "chat_json", too_many_parts)
    text = "Astronomers measure mass, age and metallicity, and they model winds."
    content = AnswerContent(
        stage="draft",
        question="Q?",
        generation_model="writer",
        sources={},
        segments=[AnswerSegment(id="c1", text=text, citations=["1:1"])],
    )
    claims = main._atomic_claims(content)
    assert len(calls) == 2  # one retry, then the safe fallback
    assert [c.text for c in claims] == [text]
    assert "C1 could not be split safely" in content.evidence_warnings[0]
