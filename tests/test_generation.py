import json
from io import BytesIO
from urllib.error import HTTPError

import pytest

from agent import generation
from agent.generation import ModelServiceError


def test_chat_json_reports_provider_http_error(monkeypatch) -> None:
    def reject_request(*args, **kwargs):
        raise HTTPError(
            "https://openrouter.ai/api/v1",
            429,
            "Too Many Requests",
            {},
            BytesIO(b'{"error":{"message":"Quota exceeded test-key"}}'),
        )

    monkeypatch.setattr(generation, "urlopen", reject_request)
    with pytest.raises(ModelServiceError, match="HTTP 429: Quota exceeded") as error:
        generation.chat_json(
            api_base="https://openrouter.ai/api/v1",
            api_key="test-key",
            model="test-model",
            system="system",
            user="user",
        )
    assert "test-key" not in str(error.value)


class _FakeResponse:
    def __init__(self, payload: dict) -> None:
        self._data = json.dumps(payload).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *args) -> None:
        return None

    def read(self) -> bytes:
        return self._data


def test_openrouter_falls_back_to_plain_json_when_schema_unsupported(monkeypatch) -> None:
    formats = []

    def fake_urlopen(request, timeout):
        payload = json.loads(request.data)
        formats.append(payload["response_format"]["type"])
        if payload["response_format"]["type"] == "json_schema":
            raise HTTPError(
                "https://openrouter.ai/api/v1",
                404,
                "Not Found",
                {},
                BytesIO(b'{"error":{"message":"No endpoints found"}}'),
            )
        assert "provider" not in payload
        content = '```json\n{"verdict": "supported"}\n```'
        return _FakeResponse(
            {"model": "google/gemma-4-31b-it:free", "choices": [{"message": {"content": content}}]}
        )

    monkeypatch.setattr(generation, "urlopen", fake_urlopen)
    result = generation.chat_json(
        api_base="https://openrouter.ai/api/v1",
        api_key="test-key",
        model="google/gemma-4-31b-it:free",
        system="system",
        user="user",
        response_schema={"type": "object"},
    )
    assert formats == ["json_schema", "json_object"]
    assert result == {"verdict": "supported", "_model_used": "google/gemma-4-31b-it:free"}


def test_truncated_verification_is_reported_without_repeating_the_request(monkeypatch):
    calls = []

    def truncated(*args, **kwargs):
        calls.append(1)
        return {"choices": [{"finish_reason": "length", "message": {"content": ""}}]}

    monkeypatch.setattr(generation, "_send_with_retries", truncated)
    with pytest.raises(ModelServiceError, match="output token limit"):
        generation.chat_json(
            api_base="http://local.test", api_key=None, model="checker", system="s", user="u"
        )
    assert len(calls) == 1


def test_liquid_retries_truncation_once_with_shorter_instructions(monkeypatch):
    calls = []

    def send(request):
        calls.append(json.loads(request.data))
        if len(calls) == 1:
            return {"choices": [{"finish_reason": "length", "message": {"content": ""}}]}
        return {
            "model": "liquid/lfm-3-1.7b:free",
            "choices": [{"finish_reason": "stop", "message": {"content": '{"results":[]}'}}],
        }

    monkeypatch.setattr(generation, "_send_with_retries", send)
    result = generation.chat_json(
        api_base="https://openrouter.ai/api/v1",
        api_key="fake",
        model="liquid/lfm-3-1.7b:free",
        system="Verify claims.",
        user="evidence",
        response_schema={"type": "object"},
    )
    first, second = calls
    assert first["reasoning"] == {"effort": "low"}
    assert first["messages"][0] != second["messages"][0]
    assert first["messages"][1] == second["messages"][1]
    assert first["response_format"] == second["response_format"]
    assert result["_model_used"] == "liquid/lfm-3-1.7b:free"


def test_empty_model_reply_is_retried_then_reported(monkeypatch) -> None:
    calls = []

    def fake_urlopen(request, timeout):
        calls.append(1)
        return _FakeResponse({"model": "m", "choices": [{"message": {"content": None}}]})

    monkeypatch.setattr(generation, "urlopen", fake_urlopen)
    with pytest.raises(ModelServiceError, match="empty reply"):
        generation.chat_json(
            api_base="https://openrouter.ai/api/v1",
            api_key="k",
            model="m",
            system="s",
            user="u",
        )
    assert len(calls) == 2


def test_groq_uses_client_side_fallback_and_hides_qwen_reasoning(monkeypatch) -> None:
    seen = []

    def fake_urlopen(request, timeout):
        payload = json.loads(request.data)
        seen.append((payload["model"], payload["response_format"]["type"]))
        if payload["model"] == "openai/gpt-oss-120b":
            raise HTTPError(
                "https://api.groq.com",
                429,
                "Too Many",
                {"Retry-After": "999"},
                BytesIO(b'{"error":{"message":"rate limited"}}'),
            )
        assert payload.get("reasoning_format") == "hidden"
        content = '<think>hmm</think>{"verdict": "supported"}'
        return _FakeResponse(
            {"model": payload["model"], "choices": [{"message": {"content": content}}]}
        )

    monkeypatch.setattr(generation, "urlopen", fake_urlopen)
    result = generation.chat_json(
        api_base="https://api.groq.com/openai/v1",
        api_key="k",
        model="openai/gpt-oss-120b",
        model_fallbacks=["qwen/qwen3.8-27b"],
        system="s",
        user="u",
        response_schema={"type": "object"},
    )
    assert result == {"verdict": "supported", "_model_used": "qwen/qwen3.8-27b"}
    assert seen == [("openai/gpt-oss-120b", "json_schema"), ("qwen/qwen3.8-27b", "json_schema")]


def test_generated_json_cannot_supply_model_identity(monkeypatch) -> None:
    def respond(*args, **kwargs):
        return _FakeResponse({"choices": [{"message": {"content": '{"_model_used":"fake"}'}}]})

    monkeypatch.setattr(generation, "urlopen", respond)
    result = generation.chat_json(
        api_base="http://local.test/v1", api_key=None, model="checker", system="s", user="u"
    )
    assert "_model_used" not in result
