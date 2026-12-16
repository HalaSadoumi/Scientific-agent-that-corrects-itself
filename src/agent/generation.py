"""Clients for OpenAI-compatible generation and native Gemini verification."""

from __future__ import annotations

import json
import re
import time
from email.utils import parsedate_to_datetime
from http.client import HTTPException as HTTPClientError
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen


class ModelServiceError(RuntimeError):
    """Raised when a configured language model service fails or responds badly."""


def _rate_limit_retry_delay(headers: Any, attempt: int) -> float:
    headers = headers or {}
    retry_after = headers.get("Retry-After")
    if retry_after:
        try:
            return max(0.0, float(retry_after))
        except ValueError:
            try:
                return max(0.0, parsedate_to_datetime(retry_after).timestamp() - time.time())
            except (TypeError, ValueError, OverflowError):
                pass
    reset_at = headers.get("X-RateLimit-Reset")
    if reset_at:
        try:
            reset_epoch = float(reset_at)
            if reset_epoch > 10_000_000_000:
                reset_epoch /= 1000
            return max(0.0, reset_epoch - time.time())
        except ValueError:
            pass
    return float(2**attempt)


def _strip_code_fence(content: str) -> str:
    """Accept JSON wrapped in a code fence or after a <think> block (reasoning models)."""
    text = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()
    if text.startswith("```"):
        text = text.partition("\n")[2]
        text = text.rsplit("```", 1)[0]
    return text.strip()


def gemini_json(
    *, api_key: str | None, model: str, system: str, user: str, response_schema: dict[str, Any]
) -> dict[str, Any]:
    """Request one structured verdict batch. Let the backup handle provider failures."""
    if not api_key:
        raise ModelServiceError("GEMINI_API_KEY is missing")
    if not re.fullmatch(r"gemini-[a-zA-Z0-9.-]+", model):
        raise ModelServiceError("Invalid Gemini model ID")
    payload = {
        "systemInstruction": {"parts": [{"text": system}]},
        "contents": [{"role": "user", "parts": [{"text": user}]}],
        "generationConfig": {
            "responseMimeType": "application/json",
            "responseJsonSchema": response_schema,
        },
    }
    request = Request(
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
    )
    try:
        with urlopen(request, timeout=25) as response:
            body = json.loads(response.read())
        candidate = body["candidates"][0]
        if candidate.get("finishReason") != "STOP":
            raise ModelServiceError("Gemini did not complete the verification response")
        parts = candidate["content"]["parts"]
        content = "".join(p["text"] for p in parts if not p.get("thought"))
        result = json.loads(_strip_code_fence(content))
        if not isinstance(result, dict):
            raise ModelServiceError("Gemini returned an invalid verification object")
        # Only the provider envelope can identify the responding model.
        version = body.get("modelVersion")
        result["_model_used"] = version.strip() if isinstance(version, str) else ""
        return result
    except HTTPError as exc:
        exc.close()
        raise ModelServiceError(f"Gemini returned HTTP {exc.code}: {exc.reason}") from exc
    except (OSError, HTTPClientError) as exc:
        raise ModelServiceError("Gemini timed out or could not be reached") from exc
    except (ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
        raise ModelServiceError("Gemini returned an invalid or empty response") from exc


def _send_with_retries(request: Request) -> Any:
    """Send a request, retrying briefly on rate limits (429) and overload (503)."""
    for attempt in range(3):
        try:
            with urlopen(request, timeout=90) as response:
                return json.loads(response.read())
        except HTTPError as exc:
            if exc.code not in {429, 503} or attempt == 2:
                raise
            delay = _rate_limit_retry_delay(exc.headers, attempt) if exc.code == 429 else 2**attempt
            if exc.code == 429 and delay > 60:
                raise
            exc.close()
            time.sleep(delay)
    raise RuntimeError("unreachable")


def chat_json(
    *,
    api_base: str,
    api_key: str | None,
    model: str,
    model_fallbacks: list[str] | None = None,
    system: str,
    user: str,
    response_schema: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Ask an OpenAI-compatible endpoint (Groq or OpenRouter) for a JSON object.

    OpenRouter routes between fallback models itself. Other providers, such as
    Groq, get client-side fallbacks: the next model is tried when one fails.
    """
    if "openrouter.ai" in (urlparse(api_base).hostname or "") or not model_fallbacks:
        return _chat_json_once(
            api_base=api_base,
            api_key=api_key,
            model=model,
            model_fallbacks=model_fallbacks,
            system=system,
            user=user,
            response_schema=response_schema,
        )
    last_error: ModelServiceError | None = None
    for candidate in dict.fromkeys([model, *model_fallbacks]):
        try:
            return _chat_json_once(
                api_base=api_base,
                api_key=api_key,
                model=candidate,
                model_fallbacks=None,
                system=system,
                user=user,
                response_schema=response_schema,
            )
        except ModelServiceError as exc:
            last_error = exc
    assert last_error is not None
    raise last_error


def _chat_json_once(
    *,
    api_base: str,
    api_key: str | None,
    model: str,
    model_fallbacks: list[str] | None,
    system: str,
    user: str,
    response_schema: dict[str, Any] | None,
) -> dict[str, Any]:
    """One provider request. A strict JSON schema is tried first where the provider
    supports it; if refused (OpenRouter 404, Groq 400), plain JSON mode is used."""
    # Groq's Cloudflare front rejects urllib's default "Python-urllib" agent (error 1010).
    headers = {"Content-Type": "application/json", "User-Agent": "astro-agent/0.1"}
    endpoint = api_base.rstrip("/") + "/chat/completions"
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    host = urlparse(api_base).hostname or ""
    openrouter = "openrouter.ai" in host
    groq = "api.groq.com" in host
    model_options: dict[str, Any] = (
        # OpenRouter accepts at most 3 entries: the model plus two fallbacks.
        {"models": list(dict.fromkeys([model, *model_fallbacks]))[:3]}
        if openrouter and model_fallbacks
        else {"model": model}
    )
    liquid = openrouter and model == "liquid/lfm-3-1.7b:free" and not model_fallbacks

    def build_request(strict: bool, *, concise: bool = False) -> Request:
        prompt = system
        if concise:
            prompt += " Be concise. Give short verdict notes and citation reasons."
        messages = [{"role": "system", "content": prompt}, {"role": "user", "content": user}]
        options: dict[str, Any] = {}
        response_format: dict[str, Any] = {"type": "json_object"}
        if strict and response_schema:
            response_format = {
                "type": "json_schema",
                "json_schema": {
                    "name": "model_response",
                    "strict": True,
                    "schema": response_schema,
                },
            }
            if openrouter:
                options = {"provider": {"require_parameters": True}}
        if groq and model.startswith("qwen/"):
            # Keep Qwen's reasoning out of the answer text so it stays valid JSON.
            options["reasoning_format"] = "hidden"
            if model == "qwen/qwen3.8-27b":
                options["reasoning_effort"] = "none"
        if groq and model == "openai/gpt-oss-120b":
            options["reasoning_effort"] = "low"
        if liquid:
            # This endpoint requires reasoning. Leave room for the actual verdicts.
            options["reasoning"] = {"effort": "low"}
        payload = {
            **model_options,
            "temperature": 0.2 if concise else 0,
            "response_format": response_format,
            "messages": messages,
            **options,
        }
        return Request(
            endpoint, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST"
        )

    modes = [True, False] if (openrouter or groq) and response_schema else [False]
    body: Any = None
    try:
        for strict in modes:
            request = build_request(strict)
            try:
                body = _send_with_retries(request)
                break
            except HTTPError as exc:
                if strict and exc.code in ({404} if openrouter else {400}):
                    exc.close()
                    continue
                raise
        for attempt in range(2):
            if attempt:
                # Retry a transient empty message once, but never repeat a truncated call.
                body = _send_with_retries(request)
            choice = body["choices"][0]
            if choice.get("finish_reason") == "length":
                if not attempt and liquid:
                    # Keep the same schema and evidence for the shorter second pass.
                    request = build_request(strict, concise=True)
                    continue
                raise ModelServiceError(
                    f"{body.get('model') or model} reached its output token limit "
                    "before completing the response"
                )
            content = choice["message"].get("content")
            if isinstance(content, str) and content.strip():
                break
            if liquid:
                request = build_request(strict, concise=True)
        if not isinstance(content, str) or not content.strip():
            used = body.get("model", model) if isinstance(body, dict) else model
            raise ModelServiceError(
                f"{used} returned an empty reply (often a busy free model); please retry"
            )
        result = json.loads(_strip_code_fence(content))
        if isinstance(result, str):
            result = json.loads(result)
    except HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        try:
            response_data = json.loads(body)
        except json.JSONDecodeError:
            response_data = {}
        provider_error = response_data.get("error") if isinstance(response_data, dict) else None
        message = provider_error.get("message") if isinstance(provider_error, dict) else None
        metadata = provider_error.get("metadata") if isinstance(provider_error, dict) else None
        limit_source = metadata.get("limit_source") if isinstance(metadata, dict) else None
        raw_provider_message = metadata.get("raw") if isinstance(metadata, dict) else None
        details = [str(message or raw_provider_message or body or exc.reason)]
        if raw_provider_message and str(raw_provider_message) not in details[0]:
            details.append(str(raw_provider_message))
        if limit_source:
            details.append(f"limit_source={limit_source}")
        error_headers: Any = exc.headers or {}
        if error_headers.get("X-RateLimit-Reset"):
            details.append(f"X-RateLimit-Reset={error_headers['X-RateLimit-Reset']}")
        detail = "; ".join(details)
        if api_key:
            detail = detail.replace(api_key, "[redacted]")
        detail = detail[:500]
        raise ModelServiceError(f"Model provider returned HTTP {exc.code}: {detail}") from exc
    except (OSError, HTTPClientError) as exc:
        detail = str(exc.reason) if isinstance(exc, URLError) else "request timed out"
        raise ModelServiceError(f"Could not reach the model provider: {detail}") from exc
    except (ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
        raise ModelServiceError(
            "The language-model request failed or returned invalid JSON"
        ) from exc
    if not isinstance(result, dict):
        raise ModelServiceError(
            f"The language model returned JSON {type(result).__name__}, expected an object"
        )
    # Identity comes exclusively from the provider envelope, never generated JSON.
    result.pop("_model_used", None)
    if isinstance(body.get("model"), str) and body["model"].strip():
        result["_model_used"] = body["model"].strip()
    return result
