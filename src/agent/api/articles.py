"""Automated article generation for workflow tools such as a self-hosted n8n.

POST /articles starts a background job for a topic: each question is drafted,
independently verified, flagged claims are corrected, and the supported claims are
written up as an article whose every sentence is checked against those claims.
GET /articles/{job_id} reports progress and returns the finished article. An
optional callback_url receives the result when the job ends.

If AUTOMATION_API_KEY is set, these endpoints require it in the X-API-Key header.
"""

from __future__ import annotations

import importlib
import json
import logging
import secrets
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal
from urllib.request import Request, urlopen
from uuid import UUID, uuid4

from fastapi import APIRouter, Header, HTTPException, Query
from fastapi.responses import Response
from pydantic import BaseModel, Field

from agent.answers import AnswerResponse
from agent.article_export import FORMATS, export, filename
from agent.articles import (
    ARTICLE_SCHEMA,
    FAITHFULNESS_PROMPT,
    FAITHFULNESS_SCHEMA,
    LENGTHS,
    PLAN_SCHEMA,
    article_prompt,
    build_references,
    collect_claims,
    plan_prompt,
    render_markdown,
    valid_sentences,
)
from agent.generation import ModelServiceError, chat_json, gemini_json
from agent.mlops import metrics


class _MainModule:
    """Look up agent.api.main lazily: main imports this module at its end."""

    def __getattr__(self, name: str) -> Any:
        return getattr(importlib.import_module("agent.api.main"), name)


main: Any = _MainModule()


logger = logging.getLogger(__name__)


def _settings() -> Any:
    # Read through main so tests that replace main.get_settings also apply here.
    return main.get_settings()


router = APIRouter(tags=["articles"])
_jobs: dict[str, dict[str, Any]] = {}
_jobs_lock = threading.Lock()
# One article at a time keeps within the free model tier's per-minute token limits.
_run_lock = threading.Semaphore(1)
_cancelled: set[str] = set()


class ArticleCancelled(Exception):
    """The user stopped the job; it ends at the next step boundary."""


class ArticleRequest(BaseModel):
    topic: str = Field(min_length=3, max_length=300)
    # short ~1 question, standard ~3, report ~6: longer pieces research more
    # sub-questions, because an article can only be as long as its verified claims.
    length: Literal["short", "standard", "report"] = "standard"
    # Tone and audience only (e.g. "for high-school students"); never adds facts.
    instructions: str | None = Field(default=None, max_length=500)
    # Questions to research; when empty they are planned from the topic and length.
    questions: list[str] = Field(default_factory=list, max_length=8)
    # Build on an already checked answer of the session (used by the interface).
    answer_id: UUID | None = None
    # Reuse a session's uploaded documents (T0); a new empty session otherwise.
    session_id: UUID | None = None
    external_sources: list[Literal["scholarly", "reference", "web"]] = Field(
        default_factory=lambda: ["scholarly", "reference", "web"]  # type: ignore[arg-type]
    )
    # classic = documents only; external = chosen sources only; both = documents + sources.
    verification: Literal["classic", "external", "both"] = "both"
    correct_flagged: bool = True
    callback_url: str | None = Field(default=None, pattern=r"^https?://")


def _require_key(x_api_key: str | None) -> None:
    expected = getattr(_settings(), "automation_api_key", None)
    if expected and not (x_api_key and secrets.compare_digest(x_api_key, expected)):
        raise HTTPException(401, "Missing or invalid X-API-Key")


def _job_file(job_id: str) -> Path:
    return Path(_settings().data_dir) / "articles" / f"{job_id}.json"


def _update(job_id: str | None, **fields: Any) -> dict[str, Any]:
    if job_id is None:  # interface requests run without a job record
        return {}
    # Every progress update is a safe point to stop a cancelled job.
    if job_id in _cancelled and fields.get("status") not in {"failed", "cancelled", "completed"}:
        raise ArticleCancelled
    with _jobs_lock:
        job = _jobs[job_id]
        job.update(fields, updated_at=datetime.now(UTC).isoformat())
        snapshot: dict[str, Any] = json.loads(json.dumps(job, default=str))
    path = _job_file(job_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2), encoding="utf-8")
    return snapshot


def _verify_request(request: ArticleRequest) -> Any:
    if request.verification == "classic" or not request.external_sources:
        return main.VerifyRequest(mode="classic")
    return main.VerifyRequest(
        mode="custom",
        external_sources=list(request.external_sources),
        include_documents=request.verification == "both",
    )


def _plan(job_id: str | None, request: ArticleRequest, count: int) -> list[str]:
    """Ask the writer model for sub-questions that together cover the topic."""
    if count <= 0:
        return []
    if count == 1:
        return [request.topic]
    _update(job_id, step=f"Planning {count} research questions")
    settings = _settings()
    try:
        data = chat_json(
            api_base=settings.llm_api_base,
            api_key=main._chat_key(settings),
            model=settings.llm_model,
            model_fallbacks=main._writer_fallbacks(settings),
            system=plan_prompt(count),
            user=json.dumps(
                {"topic": request.topic, "instructions": request.instructions or ""},
                ensure_ascii=False,
            ),
            response_schema=PLAN_SCHEMA,
        )
    except ModelServiceError as exc:
        raise RuntimeError(f"Planning the research questions failed: {exc}") from exc
    questions = [
        " ".join(str(q).split())[:300]
        for q in data.get("questions", [])
        if isinstance(q, str) and len(q.strip()) > 5
    ]
    return list(dict.fromkeys(questions))[:count] or [request.topic]


def _research(
    job_id: str | None, request: ArticleRequest, session_id: UUID, questions: list[str]
) -> list[AnswerResponse]:
    """Draft, verify and (optionally) correct an answer for each question."""
    answers: list[AnswerResponse] = []
    for number, question in enumerate(questions, 1):
        label = f"question {number}/{len(questions)}"
        _update(job_id, step=f"Drafting {label}")
        draft = main.draft_answer(
            session_id,
            main.AnswerRequest(question=question, external_sources=list(request.external_sources)),
        )
        _update(job_id, step=f"Verifying {label}")
        answer = main.verify_answer(session_id, draft.audit_log_id, _verify_request(request))
        flagged = [s for s in answer.segments if s.verdict in {"unsupported", "contradicted"}]
        if request.correct_flagged and flagged:
            _update(job_id, step=f"Correcting {len(flagged)} flagged claim(s) in {label}")
            try:
                answer = main.correct_answer(session_id, answer.audit_log_id)
            except HTTPException as exc:
                # A failed correction keeps the verified answer; unsupported claims are
                # excluded from the article either way.
                logger.warning("Correction skipped for %s: %s", label, exc.detail)
        answers.append(answer)
    return answers


def _verifier_chain(writer_models: set[str]) -> list[str]:
    settings = _settings()
    excluded = {main._model_identity(name) for name in writer_models} | {""}
    candidates = [
        settings.verification_model or "",
        *(main._model_fallbacks(settings.verification_model_fallbacks) or []),
    ]
    return [n for n in dict.fromkeys(candidates) if main._model_identity(n) not in excluded]


def _write(request: ArticleRequest, claims: list[dict[str, Any]]) -> tuple[dict[str, Any], str]:
    settings = _settings()
    payload = {
        "topic": request.topic,
        "claims": [{"id": c["id"], "text": c["text"]} for c in claims],
    }
    try:
        with metrics.timed(metrics.LLM_LATENCY, role="article", model=settings.llm_model):
            article = chat_json(
                api_base=settings.llm_api_base,
                api_key=main._chat_key(settings),
                model=settings.llm_model,
                model_fallbacks=main._writer_fallbacks(settings),
                system=article_prompt(request.length, request.instructions),
                user=json.dumps(payload, ensure_ascii=False),
                response_schema=ARTICLE_SCHEMA,
            )
    except ModelServiceError as exc:
        metrics.LLM_ERRORS.labels("article", settings.llm_model).inc()
        raise RuntimeError(f"Article writing failed: {exc}") from exc
    return article, str(article.get("_model_used") or settings.llm_model)


def _ask_checker(chain: list[str], user: str) -> tuple[dict[str, Any], str]:
    """Try each verification model in turn, routing Gemini models to Gemini's API."""
    settings = _settings()
    errors: list[str] = []
    for model in chain:
        try:
            with metrics.timed(metrics.LLM_LATENCY, role="article_check", model=model):
                if model.startswith("gemini-"):
                    data = gemini_json(
                        api_key=getattr(settings, "gemini_api_key", None),
                        model=model,
                        system=FAITHFULNESS_PROMPT,
                        user=user,
                        response_schema=FAITHFULNESS_SCHEMA,
                    )
                else:
                    data = chat_json(
                        api_base=settings.llm_api_base,
                        api_key=main._chat_key(settings),
                        model=model,
                        system=FAITHFULNESS_PROMPT,
                        user=user,
                        response_schema=FAITHFULNESS_SCHEMA,
                    )
            return data, str(data.get("_model_used") or model)
        except ModelServiceError as exc:
            metrics.LLM_ERRORS.labels("article_check", model).inc()
            errors.append(f"{model}: {exc}")
    raise RuntimeError("Faithfulness check failed: " + "; ".join(errors)[:600])


def _check_faithfulness(
    sentences: list[dict[str, Any]], claims: dict[str, dict[str, Any]], writer_models: set[str]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str]:
    """Keep only sentences the independent checker finds fully entailed by their claims."""
    settings = _settings()
    chain = _verifier_chain(writer_models)
    if not chain:
        raise RuntimeError("Configure a VERIFICATION_MODEL different from the writer.")
    kept: list[dict[str, Any]] = []
    removed: list[dict[str, Any]] = []
    used: set[str] = set()
    size = max(1, int(getattr(settings, "verify_batch_size", 4))) * 2
    for offset in range(0, len(sentences), size):
        batch = sentences[offset : offset + size]
        items = [
            {
                "id": s["id"],
                "sentence": s["text"],
                "claims": [claims[c]["text"] for c in s["claim_ids"]],
            }
            for s in batch
        ]
        data, model = _ask_checker(chain, json.dumps({"items": items}, ensure_ascii=False))
        if main._model_identity(model) in {main._model_identity(m) for m in writer_models}:
            raise RuntimeError("The faithfulness check was routed to the writer model.")
        used.add(model)
        verdicts = {
            r["id"]: r
            for r in data.get("results", [])
            if isinstance(r, dict) and isinstance(r.get("id"), str)
        }
        for sentence in batch:
            verdict = verdicts.get(sentence["id"])
            if verdict and verdict.get("faithful") is True:
                kept.append(sentence)
            else:
                note = str((verdict or {}).get("notes") or "No verdict returned.")
                removed.append({**sentence, "reason": note[:300]})
    return kept, removed, ", ".join(sorted(used))


def _compose(
    job_id: str | None, request: ArticleRequest, answers: list[AnswerResponse]
) -> dict[str, Any]:
    claims, checked = collect_claims(answers)
    if not claims:
        raise RuntimeError(
            "No claim was independently verified as supported, so no article was written."
        )
    by_id = {c["id"]: c for c in claims}
    _update(job_id, step=f"Writing the article from {len(claims)} verified claims")
    article, writer = _write(request, claims)
    writer_models = {writer, _settings().llm_model or ""}
    writer_models |= {a.generation_model for a in answers}
    writer_models |= {a.correction_model or "" for a in answers}
    sentences, invalid = valid_sentences(article, set(by_id))
    _update(job_id, step=f"Checking {len(sentences)} sentences against their claims")
    kept, unfaithful, checker = _check_faithfulness(sentences, by_id, writer_models)
    if not kept:
        raise RuntimeError("Every article sentence failed the faithfulness check.")
    references, numbers = build_references(kept, by_id)
    title = " ".join(str(article.get("title") or request.topic).split())
    removed = invalid + unfaithful
    # The summary is not checked sentence by sentence, so it is only kept when every
    # body sentence passed.
    summary = " ".join(str(article.get("summary") or "").split()) if not removed else ""
    markdown = render_markdown(title, summary, kept, references, numbers)
    metrics.ARTICLE_SENTENCES.labels("kept").inc(len(kept))
    metrics.ARTICLE_SENTENCES.labels("removed").inc(len(removed))
    return {
        "title": title,
        "summary": summary,
        "length": request.length,
        "length_label": LENGTHS[request.length]["label"],
        "instructions": request.instructions or "",
        "markdown": markdown,
        "sentences": [{**s, "references": numbers[s["id"]]} for s in kept],
        "references": references,
        "removed_sentences": removed,
        "stats": {
            "questions": len(answers),
            "claims_checked": checked,
            "claims_supported": len(claims),
            "sentences_written": len(sentences) + len(invalid),
            "sentences_kept": len(kept),
            "sentences_removed": len(removed),
        },
        "models": {"writer": writer, "checker": checker},
        "answer_ids": [str(a.audit_log_id) for a in answers],
    }


def _notify(url: str, payload: dict[str, Any]) -> None:
    body = json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8")
    for attempt in range(3):
        try:
            request = Request(
                url,
                data=body,
                headers={"Content-Type": "application/json", "User-Agent": "astro-agent/0.1"},
                method="POST",
            )
            with urlopen(request, timeout=20):
                return
        except Exception:
            logger.warning("Article callback attempt %s failed", attempt + 1, exc_info=True)
            time.sleep(2**attempt)


def _run(job_id: str, request: ArticleRequest, session_id: UUID) -> None:
    with _run_lock:
        _update(job_id, status="running", step="Starting")
        try:
            answers: list[AnswerResponse] = []
            if request.answer_id:
                answer = main._load_answer(session_id, request.answer_id)
                if answer.stage == "draft":
                    raise RuntimeError("Verify this answer before writing an article from it.")
                answers.append(answer)
            target = LENGTHS[request.length]["questions"]
            questions = request.questions or _plan(job_id, request, target - len(answers))
            if answers:
                # Do not research the answer's own question twice.
                questions = [q for q in questions if q.casefold() != answers[0].question.casefold()]
            answers += _research(job_id, request, session_id, questions)
            result = _compose(job_id, request, answers)
            main._catalog().add_audit(
                session_id,
                "article_generated",
                {"job_id": job_id, "topic": request.topic, **result},
                datetime.now(UTC).isoformat(),
            )
            snapshot = _update(job_id, status="completed", step="Done", result=result)
            metrics.ARTICLES.labels("completed").inc()
        except ArticleCancelled:
            snapshot = _update(
                job_id, status="cancelled", step="Stopped", error="Stopped by the user."
            )
            metrics.ARTICLES.labels("cancelled").inc()
        except Exception as exc:
            detail = exc.detail if isinstance(exc, HTTPException) else str(exc)
            logger.warning("Article job %s failed: %s", job_id, detail)
            snapshot = _update(job_id, status="failed", error=str(detail)[:1000])
            metrics.ARTICLES.labels("failed").inc()
        finally:
            _cancelled.discard(job_id)
    if request.callback_url:
        _notify(request.callback_url, snapshot)


@router.post("/articles", status_code=202)
def start_article(
    request: ArticleRequest, x_api_key: str | None = Header(default=None)
) -> dict[str, Any]:
    """Start an article job; poll GET /articles/{job_id} or wait for the callback."""
    _require_key(x_api_key)
    return _start_job(request, request.session_id or uuid4(), "/articles")


def _start_job(request: ArticleRequest, session_id: UUID, base: str) -> dict[str, Any]:
    settings = _settings()
    if not settings.llm_api_base or not main._chat_key(settings) or not settings.llm_model:
        raise HTTPException(503, "Configure the answer and verification models first.")
    only_existing = bool(request.answer_id) and request.length == "short" and not request.questions
    has_documents = main._catalog().session_snapshot(session_id).get("document_count")
    if (
        not only_existing
        and request.verification != "external"
        and not has_documents
        and (request.verification == "classic" or not request.external_sources)
    ):
        raise HTTPException(
            422, "Classic verification needs a session_id whose session has uploaded documents."
        )
    if not only_existing and not has_documents and not request.external_sources:
        raise HTTPException(422, "Give a session_id with documents or choose external_sources.")
    job_id = str(uuid4())
    with _jobs_lock:
        _jobs[job_id] = {
            "job_id": job_id,
            "status": "queued",
            "step": "Waiting for the previous article to finish",
            "topic": request.topic,
            "length": request.length,
            "session_id": str(session_id),
            "created_at": datetime.now(UTC).isoformat(),
        }
    _update(job_id)
    threading.Thread(target=_run, args=(job_id, request, session_id), daemon=True).start()
    return {
        "job_id": job_id,
        "status": "queued",
        "session_id": str(session_id),
        "status_url": f"{base}/{job_id}",
        "downloads": {fmt: f"{base}/{job_id}/download?format={fmt}" for fmt in FORMATS},
    }


def _load_job(job_id: UUID) -> dict[str, Any]:
    with _jobs_lock:
        job = _jobs.get(str(job_id))
        if job:
            current: dict[str, Any] = json.loads(json.dumps(job, default=str))
            return current
    path = _job_file(str(job_id))
    if not path.is_file():
        raise HTTPException(404, "Article job not found")
    stored: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    if stored.get("status") in {"queued", "running"} and str(job_id) not in _jobs:
        stored.update(status="failed", error="The API restarted before this job finished.")
    return stored


def _with_links(job: dict[str, Any], base: str) -> dict[str, Any]:
    if job.get("status") == "completed":
        job["downloads"] = {fmt: f"{base}/{job['job_id']}/download?format={fmt}" for fmt in FORMATS}
    return job


def _download(job: dict[str, Any], fmt: str) -> Response:
    if job.get("status") != "completed" or not job.get("result"):
        raise HTTPException(409, "The article is not finished yet.")
    media, extension = FORMATS[fmt]
    content = export(job["result"], fmt, job.get("created_at"))
    return Response(
        content,
        media_type=media,
        headers={
            "Content-Disposition": f'attachment; filename="{filename(job["result"], extension)}"'
        },
    )


_FORMAT = Query(default="pdf", pattern="^(pdf|docx|md|html)$")


@router.get("/articles/{job_id}")
def article_status(job_id: UUID, x_api_key: str | None = Header(default=None)) -> dict[str, Any]:
    _require_key(x_api_key)
    return _with_links(_load_job(job_id), "/articles")


@router.get("/articles/{job_id}/download")
def article_download(
    job_id: UUID, format: str = _FORMAT, x_api_key: str | None = Header(default=None)
) -> Response:
    """The finished article as PDF, Word (docx), Markdown or HTML."""
    _require_key(x_api_key)
    return _download(_load_job(job_id), format)


# --- Interface (session-scoped, local-only like the rest of the session API) ----------
class SessionArticleRequest(BaseModel):
    answer_id: UUID | None = None
    topic: str | None = Field(default=None, max_length=300)
    length: Literal["short", "standard", "report"] = "standard"
    instructions: str | None = Field(default=None, max_length=500)


def _session_job(session_id: UUID, job_id: UUID) -> dict[str, Any]:
    job = _load_job(job_id)
    if job.get("session_id") != str(session_id):
        raise HTTPException(404, "Article job not found in this session")
    return job


@router.post("/sessions/{session_id}/articles", status_code=202)
def start_session_article(session_id: UUID, body: SessionArticleRequest) -> dict[str, Any]:
    """Start an article from a checked answer, reusing its sources and verification mode."""
    tiers: list[str] = []
    verification = "both"
    topic = body.topic or ""
    if body.answer_id:
        answer = main._load_answer(session_id, body.answer_id)
        if answer.stage == "draft":
            raise HTTPException(409, "Verify this answer before writing an article from it.")
        topic = topic or answer.question
        tiers = (
            list(answer.verification_sources)
            if answer.verification_mode == "custom"
            else main._requested_sources(answer.include_scholarly, answer.external_sources)
        )
        if answer.verification_mode == "classic" or not tiers:
            verification = "classic"
        elif answer.verification_mode == "custom" and not answer.verification_documents:
            verification = "external"
    if len(topic.strip()) < 3:
        raise HTTPException(422, "Give a topic or a checked answer to write about.")
    request = ArticleRequest(
        topic=topic.strip()[:300],
        length=body.length,
        instructions=body.instructions,
        answer_id=body.answer_id,
        external_sources=tiers,  # type: ignore[arg-type]
        verification=verification,  # type: ignore[arg-type]
    )
    return _start_job(request, session_id, f"/sessions/{session_id}/articles")


@router.get("/sessions/{session_id}/articles/{job_id}")
def session_article_status(session_id: UUID, job_id: UUID) -> dict[str, Any]:
    return _with_links(_session_job(session_id, job_id), f"/sessions/{session_id}/articles")


@router.get("/sessions/{session_id}/articles/{job_id}/download")
def session_article_download(session_id: UUID, job_id: UUID, format: str = _FORMAT) -> Response:
    return _download(_session_job(session_id, job_id), format)


@router.post("/sessions/{session_id}/answers/{audit_id}/article")
def article_from_answer(session_id: UUID, audit_id: UUID) -> dict[str, Any]:
    """Write a referenced article from one checked answer's supported claims.

    Used by the interface; like the rest of the session API it is local-only. It does
    no new research, so it costs only the writing and faithfulness-check requests.
    """
    answer = main._load_answer(session_id, audit_id)
    if answer.stage == "draft":
        raise HTTPException(409, "Verify this answer before writing an article from it.")
    request = ArticleRequest(topic=answer.question[:300] or "Article", external_sources=[])
    try:
        result = _compose(None, request, [answer])
    except RuntimeError as exc:
        raise HTTPException(422, str(exc)) from exc
    article_id = main._catalog().add_audit(
        session_id,
        "article_generated",
        {"answer_id": str(audit_id), "topic": request.topic, **result},
        datetime.now(UTC).isoformat(),
    )
    metrics.ARTICLES.labels("completed").inc()
    return {"article_id": str(article_id), **result}


def _cancel(job: dict[str, Any]) -> dict[str, Any]:
    if job.get("status") in {"queued", "running"}:
        _cancelled.add(str(job["job_id"]))
        job = {**job, "status": "cancelling", "step": "Stopping after the current step"}
    return job


@router.post("/articles/{job_id}/cancel")
def cancel_article(job_id: UUID, x_api_key: str | None = Header(default=None)) -> dict[str, Any]:
    """Stop an article job at its next step; already used requests are not refunded."""
    _require_key(x_api_key)
    return _cancel(_load_job(job_id))


@router.post("/sessions/{session_id}/articles/{job_id}/cancel")
def cancel_session_article(session_id: UUID, job_id: UUID) -> dict[str, Any]:
    return _cancel(_session_job(session_id, job_id))
