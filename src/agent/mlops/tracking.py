"""Best-effort MLflow experiment tracking.

Tracking is off unless ``MLFLOW_TRACKING_URI`` is set and the optional ``mlops``
extra is installed (``uv sync --extra mlops``). A tracking failure never breaks
an answer or a benchmark: it is logged and skipped.

Benchmark runs log configuration and scores only. Answer runs also attach a
claim-by-claim verification report (claims, verdicts, verifier notes and source
IDs) so verification can be inspected in the MLflow UI. Evidence passages
themselves are not uploaded. MLflow runs locally in Docker by default.
"""

from __future__ import annotations

import logging
import sys
from collections.abc import Sequence
from typing import Any

logger = logging.getLogger(__name__)


def _mlflow(settings: Any) -> Any | None:
    uri = getattr(settings, "mlflow_tracking_uri", None)
    if not uri:
        return None
    try:
        import mlflow
    except ImportError:
        logger.warning("MLFLOW_TRACKING_URI is set but mlflow is missing: uv sync --extra mlops")
        return None
    # MLflow prints an emoji when a run ends; a Windows cp1252 console cannot encode
    # it, which aborted end_run and left runs stuck as RUNNING.
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(errors="replace")
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(getattr(settings, "mlflow_experiment", "scientific-verification-agent"))
    return mlflow


def log_run(
    settings: Any,
    *,
    run_name: str,
    params: dict[str, Any],
    metrics: dict[str, float],
    tags: dict[str, str] | None = None,
    json_artifacts: dict[str, Any] | None = None,
    text_artifacts: dict[str, str] | None = None,
) -> str | None:
    """Log one MLflow run and return its ID, or None when tracking is off or fails."""
    try:
        mlflow = _mlflow(settings)
        if mlflow is None:
            return None
        with mlflow.start_run(run_name=run_name, tags=tags or {}) as run:
            mlflow.log_params({key: str(value)[:500] for key, value in params.items()})
            mlflow.log_metrics({key: float(value) for key, value in metrics.items()})
            for name, data in (json_artifacts or {}).items():
                mlflow.log_dict(data, name)
            for name, text in (text_artifacts or {}).items():
                mlflow.log_text(text, name)
            return str(run.info.run_id)
    except Exception:
        logger.warning("MLflow tracking failed; continuing without it", exc_info=True)
        return None


def answer_metrics(verdicts: Sequence[str]) -> dict[str, float]:
    """Aggregate claim verdicts into the scores tracked for each answer."""
    total = len(verdicts) - verdicts.count("unverified")
    names = ("supported", "uncertain", "unsupported", "contradicted", "unverified")
    counts = {name: list(verdicts).count(name) for name in names}
    return {
        "claims": float(len(verdicts)),
        **{f"{name}_claims": float(count) for name, count in counts.items()},
        "supported_ratio": counts["supported"] / total if total else 0.0,
        "flag_ratio": (total - counts["supported"]) / total if total else 0.0,
    }


def _cell(value: Any) -> str:
    return " ".join(str(value).split()).replace("|", "\\|")


def verification_report(details: dict[str, Any]) -> str:
    """Render an answer's claim checks as a Markdown table for the MLflow UI."""
    lines = [
        "# Verification report",
        "",
        f"**Question:** {_cell(details.get('question', ''))}",
        "",
        f"- Drafting model: `{details.get('generation_model', '?')}`",
        f"- Verification model: `{details.get('verification_model', '?')}`",
        f"- Independent verification: {details.get('independent_verification', True)}",
        f"- Retrieval route: `{details.get('retrieval_method', '?')}`",
        "",
        "| # | Verdict | Claim | Verifier notes | Draft cites | Verifier cites |",
        "|---|---|---|---|---|---|",
    ]
    for number, segment in enumerate(details.get("segments", []), 1):
        lines.append(
            f"| {number} | **{segment.get('verdict', '?')}** | {_cell(segment.get('text', ''))} "
            f"| {_cell(segment.get('verification_notes', ''))} "
            f"| {len(segment.get('citations', []))} "
            f"| {len(segment.get('verification_citations', []))} |"
        )
    return "\n".join(lines) + "\n"


def log_answer(
    settings: Any,
    details: dict[str, Any],
    *,
    audit_log_id: str,
    created_at: str,
    extra_metrics: dict[str, float] | None = None,
) -> str | None:
    """Log one verified answer, with its per-claim verification report, to MLflow."""
    segments = details.get("segments", [])
    scores = answer_metrics([str(segment.get("verdict", "")) for segment in segments])
    return log_run(
        settings,
        run_name=f"answer: {str(details.get('question', ''))[:60]}",
        params={
            "generation_model": details.get("generation_model", ""),
            "verification_model": details.get("verification_model", ""),
            "retrieval_method": details.get("retrieval_method", ""),
            "route_action": details.get("route_action", ""),
            "independent_verification": details.get("independent_verification", True),
        },
        metrics={
            **scores,
            "independent": 1.0 if details.get("independent_verification", True) else 0.0,
            "sources": float(len(details.get("sources", {}))),
            **(extra_metrics or {}),
        },
        tags={"kind": "online_answer", "audit_log_id": audit_log_id, "created_at": created_at},
        json_artifacts={
            "verification.json": {
                "question": details.get("question"),
                "claims": [
                    {
                        "claim": segment.get("text"),
                        "verdict": segment.get("verdict"),
                        "independent": segment.get("independent_verification"),
                        "verifier_model": segment.get("verification_model"),
                        "verifier_notes": segment.get("verification_notes"),
                        "draft_citations": segment.get("citations", []),
                        "verifier_citations": segment.get("verification_citations", []),
                    }
                    for segment in segments
                ],
            }
        },
        text_artifacts={"verification_report.md": verification_report(details)},
    )
