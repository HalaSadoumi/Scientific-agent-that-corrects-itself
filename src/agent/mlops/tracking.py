"""Best-effort MLflow experiment tracking.

Tracking is off unless ``MLFLOW_TRACKING_URI`` is set and the optional ``mlops``
extra is installed (``uv sync --extra mlops``). A tracking failure never breaks
an answer or a benchmark: it is logged and skipped.

Only configuration, aggregate scores and model names are logged. Questions,
claims and evidence text are not sent to MLflow.
"""

from __future__ import annotations

import logging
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
) -> str | None:
    """Log one MLflow run and return its ID, or None when tracking is off or fails."""
    try:
        mlflow = _mlflow(settings)
        if mlflow is None:
            return None
        with mlflow.start_run(run_name=run_name, tags=tags or {}) as run:
            mlflow.log_params({key: str(value)[:500] for key, value in params.items()})
            mlflow.log_metrics({key: float(value) for key, value in metrics.items()})
            return str(run.info.run_id)
    except Exception:
        logger.warning("MLflow tracking failed; continuing without it", exc_info=True)
        return None


def answer_metrics(verdicts: Sequence[str]) -> dict[str, float]:
    """Aggregate claim verdicts into the scores tracked for each answer."""
    total = len(verdicts) or 1
    names = ("supported", "uncertain", "unsupported", "contradicted")
    counts = {name: list(verdicts).count(name) for name in names}
    return {
        "claims": float(len(verdicts)),
        **{f"{name}_claims": float(count) for name, count in counts.items()},
        "supported_ratio": counts["supported"] / total,
        "flag_ratio": (total - counts["supported"]) / total if verdicts else 0.0,
    }
