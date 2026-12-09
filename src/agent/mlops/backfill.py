"""Copy verified answers from the audit log into MLflow, without calling any model.

Every answer is already stored in the audit log with its claims, verifier verdicts
and notes. This replays those records into MLflow so they can be inspected there.
Answers already in MLflow (matched by audit log ID) are skipped, so it is safe to
run more than once.

    uv run python -m agent.mlops.backfill
"""

from __future__ import annotations

import json
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

from agent.config import get_settings
from agent.mlops.tracking import _mlflow, log_answer


def main() -> int:
    settings = get_settings()
    if settings.storage_backend != "sqlite":
        print("Backfill currently reads the SQLite catalog only.")
        return 1
    mlflow = _mlflow(settings)
    if mlflow is None:
        print("Set MLFLOW_TRACKING_URI and install the mlops extra first.")
        return 1
    existing = {
        str(run.data.tags["audit_log_id"])
        for run in mlflow.search_runs(
            filter_string="tags.kind = 'online_answer'", output_format="list"
        )
        if run.data.tags.get("audit_log_id")
    }
    database = Path(settings.data_dir) / "catalog.sqlite3"
    with closing(sqlite3.connect(database)) as db:
        rows = db.execute(
            "SELECT id, details, created_at FROM audit_log "
            "WHERE event = 'answer_verified' ORDER BY created_at"
        ).fetchall()
    logged = skipped = failed = 0
    for audit_id, details, created_at in rows:
        if audit_id in existing:
            skipped += 1
            continue
        if log_answer(settings, json.loads(details), audit_log_id=audit_id, created_at=created_at):
            logged += 1
        else:
            failed += 1
    print(
        f"Answers in audit log: {len(rows)} | logged: {logged} | already in MLflow: "
        f"{skipped} | failed: {failed}"
    )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
