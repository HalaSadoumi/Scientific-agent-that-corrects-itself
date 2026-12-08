from types import SimpleNamespace

from fastapi.testclient import TestClient

from agent.api.main import app
from agent.mlops.tracking import answer_metrics, log_run


def test_metrics_endpoint_exposes_agent_metrics() -> None:
    client = TestClient(app)
    assert client.get("/health").status_code == 200
    response = client.get("/metrics")
    assert response.status_code == 200
    assert "agent_http_requests_total" in response.text
    assert 'route="/health"' in response.text


def test_answer_metrics_aggregates_verdicts() -> None:
    scores = answer_metrics(["supported", "supported", "uncertain", "contradicted"])
    assert scores["claims"] == 4
    assert scores["supported_ratio"] == 0.5
    assert scores["flag_ratio"] == 0.5
    assert scores["contradicted_claims"] == 1


def test_tracking_is_a_no_op_without_uri() -> None:
    settings = SimpleNamespace(mlflow_tracking_uri=None)
    assert log_run(settings, run_name="x", params={}, metrics={"a": 1.0}) is None
