"""FastAPI endpoints, including the SSE stream, with the real lifespan (offline backends)."""

import json

import pytest
from fastapi.testclient import TestClient

from travelplanner.api.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health_and_examples(client):
    h = client.get("/api/health").json()
    assert h["status"] == "ok" and h["mode"] in {"offline", "hybrid", "live"}
    assert len(client.get("/api/examples").json()) >= 3


def test_plan_endpoint_and_run_lookup(client):
    r = client.post(
        "/api/plan", json={"query": "Trip from Mumbai to Goa 2027-01-15 to 2027-01-18 for 2 adults, beaches"}
    )
    assert r.status_code == 200
    body = r.json()
    assert body["itinerary"]["lodging"] and body["metrics"]["tool_calls"] > 0
    assert client.get(f"/api/runs/{body['run_id']}").status_code == 200


def test_plan_validation(client):
    assert client.post("/api/plan", json={"query": "hi"}).status_code == 422


def test_stream_emits_trace_then_result(client):
    events = []
    with client.stream(
        "GET", "/api/plan/stream", params={"q": "From Pune to Dubai 2027-02-01 to 2027-02-04, shopping"}
    ) as s:
        event = None
        for line in s.iter_lines():
            if line.startswith("event:"):
                event = line.split(":", 1)[1].strip()
            elif line.startswith("data:") and event:
                events.append((event, json.loads(line.split(":", 1)[1])))
    kinds = [e for e, _ in events]
    assert kinds[-1] == "result" and kinds.count("trace") > 10
    assert events[-1][1]["itinerary"]["days"]


def test_graph_and_ui(client):
    assert "supervisor" in client.get("/api/graph").text
    assert "Multi-Agent Travel Planner" in client.get("/").text
