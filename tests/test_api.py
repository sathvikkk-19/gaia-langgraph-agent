"""Offline API and SSE streaming tests for the FastAPI web server."""

from __future__ import annotations

from fastapi.testclient import TestClient

import server


def test_index_and_health_endpoints() -> None:
    client = TestClient(server.app)

    home = client.get("/")
    assert home.status_code == 200
    assert "LangGraph Task Solver" in home.text
    assert "live-timer" in home.text
    assert "loading-spinner" in home.text
    assert "github.com" not in home.text
    assert "Visit <a href=\"/terms\">Terms and Conditions</a> to learn more about the types of questions you can ask." in home.text

    health = client.get("/api/health")
    assert health.status_code == 200
    body = health.json()
    assert body["status"] == "ok"
    assert "gemini_model" in body
    assert "hf_embedding_model" in body
    assert "custom_domain" in body

    privacy = client.get("/privacy")
    assert privacy.status_code == 200
    assert "Privacy Policy" in privacy.text

    terms = client.get("/terms")
    assert terms.status_code == 200
    assert "Terms" in terms.text

    favicon = client.get("/favicon.ico")
    assert favicon.status_code == 200
    assert "<svg" in favicon.text

    specular = client.get("/static/specular.js")
    assert specular.status_code == 200
    assert "webgl2" in specular.text


def test_solve_stream_sse_events(monkeypatch) -> None:
    def fake_stream_task_events(**_kwargs):
        yield {
            "event": "node_update",
            "data": {"node": "planner", "plan": "1. Compute 2+2", "steps_total": 0, "tool_calls_total": []},
        }
        yield {
            "event": "node_update",
            "data": {"node": "verifier", "final_answer": "4", "steps_total": 1, "tool_calls_total": []},
        }
        yield {
            "event": "complete",
            "data": {
                "answer": "4",
                "plan": "1. Compute 2+2",
                "tool_calls": [],
                "steps": 1,
                "latency_sec": 0.12,
                "thread_id": "test-sse",
                "trace_log": "done",
            },
        }

    monkeypatch.setattr(server, "build_agent_graph", lambda: object())
    monkeypatch.setattr(server, "stream_task_events", fake_stream_task_events)

    client = TestClient(server.app)
    with client.stream(
        "POST",
        "/api/solve/stream",
        data={"question": "What is 2+2?", "exact_mode": "true", "thread_id": "test-sse"},
    ) as resp:
        assert resp.status_code == 200
        text = "".join(resp.iter_text())

    assert "event: run_started" in text
    assert "event: node_update" in text
    assert "event: complete" in text
    assert '"answer": "4"' in text
