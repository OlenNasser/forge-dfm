"""The redesign agent learns from the kernel, but the kernel always has the last word."""

from __future__ import annotations

import json

import cadquery as cq
import pytest
from fastapi.testclient import TestClient

from backend.app import main
from backend.app.agents import orchestrator
from backend.app.agents.llm_client import LLMClientError
from backend.app.kernel.engine import analyze_trimesh
from backend.app.kernel.loader import load_cad_mesh


def _reply(radius):
    return {"patch_ops": [{"op": "fillet_internal_corners", "radius_mm": radius}] if radius else []}


@pytest.fixture
def part(step_bytes):
    # The 8 mm pocket cannot take a radius of 4 mm or more
    block = cq.Workplane().box(60, 40, 20)
    return step_bytes(block.faces(">Z").workplane().rect(30, 8).cutBlind(-8))


@pytest.fixture
def engineer(monkeypatch, profiles, part):
    """Run Agent 2 with scripted replies; returns the result and the prompts it was given."""

    def run(*replies, max_attempts=3):
        prompts, queue = [], list(replies)

        def fake(**call):
            prompts.append(call["user_prompt"])
            answer = queue.pop(0)
            if isinstance(answer, Exception):
                raise answer
            return answer

        monkeypatch.setattr(orchestrator, "generate_json", fake)
        mesh, profile = load_cad_mesh(part, "part.step"), profiles["cnc_metal_3axis"]
        baseline = analyze_trimesh(mesh, "part.step", profile, None, include_mesh=False).report
        result = orchestrator.run_redesign_engineer(
            mesh, "part.step", profile, None, baseline, part, max_attempts=max_attempts
        )
        return result.loop, prompts

    return run


def _statuses(loop):
    return [a.status for a in loop.attempts]


def test_a_failed_fix_is_explained_and_retried(engineer):
    loop, prompts = engineer(_reply(30), _reply(3.2))
    assert _statuses(loop) == ["failed", "verified"]
    assert loop.best_ops[0].radius_mm == 3.2
    assert loop.attempts[0].reason and loop.attempts[0].reason in prompts[1]


def test_success_stops_the_loop(engineer):
    loop, prompts = engineer(_reply(3.2))
    assert _statuses(loop) == ["verified"] and len(prompts) == 1


def test_attempts_are_limited(engineer):
    loop, prompts = engineer(_reply(30), _reply(29), _reply(28), _reply(3.2), max_attempts=3)
    assert _statuses(loop) == ["failed"] * 3 and len(prompts) == 3
    assert loop.best is None


def test_retries_are_off_by_default(engineer, monkeypatch):
    monkeypatch.delenv("FORGEDFM_FIX_ATTEMPTS", raising=False)
    loop, prompts = engineer(_reply(30), max_attempts=None)
    assert _statuses(loop) == ["failed"] and len(prompts) == 1


def test_repeating_the_same_fix_ends_the_loop(engineer):
    loop, prompts = engineer(_reply(30), _reply(30), max_attempts=5)
    assert len(prompts) == 2 and "already tried" in loop.attempts[-1].reason


def test_the_model_may_give_up(engineer):
    loop, prompts = engineer(_reply(30), _reply(None), max_attempts=5)
    assert len(prompts) == 2 and loop.best is None


def test_an_unusable_first_answer_can_be_corrected(engineer):
    loop, _ = engineer({"patch_ops": [{"op": "exec", "code": "x"}]}, _reply(3.2))
    assert _statuses(loop) == ["failed", "verified"]


def test_losing_the_model_during_a_retry_keeps_the_review(engineer):
    loop, _ = engineer(_reply(30), LLMClientError("spending limit"))
    assert _statuses(loop) == ["failed"]


# --- Streaming --------------------------------------------------------------------------------


def _stream(client, body):
    response = client.post("/api/ai-review/stream", json=body)
    lines = [m[6:] for m in response.text.split("\n\n") if m.startswith("data: ")]
    return response, [json.loads(line) for line in lines]


@pytest.fixture
def uploaded(part):
    main._REVIEW_CACHE.clear()
    with TestClient(main.app) as client:
        mesh_id = client.post("/api/upload", files={"file": ("part.step", part)}).json()["mesh_id"]
        yield client, {"mesh_id": mesh_id, "process_id": "cnc_metal_3axis"}
    main._REVIEW_CACHE.clear()


def test_stream_shows_each_attempt_then_the_review(uploaded, monkeypatch):
    monkeypatch.setenv("FORGEDFM_FIX_ATTEMPTS", "3")
    replies = [_reply(30), _reply(3.2), {}]
    monkeypatch.setattr(orchestrator, "generate_json_with_tools", lambda **_: {})
    monkeypatch.setattr(orchestrator, "generate_json", lambda **_: replies.pop(0))
    client, body = uploaded
    _, events = _stream(client, body)
    steps = [e.get("stage", e["type"]) for e in events]
    assert steps == ["strategist", "engineer", "attempt", "attempt", "critic", "result"]
    review = events[-1]["review"]
    assert [a["status"] for a in review["fix_attempts"]] == ["failed", "verified"]
    assert review["verified_patch"]["patched_score"] > review["verified_patch"]["baseline_score"]
    # Repeating it needs no model at all
    _, again = _stream(client, body)
    assert [e["type"] for e in again] == ["result"]


def test_stream_reports_errors(uploaded, monkeypatch):
    def broken(**_):
        raise LLMClientError("The AI review has reached its spending limit for today.")

    monkeypatch.setattr(orchestrator, "generate_json_with_tools", broken)
    client, body = uploaded
    _, events = _stream(client, body)
    assert events[-1]["type"] == "error" and "spending limit" in events[-1]["detail"]
    response, _ = _stream(client, {**body, "mesh_id": "nope"})
    assert response.status_code == 404


def test_slow_reviews_keep_the_connection_alive(uploaded, monkeypatch):
    import time

    def slow(**_):
        time.sleep(0.3)
        raise LLMClientError("done")

    monkeypatch.setattr(main, "STREAM_PING_SECONDS", 0.05)
    monkeypatch.setattr(orchestrator, "generate_json_with_tools", slow)
    client, body = uploaded
    response, _ = _stream(client, body)
    assert ": still working" in response.text
