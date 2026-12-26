"""The website must never be able to spend more on Gemini than its owner allows."""

from __future__ import annotations

from types import SimpleNamespace

import cadquery as cq
import pytest
from fastapi.testclient import TestClient

from backend.app import main
from backend.app.agents import budget, llm_client
from backend.app.agents.patch_runner import TOO_SLOW
from backend.app.schemas import AIReviewResponse, FixAttempt

MODEL = "gemini-helium"


@pytest.fixture(autouse=True)
def ledger(monkeypatch, tmp_path):
    monkeypatch.setenv("FORGEDFM_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("FORGEDFM_AI_DAILY_CAD", "1")
    monkeypatch.setenv("FORGEDFM_AI_MONTHLY_CAD", "3")
    monkeypatch.setenv("GEMINI_MODEL", MODEL)
    monkeypatch.setenv("FORGEDFM_USD_TO_CAD", "1")
    return tmp_path / "ai_spending.json"


class FakeGemini:
    def __init__(self, usage=None, error=None):
        self.calls, self.usage, self.error = 0, usage, error
        self.models = self

    def generate_content(self, **_kwargs):
        self.calls += 1
        if self.error:
            raise self.error
        return SimpleNamespace(text='{"ok": 1}', usage_metadata=self.usage)


def _usage(prompt, answer, thinking=0):
    return SimpleNamespace(
        prompt_token_count=prompt, candidates_token_count=answer, thoughts_token_count=thinking
    )


def _ask(monkeypatch, fake):
    monkeypatch.setattr(llm_client, "_get_gemini_client", lambda: fake)
    return llm_client.generate_json("cloud", "system", "user")


def test_real_cost_includes_thinking(monkeypatch):
    _ask(monkeypatch, FakeGemini(_usage(100_000, 10_000, 20_000)))
    assert budget.spent_cad()[0] == pytest.approx(0.15 + 30_000 * 7.5 / 1e6)


def test_calls_stop_before_the_daily_cap(monkeypatch):
    fake = FakeGemini(_usage(0, 12_000))  # each call costs its worst case, 0.09
    with pytest.raises(llm_client.LLMClientError, match="limit for today"):
        for _ in range(50):
            _ask(monkeypatch, fake)
    assert 0 < fake.calls < 12
    assert budget.spent_cad()[0] <= 1


def test_monthly_cap_counts_earlier_days(monkeypatch, ledger):
    month = budget._today()[:7]
    ledger.write_text(f'{{"{month}-00": 2.99, "2001-01-01": 500}}')
    fake = FakeGemini(_usage(1, 1))
    with pytest.raises(llm_client.LLMClientError, match="this month"):
        _ask(monkeypatch, fake)
    assert fake.calls == 0


def test_failed_calls_stay_counted(monkeypatch):
    with pytest.raises(llm_client.LLMClientError):
        _ask(monkeypatch, FakeGemini(error=TimeoutError("slow")))
    assert budget.spent_cad()[0] > 0


def test_unreadable_record_stops_spending(monkeypatch, ledger):
    ledger.write_text("not json")
    fake = FakeGemini(_usage(1, 1))
    with pytest.raises(llm_client.LLMClientError, match="paused"):
        _ask(monkeypatch, fake)
    assert fake.calls == 0


def test_unknown_models_are_not_assumed_cheap():
    assert budget.cost_cad("some-new-model", 1000, 1000) > budget.cost_cad(MODEL, 1000, 1000)


def test_repeating_a_review_is_free(monkeypatch, step_bytes):
    runs = []

    def fake_board(**kwargs):
        runs.append(kwargs["user_notes"])
        return AIReviewResponse(mode_used="cloud", model_name="m", elapsed_ms=1)

    monkeypatch.setattr(main, "run_ai_review_board", fake_board)
    main._REVIEW_CACHE.clear()
    client = TestClient(main.app)
    with client:
        part = step_bytes(cq.Workplane().box(10, 10, 10))
        ids = [
            client.post("/api/upload", files={"file": (n, part)}).json()["mesh_id"] for n in ("a.step", "b.step")
        ]
        for mesh_id, notes in ((ids[0], "x"), (ids[1], "x"), (ids[0], "y")):
            body = {"mesh_id": mesh_id, "process_id": "fdm_pla", "user_notes": notes}
            assert client.post("/api/ai-review", json=body).status_code == 200
        too_long = {"mesh_id": ids[0], "process_id": "fdm_pla", "user_notes": "x" * 501}
        assert client.post("/api/ai-review", json=too_long).status_code == 422
    assert runs == ["x", "y"]
    main._REVIEW_CACHE.clear()


def test_a_fix_that_ran_out_of_time_is_tried_again(monkeypatch, step_bytes):
    runs = []

    def fake_board(**_):
        runs.append(1)
        slow = FixAttempt(number=1, fix="Add 1.5° draft", status="failed", reason=TOO_SLOW)
        return AIReviewResponse(mode_used="cloud", model_name="m", elapsed_ms=1, fix_attempts=[slow])

    monkeypatch.setattr(main, "run_ai_review_board", fake_board)
    main._REVIEW_CACHE.clear()
    with TestClient(main.app) as client:
        part = step_bytes(cq.Workplane().box(10, 10, 10))
        mesh_id = client.post("/api/upload", files={"file": ("a.step", part)}).json()["mesh_id"]
        for _ in range(2):
            body = {"mesh_id": mesh_id, "process_id": "fdm_pla"}
            assert client.post("/api/ai-review", json=body).status_code == 200
    assert len(runs) == 2
    assert not main._REVIEW_CACHE


def test_visitors_cannot_fake_their_address(monkeypatch):
    request = SimpleNamespace(
        headers={"x-forwarded-for": "1.1.1.1, 203.0.113.9:51234"}, client=SimpleNamespace(host="10.0.0.1")
    )
    assert main._client_ip(request) == "10.0.0.1"
    monkeypatch.setattr(main, "TRUST_PROXY", True)
    assert main._client_ip(request) == "203.0.113.9"


def test_oversized_uploads_are_refused(monkeypatch):
    monkeypatch.setattr(main, "MAX_UPLOAD_MB", 0)
    response = TestClient(main.app).post("/api/upload", files={"file": ("a.stl", b"x" * 10)})
    assert response.status_code == 413
