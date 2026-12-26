"""Bugs found by using the website: file names, sample presets, slider defaults, blocked requests."""

from __future__ import annotations

import io
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import unquote

import cadquery as cq
import pytest
from fastapi.testclient import TestClient

from backend.app import main


@pytest.fixture
def client():
    main.MESH_CACHE.clear()
    with TestClient(main.app) as test_client:
        yield test_client
    main.MESH_CACHE.clear()


def _upload(client, data: bytes, name: str):
    return client.post("/api/upload", files={"file": (name, data)})


@pytest.mark.parametrize("name", ["零件（1）.step", "Gehäuse é.step"])
def test_non_english_file_names_open_and_download(client, monkeypatch, step_bytes, name):
    # A server whose output goes to a file or service on Windows cannot print these characters
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(io.BytesIO(), encoding="ascii"))
    response = _upload(client, step_bytes(cq.Workplane().box(10, 10, 10)), name)
    assert response.status_code == 200, response.text
    download = client.get(f"/api/download-step/{response.json()['mesh_id']}")
    assert download.status_code == 200
    assert unquote(download.headers["content-disposition"]).endswith(f"patched_{name}")


def test_samples_have_distinct_labels_and_matching_processes(client):
    samples = client.get("/api/samples").json()["samples"]
    labels = [s["label"] for s in samples]
    assert len(set(labels)) == len(labels)
    # STEP parts come first and say so at the start, because only they can be repaired
    kinds = [label.split(" · ")[0] for label in labels]
    assert set(kinds) == {"STEP", "STL"} and kinds == sorted(kinds)
    process = {Path(s["filename"]).stem: s["recommended_process"] for s in samples}
    assert process["04_tpu_overhang_duct"] == "fdm_tpu"
    assert process["05_5axis_impeller_housing"] == "cnc_metal_5axis"


def test_every_slider_can_sit_on_its_default(client):
    """A browser snaps a slider to its steps, so an off-step default shows one value and uses another."""
    for profile in client.get("/api/profiles").json()["profiles"]:
        for slider in profile["customizable_sliders"]:
            steps = (slider["default"] - slider["min"]) / slider["step"]
            assert steps == pytest.approx(round(steps)), (profile["id"], slider["key"])
            assert slider["min"] <= slider["default"] <= slider["max"]


def test_a_running_ai_review_does_not_block_the_site(client, monkeypatch, step_bytes):
    mesh_id = _upload(client, step_bytes(cq.Workplane().box(10, 10, 10)), "a.step").json()["mesh_id"]
    started, finish = threading.Event(), threading.Event()

    def slow_review(**_kwargs):
        started.set()
        finish.wait(20)
        raise ValueError("stopped")

    monkeypatch.setattr(main, "run_ai_review_board", slow_review)
    body = {"mesh_id": mesh_id, "process_id": "fdm_pla"}
    review = threading.Thread(target=lambda: client.post("/api/ai-review", json=body))
    review.start()
    answered = []
    try:
        assert started.wait(10)
        analysis = threading.Thread(
            target=lambda: answered.append(client.post("/api/analyze", json=body).status_code)
        )
        analysis.start()
        analysis.join(10)
        assert answered == [200]
    finally:
        finish.set()
        review.join()


def test_small_parts_keep_a_usable_volume(client, step_bytes):
    data = _upload(client, step_bytes(cq.Workplane().box(0.7, 0.7, 0.7)), "tiny.step").json()
    assert data["volume_cm3"] == pytest.approx(0.000343)


def test_missing_local_model_is_reported_not_an_error(monkeypatch):
    monkeypatch.setenv("LOCAL_LLM_BASE_URL", "http://127.0.0.1:9/v1")
    response = TestClient(main.app).get("/api/local-model")
    assert response.status_code == 200 and response.json() == {"available": False}


def test_running_local_model_is_found(monkeypatch):
    class Models(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"object": "list", "data": []}')

        def log_message(self, *_args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Models)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        monkeypatch.setenv("LOCAL_LLM_BASE_URL", f"http://127.0.0.1:{server.server_port}/v1")
        assert TestClient(main.app).get("/api/local-model").json() == {"available": True}
    finally:
        server.shutdown()
