from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cadquery as cq
import pytest

from backend.app import main

REPO_ROOT = Path(__file__).resolve().parents[2]
PROFILES_PATH = REPO_ROOT / "backend" / "app" / "data" / "process_profiles.json"


@pytest.fixture(autouse=True)
def fresh_ai_review_limit():
    """All tests look like one visitor, who would run out of hourly AI reviews partway through."""
    main._AI_RATE_LIMIT_BUCKETS.clear()


@pytest.fixture(scope="session")
def profiles() -> dict[str, dict[str, Any]]:
    raw = json.loads(PROFILES_PATH.read_text(encoding="utf-8"))
    return {p["id"]: p for p in raw["profiles"]}


@pytest.fixture
def step_bytes(tmp_path: Path):
    """Export a CadQuery workplane to STEP bytes."""

    def _export(part: cq.Workplane) -> bytes:
        path = tmp_path / "part.step"
        cq.exporters.export(part, str(path))
        return path.read_bytes()

    return _export
