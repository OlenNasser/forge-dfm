from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import pytest

from backend.app.kernel.engine import analyze_mesh
from backend.app.schemas import CustomOverrides

REPO_ROOT = Path(__file__).resolve().parents[2]
SAMPLES_DIR = REPO_ROOT / "sample_parts"
PROFILES_CANDIDATES = [
    REPO_ROOT / "backend" / "app" / "data" / "process_profiles.json",
    REPO_ROOT / "process_profiles.json",
]


@pytest.fixture(scope="module")
def profiles_by_id() -> dict[str, dict[str, Any]]:
    """Load process profiles keyed by process ID."""
    profiles_path = next((p for p in PROFILES_CANDIDATES if p.exists()), None)
    assert profiles_path is not None, (
        "process_profiles.json not found in backend/app/data/ or repository root."
    )
    raw = json.loads(profiles_path.read_text(encoding="utf-8"))
    profiles = raw.get("profiles", raw) if isinstance(raw, dict) else raw
    return {p["id"]: p for p in profiles}


def _run_analysis(
    filename: str,
    profile: dict[str, Any],
    overrides: CustomOverrides | None = None,
) -> tuple[Any, float]:
    """Read a sample part, run analyze_mesh, and return (response, elapsed_seconds)."""
    part_path = SAMPLES_DIR / filename
    assert part_path.exists(), f"Sample part not found: {part_path}"
    file_bytes = part_path.read_bytes()

    start = time.perf_counter()
    response = analyze_mesh(
        file_bytes=file_bytes,
        filename=filename,
        profile=profile,
        overrides=overrides,
    )
    elapsed = time.perf_counter() - start
    return response, elapsed


def test_cnc_flip_bracket_without_flips_flags_undercut(
    profiles_by_id: dict[str, dict[str, Any]],
) -> None:
    profile = profiles_by_id["cnc_woodshop_3axis"]
    response, elapsed = _run_analysis(
        "01_cnc_flip_bracket.stl",
        profile,
        CustomOverrides(allow_flips=False),
    )

    defect_types = {d.defect_type for d in response.report.defects}
    assert "undercut" in defect_types
    assert elapsed < 5.0, f"Analysis took {elapsed:.2f}s (limit: 5.0s)"


def test_cnc_flip_bracket_with_flips_requires_one_flip(
    profiles_by_id: dict[str, dict[str, Any]],
) -> None:
    profile = profiles_by_id["cnc_woodshop_3axis"]
    response, elapsed = _run_analysis(
        "01_cnc_flip_bracket.stl",
        profile,
        CustomOverrides(allow_flips=True),
    )

    assert response.report.cnc_assessment is not None
    assert response.report.cnc_assessment.flips_required == 1
    assert "undercut" not in {d.defect_type for d in response.report.defects}
    assert elapsed < 5.0, f"Analysis took {elapsed:.2f}s (limit: 5.0s)"


def test_mold_enclosure_bad_draft_flags_draft_angle(
    profiles_by_id: dict[str, dict[str, Any]],
) -> None:
    profile = profiles_by_id["injection_molding"]
    response, elapsed = _run_analysis(
        "02_mold_enclosure_bad_draft.stl",
        profile,
    )

    defect_types = {d.defect_type for d in response.report.defects}
    assert "draft_angle" in defect_types
    assert elapsed < 5.0, f"Analysis took {elapsed:.2f}s (limit: 5.0s)"


def test_tpu_overhang_duct_flags_overhang_or_thin_wall(
    profiles_by_id: dict[str, dict[str, Any]],
) -> None:
    profile = profiles_by_id["fdm_tpu"]
    response, elapsed = _run_analysis(
        "04_tpu_overhang_duct.stl",
        profile,
    )

    defect_types = {d.defect_type for d in response.report.defects}
    assert defect_types & {"overhang", "thin_wall"}, (
        f"Expected 'overhang' or 'thin_wall' defect, got: {defect_types}"
    )
    assert elapsed < 5.0, f"Analysis took {elapsed:.2f}s (limit: 5.0s)"


def test_step_loading_works(
    profiles_by_id: dict[str, dict[str, Any]],
) -> None:
    # Warm up one-time OpenCASCADE/CadQuery import before timing per-part analysis.
    import cadquery  # noqa: F401

    profile = profiles_by_id["cnc_woodshop_3axis"]
    response, elapsed = _run_analysis(
        "01_cnc_flip_bracket.step",
        profile,
        CustomOverrides(allow_flips=True),
    )

    assert response.report.filename == "01_cnc_flip_bracket.step"
    assert response.report.triangle_count > 0
    assert response.mesh.vertex_count > 0
    assert response.mesh.face_count > 0
    assert len(response.mesh.vertices_b64) > 0
    assert len(response.mesh.faces_b64) > 0
    assert response.report.cnc_assessment is not None
    assert elapsed < 5.0, f"Analysis took {elapsed:.2f}s (limit: 5.0s)"
