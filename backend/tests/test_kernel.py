from __future__ import annotations

import json
import math
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from backend.app.agents import orchestrator, patch_runner
from backend.app.agents.patch_runner import (
    describe_patch_ops,
    parse_patch_ops,
    try_apply_cadquery_patch,
)
from backend.app.kernel.engine import analyze_mesh, analyze_trimesh, get_orientation_matrix
from backend.app.kernel.loader import load_cad_mesh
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


def _zero_draft_enclosure(with_side_lug: bool = False) -> Any:
    """Open-top 80 x 60 x 30 mm shell with vertical walls and an internal boss."""
    import cadquery as cq

    part = cq.Workplane().box(80, 60, 30, centered=(True, True, False)).faces(">Z").shell(-3.0)
    part = part.union(cq.Workplane(origin=(0, 0, 2)).circle(4).extrude(16))
    if with_side_lug:
        lug = cq.Workplane().box(10, 14, 5, centered=(False, True, False))
        part = part.union(lug.translate((39, 0, 12)))
    return part


@pytest.mark.parametrize("with_side_lug", [False, True], ids=["enclosure", "with-side-lug"])
@pytest.mark.parametrize("build_axis", ["AUTO", "X"])
def test_add_draft_patch_improves_zero_draft_enclosure(
    profiles_by_id: dict[str, dict[str, Any]],
    tmp_path: Path,
    build_axis: str,
    with_side_lug: bool,
) -> None:
    import cadquery as cq

    part = _zero_draft_enclosure(with_side_lug)
    if build_axis == "X":
        part = part.rotate((0, 0, 0), (0, 1, 0), 90)  # opening now faces +X
    part = part.translate((100, 50, 20))
    step_path = tmp_path / "enclosure.step"
    cq.exporters.export(part, str(step_path))
    step_bytes = step_path.read_bytes()

    profile = profiles_by_id["injection_molding"]
    overrides = CustomOverrides(build_axis=build_axis)
    mesh = load_cad_mesh(step_bytes, "enclosure.step")
    baseline = analyze_trimesh(mesh, "enclosure.step", profile, overrides).report
    assert "draft_angle" in {d.defect_type for d in baseline.defects}

    result = try_apply_cadquery_patch(
        step_bytes=step_bytes,
        patch_action={"op": "add_draft", "angle_deg": 1.5},
        filename="enclosure.step",
        profile=profile,
        overrides=overrides,
        baseline_report=baseline,
        orient_mat=get_orientation_matrix(mesh, build_axis, False, profile, overrides),
    )

    # None would mean a geometry guard rejected the patch or DFM did not improve
    assert result is not None
    report = result["patched_report"]
    assert report.manufacturability_score > baseline.manufacturability_score
    assert (
        report.formative_assessment.draft_compliance_pct
        > baseline.formative_assessment.draft_compliance_pct + 50
    )
    assert not {"negative_draft", "undercut"} & (
        {d.defect_type for d in report.defects} - {d.defect_type for d in baseline.defects}
    )

    patched_path = tmp_path / "patched.step"
    patched_path.write_bytes(result["patched_step_bytes"])
    patched = cq.importers.importStep(str(patched_path))
    assert patched.solids().size() == 1
    assert patched.val().isValid()
    assert patched.val().Volume() == pytest.approx(part.val().Volume(), rel=0.10)
    before, after = part.val().BoundingBox(), patched.val().BoundingBox()
    assert (after.center - before.center).Length < 0.5  # still where the user modelled it


@pytest.mark.parametrize(("requested", "applied"), [(1.5, 1.5), (0.1, 0.5), (45, 5.0)])
def test_add_draft_angle_is_clamped(requested: float, applied: float) -> None:
    ops = parse_patch_ops([{"op": "add_draft", "angle_deg": requested}])
    assert [op.model_dump() for op in ops] == [{"op": "add_draft", "angle_deg": applied}]
    assert describe_patch_ops(ops) == f"result = apply_mold_draft(part, {applied:g})"


@pytest.mark.parametrize(
    "action",
    [
        {"op": "add_draft"},
        {"op": "add_draft", "angle_deg": "1.5"},
        {"op": "add_draft", "angle_deg": float("nan")},
        {"op": "add_draft", "angle_deg": 1.5, "code": "import os"},
    ],
)
def test_malformed_add_draft_is_rejected(action: dict[str, Any]) -> None:
    assert parse_patch_ops([action]) == []


def test_walls_occ_cannot_draft_do_not_block_the_others() -> None:
    """Walls blending into a rounded edge are refused by OCC; the boss and other walls still draft."""
    part = _zero_draft_enclosure().edges("<Z and |X").fillet(2.0)
    solid = part.solids().val()
    min_nz = math.sin(math.radians(1.5)) * 0.98
    candidates = patch_runner._draft_candidates(solid, min_nz)
    bb = solid.BoundingBox()
    _, accepted = patch_runner._start_draft(
        solid, candidates, math.radians(1.5), bb.zmax, bb.zmin
    )
    assert 0 < len(accepted) < len(candidates)  # OCC really refuses some of these

    drafted = patch_runner.apply_mold_draft(part, 1.5).solids().val()
    assert drafted.isValid()
    remaining = patch_runner._draft_candidates(drafted, min_nz)
    assert len(remaining) < len(candidates)


@pytest.mark.parametrize(
    ("process_id", "defect_type", "allowed"),
    [
        ("injection_molding", "draft_angle", True),
        ("die_casting", "draft_angle", True),
        ("injection_molding", "thin_wall", False),
        ("cnc_metal_3axis", "draft_angle", False),
        ("aluminum_extrusion", "draft_angle", False),
    ],
)
def test_agent_draft_action_is_only_used_for_molded_draft_defects(
    process_id: str, defect_type: str, allowed: bool
) -> None:
    action = {"op": "add_draft", "angle_deg": 1.5}
    report = SimpleNamespace(defects=[SimpleNamespace(defect_type=defect_type)])
    ops = orchestrator._collect_patch_ops({"patch_action": action}, process_id, report)
    assert [op.model_dump() for op in ops] == ([action] if allowed else [])


def test_api_returns_draft_angle_and_snippet(monkeypatch: pytest.MonkeyPatch) -> None:
    from fastapi.testclient import TestClient

    from backend.app.main import app

    action = {"op": "add_draft", "angle_deg": 1.5}
    monkeypatch.setattr(orchestrator, "generate_json_with_tools", lambda **_: {})
    monkeypatch.setattr(orchestrator, "generate_json", lambda **_: {"patch_action": action})
    step_bytes = (SAMPLES_DIR / "02_mold_enclosure_bad_draft.step").read_bytes()
    with TestClient(app) as client:
        upload = client.post("/api/upload", files={"file": ("part.step", step_bytes)}).json()
        response = client.post(
            "/api/ai-review",
            json={"mesh_id": upload["mesh_id"], "process_id": "injection_molding", "mode": "local"},
        )
    patch = response.json()["verified_patch"]
    assert patch["patch_ops"] == [action]
    assert patch["cadquery_code"] == "result = apply_mold_draft(part, 1.5)"
