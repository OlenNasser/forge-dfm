"""Regression tests for the declarative patch pipeline and API exposure."""

from __future__ import annotations

import inspect
from types import SimpleNamespace

import cadquery as cq
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.app.agents import orchestrator, patch_runner, patch_worker
from backend.app.agents.patch_runner import parse_patch_ops, try_apply_patch
from backend.app.kernel.engine import analyze_trimesh, get_orientation_matrix
from backend.app.kernel.loader import load_cad_mesh
from backend.app.main import app
from backend.app.schemas import CustomOverrides

FILLET = {"op": "fillet_internal_corners", "radius_mm": 3.2}


def _pocket_block(x_offset: float = 0.0) -> cq.Workplane:
    """80 x 50 x 40 block with a sharp-cornered pocket, placed away from the CAD origin."""
    return (
        cq.Workplane("YZ").box(50, 40, 80)
        .faces(">X").workplane().rect(30, 20).cutBlind(-25)
        .translate((100 + x_offset, 200, 300))
    )


def _bounds(data: bytes, tmp_path) -> list[float]:
    path = tmp_path / "bounds.step"
    path.write_bytes(data)
    bb = cq.Compound.makeCompound(cq.importers.importStep(str(path)).vals()).BoundingBox()
    return [bb.xmin, bb.xmax, bb.ymin, bb.ymax, bb.zmin, bb.zmax]


def _apply(data, profile, overrides, ops=None):
    mesh = load_cad_mesh(data, "part.step")
    axis = overrides.build_axis if overrides else "AUTO"
    flip = overrides.flip_part if overrides else False
    baseline = analyze_trimesh(mesh, "part.step", profile, overrides, include_mesh=False).report
    result = try_apply_patch(
        step_bytes=data,
        ops=parse_patch_ops(ops or [FILLET]),
        filename="part.step",
        profile=profile,
        overrides=overrides,
        baseline_report=baseline,
        orient_mat=get_orientation_matrix(mesh, axis, flip, profile, overrides),
    )
    return baseline, result


# --- Untrusted model output -------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw",
    [
        "m = cq.occ_impl.exporters.os\nm.system('echo pwned')",
        ["result = part"],
        [{"op": "exec", "code": "import os"}],
        [{"op": "main", "job_path": "x"}],
        [{**FILLET, "code": "import os"}],
        [{**FILLET, "radius_mm": "3.2"}],
        [{**FILLET, "radius_mm": 0}],
        [{**FILLET, "radius_mm": float("nan")}],
        [{**FILLET, "radius_mm": float("inf")}],
        [FILLET, {"op": "unknown"}],
        [FILLET] * 5,
        FILLET,
        [],
        None,
    ],
)
def test_anything_but_known_operations_is_rejected(raw):
    assert parse_patch_ops(raw) == []


def test_known_operation_is_accepted():
    (op,) = parse_patch_ops([FILLET])
    assert op.model_dump() == FILLET


def test_no_dynamic_code_execution_in_patch_path():
    for module in (patch_runner, patch_worker, orchestrator):
        source = inspect.getsource(module)
        assert "exec(" not in source
        assert "eval(" not in source


def test_worker_gets_no_secrets(monkeypatch, profiles, step_bytes):
    monkeypatch.setenv("GEMINI_API_KEY", "test-secret-value")
    seen = {}

    def fake_run(cmd, **kwargs):
        seen.update(cmd=cmd, **kwargs)
        return SimpleNamespace(returncode=1, stdout="", stderr="stopped")

    monkeypatch.setattr(patch_runner.subprocess, "run", fake_run)
    _apply(step_bytes(_pocket_block()), profiles["cnc_metal_3axis"], None)
    assert "GEMINI_API_KEY" not in seen["env"]
    assert "test-secret-value" not in str(seen["env"])
    assert "-I" in seen["cmd"]
    assert seen["timeout"] == patch_runner.WORKER_TIMEOUT_S


# --- Patching ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "overrides",
    [CustomOverrides(build_axis="X"), CustomOverrides(build_axis="X", flip_part=True), None],
    ids=["manual-x", "manual-x-flipped", "auto"],
)
def test_patch_keeps_cad_frame_and_analysis_orientation(profiles, step_bytes, tmp_path, overrides):
    data = step_bytes(_pocket_block())
    baseline, result = _apply(data, profiles["cnc_metal_3axis"], overrides)

    assert result is not None, "fillet patch should verify"
    report = result["patched_report"]
    # Analysed in the same orientation as the baseline: the axis is applied once, not twice
    assert report.bounding_box_mm == pytest.approx(baseline.bounding_box_mm, abs=0.05)
    assert report.manufacturability_score > baseline.manufacturability_score
    # The downloadable STEP stays where the user modelled it
    np.testing.assert_allclose(
        _bounds(result["patched_step_bytes"], tmp_path), _bounds(data, tmp_path), atol=0.01
    )


def test_multi_body_step_keeps_every_body(profiles, step_bytes, tmp_path):
    bodies = [_pocket_block().val(), _pocket_block(150).val()]
    data = step_bytes(cq.Workplane(obj=cq.Compound.makeCompound(bodies)))
    _, result = _apply(data, profiles["cnc_metal_3axis"], CustomOverrides(build_axis="X"))
    assert result is not None
    path = tmp_path / "patched.step"
    path.write_bytes(result["patched_step_bytes"])
    assert cq.importers.importStep(str(path)).solids().size() == 2


def _solids(*sizes):
    return [cq.Workplane().box(*s).val() for s in sizes]


@pytest.mark.parametrize(
    ("after", "message"),
    [
        (_solids((10, 10, 10), (10, 10, 10)), "Solid count"),
        (_solids((10, 10, 12)), "volume ratio"),
        (_solids((20, 10, 5)), "Bounding-box"),
    ],
)
def test_geometry_guards_reject_large_changes(after, message):
    with pytest.raises(RuntimeError, match=message):
        patch_worker._check_geometry(_solids((10, 10, 10)), after)


@pytest.mark.parametrize("ops_key", ["patch_ops", "cadquery_patch_code"])
def test_review_board_applies_only_declarative_ops(monkeypatch, profiles, step_bytes, ops_key):
    """End to end with a fake model: JSON ops are applied, legacy code strings are ignored."""
    payload = [FILLET] if ops_key == "patch_ops" else "result = fillet_internal_corners(part, 3.2)"
    monkeypatch.setattr(orchestrator, "generate_json_with_tools", lambda **_: {})
    monkeypatch.setattr(orchestrator, "generate_json", lambda **_: {ops_key: payload})
    data = step_bytes(_pocket_block())
    response = orchestrator.run_ai_review_board(
        mesh=load_cad_mesh(data, "part.step"),
        filename="part.step",
        process_id="cnc_metal_3axis",
        profiles_by_id=profiles,
        overrides=CustomOverrides(build_axis="X"),
        mode="local",
        user_notes=None,
        step_bytes=data,
        register_patched_mesh=lambda *_: "patched-id",
    )
    if ops_key == "patch_ops":
        assert response.verified_patch.model_dump()["patch_ops"] == [FILLET]
    else:
        assert response.verified_patch is None


# --- CORS -------------------------------------------------------------------------------------


def test_other_websites_get_no_cors_access():
    client = TestClient(app)
    origin = {"Origin": "https://evil.example"}
    preflight = client.options(
        "/api/ai-review", headers={**origin, "Access-Control-Request-Method": "POST"}
    )
    assert preflight.status_code == 400
    for response in (preflight, client.get("/api/health", headers=origin)):
        assert "access-control-allow-origin" not in response.headers


def test_same_origin_ui_still_works():
    response = TestClient(app).get("/api/health", headers={"Origin": "http://testserver"})
    assert response.status_code == 200
