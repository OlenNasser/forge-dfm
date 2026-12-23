"""Each 3D-printing slider must change the result, on parts whose answer is known by hand."""

from __future__ import annotations

import cadquery as cq
import pytest
import trimesh

from backend.app.kernel.additive_rules import apply_print_settings, check_trapped_powder
from backend.app.kernel.engine import _merge_profile_and_overrides, analyze_trimesh
from backend.app.kernel.loader import load_cad_mesh
from backend.app.schemas import CustomOverrides


@pytest.fixture
def to_mesh(step_bytes):
    return lambda part: load_cad_mesh(step_bytes(part), "part.step")


def _defects(mesh, profile, **overrides):
    custom = CustomOverrides(build_axis="Z", **overrides)
    return analyze_trimesh(mesh, "part.step", profile, custom, include_mesh=False).report.defects


def _types(mesh, profile, **overrides) -> set[str]:
    return {d.defect_type for d in _defects(mesh, profile, **overrides)}


def _box(x, y, z):
    return cq.Workplane().box(x, y, z)


# --- Defaults ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "process_id, wall, overhang, envelope",
    [
        ("fdm_pla", 0.8, 45.0, [256, 256, 256]),
        ("fdm_tpu", 1.2, 50.0, [256, 256, 256]),
        ("dmls_metal", 0.8, 45.0, [250, 250, 325]),
    ],
)
def test_default_sliders_keep_the_profile_limits(profiles, process_id, wall, overhang, envelope):
    effective = _merge_profile_and_overrides(profiles[process_id], None)[0]
    assert effective["min_wall_mm"] == wall
    assert effective["max_overhang_deg"] == overhang
    assert effective["envelope_mm"] == envelope


def test_missing_settings_change_nothing():
    limits = {"min_wall_mm": 0.8, "max_overhang_deg": None, "nozzle_diameter_mm": None}
    assert apply_print_settings(limits) == limits


# --- Sliders ----------------------------------------------------------------------------------


def test_nozzle_moves_the_pla_wall_limit_both_ways(to_mesh, profiles):
    plate = to_mesh(_box(60, 40, 0.6))  # 0.6 mm: two 0.2 lines fit, two 0.4 lines do not
    assert "thin_wall" in _types(plate, profiles["fdm_pla"])
    assert "thin_wall" not in _types(plate, profiles["fdm_pla"], nozzle_diameter_mm=0.2)
    thicker = to_mesh(_box(60, 40, 1.0))
    assert "thin_wall" not in _types(thicker, profiles["fdm_pla"])
    assert "thin_wall" in _types(thicker, profiles["fdm_pla"], nozzle_diameter_mm=0.6)


def test_nozzle_raises_the_tpu_wall_limit_above_its_slider(to_mesh, profiles):
    plate = to_mesh(_box(60, 40, 1.4))
    assert "thin_wall" not in _types(plate, profiles["fdm_tpu"])
    assert "thin_wall" in _types(plate, profiles["fdm_tpu"], nozzle_diameter_mm=0.8)  # needs 1.6
    assert "thin_wall" not in _types(plate, profiles["fdm_tpu"], nozzle_diameter_mm=0.6)  # 1.2


def test_shore_hardness_moves_the_tpu_wall_limit_both_ways(to_mesh, profiles):
    plate = to_mesh(_box(60, 40, 1.3))  # limit is 1.2 at 95A, about 1.5 at 85A, 1.0 at 98A
    assert "thin_wall" not in _types(plate, profiles["fdm_tpu"])
    assert "thin_wall" in _types(plate, profiles["fdm_tpu"], shore_hardness_a=85)
    slim = to_mesh(_box(60, 40, 1.1))
    assert "thin_wall" in _types(slim, profiles["fdm_tpu"])
    assert "thin_wall" not in _types(slim, profiles["fdm_tpu"], shore_hardness_a=98)


def _wedge(overhang_deg: float):
    """A block whose one side leans out at the given angle from vertical."""
    import math

    run = 20 * math.tan(math.radians(overhang_deg))
    return cq.Workplane("XZ").polyline([(0, 0), (20, 0), (20 + run, 20), (0, 20)]).close().extrude(20)


def test_layer_height_moves_the_overhang_limit_both_ways(to_mesh, profiles):
    pla = profiles["fdm_pla"]
    steep = to_mesh(_wedge(55))  # 0.1 mm layers allow atan(2) = 63 deg
    assert "overhang" in _types(steep, pla)
    assert "overhang" not in _types(steep, pla, layer_height_mm=0.1)
    mild = to_mesh(_wedge(40))  # 0.32 mm layers allow atan(0.625) = 32 deg
    assert "overhang" not in _types(mild, pla)
    assert "overhang" in _types(mild, pla, layer_height_mm=0.32)


def test_build_plate_size_moves_the_envelope_both_ways(to_mesh, profiles):
    plate = to_mesh(_box(300, 300, 10))
    assert "envelope_exceeded" in _types(plate, profiles["fdm_pla"])
    assert "envelope_exceeded" not in _types(plate, profiles["fdm_pla"], build_plate_xy_mm=310)
    smaller = to_mesh(_box(200, 200, 10))
    assert "envelope_exceeded" not in _types(smaller, profiles["fdm_pla"])
    assert "envelope_exceeded" in _types(smaller, profiles["fdm_pla"], build_plate_xy_mm=180)


# --- Trapped powder ---------------------------------------------------------------------------


def _hollow_cube():
    return _box(30, 30, 30).cut(_box(24, 24, 24))


def _drained(hole_mm: float):
    return _hollow_cube().faces(">Z").workplane().hole(hole_mm, depth=5)


def test_sealed_cavity_is_critical(to_mesh, profiles):
    mesh = to_mesh(_hollow_cube())
    assert mesh.body_count == 2  # the STEP solid really arrives with its inner shell
    (defect,) = [d for d in _defects(mesh, profiles["dmls_metal"]) if d.defect_type == "trapped_powder"]
    assert (defect.id, defect.severity, defect.measured_value) == ("sealed_cavity", "critical", 0.0)
    assert len(defect.face_indices) == 12
    assert defect.centroid_mm == pytest.approx([0, 0, 15], abs=1.0)


@pytest.mark.parametrize("hole, passes_at, fails_at", [(2.0, 2.0, 4.0), (6.0, 4.0, 8.0)])
def test_escape_hole_slider_flips_the_result(to_mesh, profiles, hole, passes_at, fails_at):
    mesh = to_mesh(_drained(hole))
    dmls = profiles["dmls_metal"]
    assert "trapped_powder" not in _types(mesh, dmls, min_escape_hole_mm=passes_at)
    (defect,) = [
        d for d in _defects(mesh, dmls, min_escape_hole_mm=fails_at) if d.defect_type == "trapped_powder"
    ]
    assert (defect.id, defect.severity) == ("escape_hole_too_small", "warning")
    assert defect.measured_value == pytest.approx(hole, abs=0.25)
    assert defect.threshold_value == fails_at
    assert defect.face_indices


@pytest.mark.parametrize("hole, flagged", [(3.7, True), (4.0, False), (4.3, False)])
def test_hole_near_the_limit_is_judged(to_mesh, hole, flagged):
    assert bool(check_trapped_powder(to_mesh(_drained(hole)), 4.0)) is flagged


def test_rotation_does_not_change_the_answer(to_mesh):
    mesh = to_mesh(_drained(3.0))
    mesh.apply_transform(trimesh.transformations.rotation_matrix(0.6, (1, 2, 0.5)))
    assert check_trapped_powder(mesh, 2.5) == []
    (defect,) = check_trapped_powder(mesh, 4.0)
    assert defect.measured_value == pytest.approx(3.0, abs=0.25)


def test_hole_finer_than_the_voxels_is_still_reported(to_mesh):
    (defect,) = check_trapped_powder(to_mesh(_drained(0.2)), 4.0)
    assert defect.id == "escape_hole_too_small"


def test_one_wide_hole_is_enough(to_mesh):
    two = _drained(2.0).faces("<Z").workplane().hole(6, depth=5)
    assert check_trapped_powder(to_mesh(two), 4.0) == []


@pytest.mark.parametrize(
    "part",
    [
        _box(30, 30, 30).faces(">Z").workplane().hole(2, depth=20),
        _box(30, 30, 30).faces(">Z").workplane().hole(8, depth=20),
        _box(30, 30, 30).faces(">Z").shell(-2),
        _box(40, 30, 20)
        .cut(_box(40, 6, 4).translate((0, 0, 8)))
        .cut(_box(40, 16, 8).translate((0, 0, 2))),
        cq.Workplane().circle(10).circle(7).extrude(40),
        _box(30, 30, 30).faces(">Z").workplane().rect(1.5, 30).cutBlind(-20),
    ],
    ids=["narrow-blind-hole", "wide-blind-hole", "open-box", "t-slot", "tube", "open-slot"],
)
def test_open_features_do_not_trap_powder(to_mesh, part):
    mesh = to_mesh(part)
    for hole in (2.0, 4.0, 8.0):
        assert check_trapped_powder(mesh, hole) == []


def test_hollow_sphere_is_sealed():
    inner = trimesh.creation.icosphere(subdivisions=3, radius=12)
    inner.invert()
    shell = trimesh.util.concatenate([trimesh.creation.icosphere(subdivisions=3, radius=15), inner])
    (defect,) = check_trapped_powder(shell, 4.0)
    assert defect.id == "sealed_cavity"
    assert len(defect.face_indices) == len(inner.faces)
