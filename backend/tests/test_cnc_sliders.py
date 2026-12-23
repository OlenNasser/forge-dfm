"""Each CNC slider must change the result both ways on parts whose answer is known by hand."""

from __future__ import annotations

from pathlib import Path

import cadquery as cq
import numpy as np
import pytest
import trimesh

from backend.app.kernel.checks import check_accessibility
from backend.app.kernel.cnc_reach import _tool_directions, check_tool_reach
from backend.app.kernel.engine import analyze_trimesh
from backend.app.kernel.fillets import InternalFillet
from backend.app.kernel.loader import load_cad_mesh
from backend.app.schemas import CustomOverrides

WOOD = "cnc_woodshop_3axis"
MILL = "cnc_metal_3axis"
FIVE = "cnc_metal_5axis"


@pytest.fixture
def to_mesh(step_bytes):
    return lambda part: load_cad_mesh(step_bytes(part), "part.step")


@pytest.fixture
def run(profiles):
    def _run(mesh, process_id, **overrides):
        overrides.setdefault("build_axis", "Z")
        return analyze_trimesh(
            mesh, "part.step", profiles[process_id], CustomOverrides(**overrides), include_mesh=False
        ).report

    return _run


def _defect(report, defect_id):
    return next((d for d in report.defects if d.id == defect_id), None)


def _block(width=60.0, depth=40.0, height=20.0) -> cq.Workplane:
    return cq.Workplane().box(width, depth, height, centered=(True, True, False))


def _slot(width: float, deep: float, height: float = 20.0, angle: float = 0.0) -> cq.Workplane:
    """Block with a blind slot `width` x 30 x `deep` cut from the top."""
    part = _block(height=height).faces(">Z").workplane().rect(width, 30).cutBlind(-deep)
    return part.rotate((0, 0, 0), (0, 0, 1), angle)


# --- Tool diameter ----------------------------------------------------------------------------


@pytest.mark.parametrize("angle", [0.0, 33.0])
def test_slot_narrower_than_the_endmill(to_mesh, run, angle):
    mesh = to_mesh(_slot(5.0, 8.0, angle=angle))
    assert _defect(run(mesh, MILL, tool_diameter_mm=4.0), "slot_too_narrow") is None
    assert _defect(run(mesh, MILL, tool_diameter_mm=5.0), "slot_too_narrow") is None
    defect = _defect(run(mesh, MILL, tool_diameter_mm=6.0), "slot_too_narrow")
    assert defect.defect_type == "tool_reach" and defect.severity == "warning"
    assert defect.measured_value == pytest.approx(5.0, abs=0.02)
    assert defect.threshold_value == 6.0
    assert np.all(np.abs(mesh.face_normals[defect.face_indices, 2]) < 0.1)


def test_drilled_holes_are_not_slots(to_mesh, run):
    part = _block().faces(">Z").workplane().pushPoints([(-12, 0)]).hole(3.0, 15.0)
    part = part.faces(">Z").workplane().pushPoints([(12, 0)]).hole(3.0)
    report = run(to_mesh(part), MILL, tool_diameter_mm=6.0, max_tool_reach_ratio=2.0)
    assert not [d for d in report.defects if d.defect_type == "tool_reach"]


def test_square_pocket_is_not_mistaken_for_a_bore(to_mesh, run):
    part = _block().faces(">Z").workplane().rect(5, 5).cutBlind(-8)
    assert _defect(run(to_mesh(part), MILL, tool_diameter_mm=6.0), "slot_too_narrow")


def test_full_radius_slot_ends_are_fine(to_mesh, run):
    part = _block().faces(">Z").workplane().slot2D(30, 6).cutBlind(-10)
    mesh = to_mesh(part)
    assert _defect(run(mesh, MILL, tool_diameter_mm=6.0), "slot_too_narrow") is None
    assert _defect(run(mesh, MILL, tool_diameter_mm=8.0), "slot_too_narrow")


# --- Reach ratio ------------------------------------------------------------------------------


@pytest.mark.parametrize("angle", [0.0, 33.0])
def test_reach_ratio_both_ways(to_mesh, run, angle):
    mesh = to_mesh(_slot(5.0, 17.5, angle=angle))  # 3.5 : 1
    assert _defect(run(mesh, MILL, max_tool_reach_ratio=4.0), "tool_reach_exceeded") is None
    assert _defect(run(mesh, MILL, max_tool_reach_ratio=3.5), "tool_reach_exceeded") is None
    defect = _defect(run(mesh, MILL, max_tool_reach_ratio=3.0), "tool_reach_exceeded")
    assert defect.measured_value == pytest.approx(3.5, abs=0.02)
    assert defect.unit == ":1"


def test_through_slot_is_milled_from_both_sides(to_mesh, run):
    part = _block(height=30).faces(">Z").workplane().rect(5, 30).cutThruAll()  # 6:1, 3:1 flipped
    mesh = to_mesh(part)
    assert _defect(run(mesh, MILL, max_tool_reach_ratio=4.0), "tool_reach_exceeded") is None
    defect = _defect(
        run(mesh, MILL, max_tool_reach_ratio=4.0, allow_flips=False), "tool_reach_exceeded"
    )
    assert defect.measured_value == pytest.approx(6.0, abs=0.05)
    one_setup = run(mesh, MILL, max_tool_reach_ratio=4.0, max_setups=1)
    assert _defect(one_setup, "tool_reach_exceeded")


def test_fillet_radius_limits_the_reach(to_mesh):
    mesh = to_mesh(_slot(20.0, 18.0))
    corner = np.flatnonzero(
        (np.abs(mesh.face_normals[:, 0]) > 0.99) & (np.abs(mesh.triangles_center[:, 0]) < 11)
    )
    fillet = InternalFillet(2.0, np.array([0.0, 0.0, 1.0]), corner)  # 18 / 4 = 4.5 : 1

    def check(ratio, tool=3.0):
        return check_tool_reach(mesh, "cardinal_6", True, 6, tool, ratio, None, [fillet])

    assert check(5.0) == []
    (defect,) = check(4.0)
    assert defect.id == "tool_reach_exceeded"
    assert defect.measured_value == pytest.approx(4.5, abs=0.05)
    assert check(4.0, tool=6.0) == []  # too small for the tool: the corner check reports it


# --- Cut depth --------------------------------------------------------------------------------


def test_cut_depth_of_outside_walls_counts_the_flip(to_mesh, run):
    mesh = to_mesh(_block(height=50))
    assert _defect(run(mesh, WOOD), "cut_depth_exceeded") is None  # 25 mm per side, limit 38
    assert _defect(run(mesh, WOOD, max_setups=1, max_cut_depth_mm=50), "cut_depth_exceeded") is None
    defect = _defect(run(mesh, WOOD, max_setups=1), "cut_depth_exceeded")
    assert defect.measured_value == pytest.approx(50.0, abs=0.1)
    assert defect.unit == "mm"
    assert _defect(run(mesh, WOOD, max_cut_depth_mm=24), "cut_depth_exceeded")


def test_cut_depth_of_a_blind_pocket(to_mesh, run):
    mesh = to_mesh(_slot(20.0, 30.0, height=36))
    assert _defect(run(mesh, WOOD, max_cut_depth_mm=30), "cut_depth_exceeded") is None
    defect = _defect(run(mesh, WOOD, max_cut_depth_mm=27), "cut_depth_exceeded")
    assert defect.measured_value == pytest.approx(30.0, abs=0.1)


# --- Setups and tilt --------------------------------------------------------------------------


def _side_holes(*faces: str) -> cq.Workplane:
    part = _block(40, 40, 40)
    for face in faces:
        part = part.faces(face).workplane(centerOption="CenterOfBoundBox").hole(8, 10)
    return part


def test_woodshop_single_setup(to_mesh, run):
    mesh = to_mesh(_side_holes("<Z"))
    assert _defect(run(mesh, WOOD, max_setups=2), "undercut_inaccessible") is None
    one = _defect(run(mesh, WOOD, max_setups=1), "undercut_inaccessible")
    assert "1 setup" in one.summary
    no_flip = _defect(run(mesh, WOOD, allow_flips=False), "undercut_inaccessible")
    assert one.face_indices == no_flip.face_indices


@pytest.mark.parametrize("faces, needed", [((">X",), 2), ((">X", "<Y"), 3), ((">X", "<Z", "<Y"), 4)])
def test_indexed_setup_limit(to_mesh, run, faces, needed):
    mesh = to_mesh(_side_holes(*faces))
    assert _defect(run(mesh, MILL, max_setups=needed), "undercut_inaccessible") is None
    short = _defect(run(mesh, MILL, max_setups=needed - 1), "undercut_inaccessible")
    assert f"within {needed - 1} setup(s)" in short.summary
    assert _defect(run(mesh, MILL, max_setups=6), "undercut_inaccessible") is None


def test_tilt_limit(to_mesh, run):
    mesh = to_mesh(_side_holes(">X"))  # the hole axis needs 90 deg of tilt
    assert _defect(run(mesh, FIVE, max_tilt_angle_deg=90), "undercut_inaccessible") is None
    report = run(mesh, FIVE, max_tilt_angle_deg=30)
    defect = _defect(report, "undercut_inaccessible")
    assert "more than 30 deg" in defect.summary
    assert report.cnc_assessment.min_axes_required == "5-axis"
    assert report.cnc_assessment.accessible_face_pct["hemisphere"] < 100


def test_raising_the_tilt_never_loses_reach(to_mesh):
    part = _side_holes(">X", "<Y").faces(">Z").workplane().circle(8).cutBlind(-25)
    mesh = to_mesh(part.faces(">X").workplane(centerOption="CenterOfBoundBox").rect(30, 4).cutBlind(-12))
    for flips in (True, False):
        pct = [
            check_accessibility(mesh, "hemisphere", flips, max_tilt_deg=t)[0]
            .accessible_face_pct["hemisphere"]
            for t in (0, 30, 35, 45, 60, 85, 90, 110)
        ]
        assert pct == sorted(pct)


def test_sealed_void_stays_unmachinable(run):
    mesh = trimesh.creation.box((40, 40, 40))
    void = trimesh.creation.box((10, 10, 10))
    void.invert()
    mesh = trimesh.util.concatenate([mesh, void])
    report = run(mesh, FIVE, max_tilt_angle_deg=30)
    assert report.cnc_assessment.min_axes_required == "Not CNC machinable"
    assert "reachable with more" not in _defect(report, "undercut_inaccessible").summary


# --- Defaults ---------------------------------------------------------------------------------


def test_unset_settings_add_nothing(to_mesh):
    mesh = to_mesh(_side_holes(">X", "<Z"))
    assert check_tool_reach(mesh, "cardinal_6", True, None, None, None, None) == []
    for axes in ("z_both", "cardinal_6", "hemisphere"):
        plain = check_accessibility(mesh, axes)
        assert check_accessibility(mesh, axes, max_setups=None, max_tilt_deg=None) == plain
    assert check_accessibility(mesh, "cardinal_6", max_setups=6) == check_accessibility(
        mesh, "cardinal_6"
    )


def test_side_setups_do_not_turn_top_faces_into_deep_walls(to_mesh):
    mesh = to_mesh(_block(100, 100, 10))
    assert check_tool_reach(mesh, "cardinal_6", True, 6, 3.0, 4.0, 12.0) == []


def test_auto_orientation_takes_cut_depth_into_account(profiles):
    path = Path(__file__).resolve().parents[2] / "sample_parts" / "03_extrusion_rail_with_holes.step"
    mesh = load_cad_mesh(path.read_bytes(), "rail.step")

    def score(axis):
        overrides = CustomOverrides(build_axis=axis)
        result = analyze_trimesh(
            mesh, "rail.step", profiles["cnc_woodshop_3axis"], overrides, include_mesh=False
        )
        return result.report.manufacturability_score

    assert score("AUTO") >= max(score(axis) for axis in "XYZ")


def test_side_reach_needs_a_90_degree_tilt():
    for tilt, count in ((None, 6), (90, 6), (60, 2)):
        assert len(_tool_directions("hemisphere", True, None, tilt)) == count
