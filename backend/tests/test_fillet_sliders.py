"""Internal fillet detection and the two sliders that depend on it."""

from __future__ import annotations

import cadquery as cq
import numpy as np
import pytest
import trimesh

from backend.app.kernel.checks import check_sharp_internal_corners
from backend.app.kernel.engine import analyze_trimesh
from backend.app.kernel.fillets import check_internal_corners, find_internal_fillets
from backend.app.kernel.loader import load_cad_mesh
from backend.app.schemas import CustomOverrides

INSIDE = cq.selectors.BoxSelector((-13, -9, -3), (13, 9, 7))


def _block() -> cq.Workplane:
    return cq.Workplane().box(40, 30, 15)


def _sharp_pocket() -> cq.Workplane:
    return _block().faces(">Z").workplane().rect(24, 16).cutBlind(-10)


def _pocket(radius: float) -> cq.Workplane:
    selector = cq.selectors.BoxSelector((-13, -9, -3), (13, 9, 8))
    return _sharp_pocket().edges("|Z").edges(selector).fillet(radius)


@pytest.fixture
def to_mesh(step_bytes):
    return lambda part: load_cad_mesh(step_bytes(part), "part.step")


def _corner_defects(mesh, profile, overrides=None) -> list:
    report = analyze_trimesh(mesh, "part.step", profile, overrides, include_mesh=False).report
    return [d for d in report.defects if d.defect_type == "sharp_internal_corner"]


@pytest.mark.parametrize("radius", [0.5, 1.0, 2.0, 3.0, 5.0])
def test_step_pocket_corner_radius_is_measured(to_mesh, radius):
    fillets = find_internal_fillets(to_mesh(_pocket(radius)))
    assert [f.radius_mm for f in fillets] == pytest.approx([radius] * 4, rel=0.03)
    assert all(abs(f.axis[2]) > 0.99 for f in fillets)


@pytest.mark.parametrize("tolerance, angular", [(0.5, 1.5), (0.3, 0.8), (0.01, 0.1)])
@pytest.mark.parametrize("radius", [0.5, 2.0, 5.0])
def test_radius_does_not_depend_on_tessellation(tmp_path, radius, tolerance, angular):
    path = tmp_path / "part.stl"
    cq.exporters.export(_pocket(radius), str(path), tolerance=tolerance, angularTolerance=angular)
    fillets = find_internal_fillets(load_cad_mesh(path.read_bytes(), "part.stl"))
    assert [f.radius_mm for f in fillets] == pytest.approx([radius] * 4, rel=0.03)


def test_mitred_floor_fillets_with_uneven_steps(to_mesh):
    mesh = to_mesh(_sharp_pocket().faces("<Z[1]").edges().fillet(2))
    assert [f.radius_mm for f in find_internal_fillets(mesh)] == pytest.approx([2] * 4, rel=0.03)


def test_exact_radius_passes(to_mesh):
    mesh = to_mesh(_pocket(3))
    assert check_internal_corners(mesh, 3.0, vertical_only=True) is None
    assert check_internal_corners(mesh, 3.2, vertical_only=True).measured_value == pytest.approx(3)


def test_die_casting_radius_slider_flips_the_result(to_mesh, profiles):
    mesh = to_mesh(_sharp_pocket().edges(INSIDE).fillet(2))
    for limit, flagged in ((1.0, False), (4.0, True), (2.0, False)):
        overrides = CustomOverrides(min_internal_corner_radius_mm=limit)
        assert bool(_corner_defects(mesh, profiles["die_casting"], overrides)) is flagged


@pytest.mark.parametrize("process_id", ["cnc_metal_3axis", "cnc_metal_5axis", "cnc_woodshop_3axis"])
def test_endmill_slider_flips_the_result(to_mesh, profiles, process_id):
    mesh = to_mesh(_pocket(2))
    for diameter, flagged in ((3.0, False), (8.0, True), (4.0, False)):
        overrides = CustomOverrides(tool_diameter_mm=diameter)
        assert bool(_corner_defects(mesh, profiles[process_id], overrides)) is flagged


def test_sharp_corners_give_the_same_defect_as_before(to_mesh):
    mesh = to_mesh(_sharp_pocket())
    assert check_internal_corners(mesh, 3.0, vertical_only=True) == check_sharp_internal_corners(
        mesh, 3.0
    )


@pytest.mark.parametrize(
    "part",
    [
        _block(),
        _block().faces(">Z").hole(8),
        _block().faces(">Z").hole(1.5),
        _block().edges("|Z").fillet(4),
        cq.Workplane().sphere(10),
        _block().cut(cq.Workplane().sphere(9).translate((0, 0, 9))),
        cq.Workplane().circle(10).workplane(offset=20).circle(3).loft(),
    ],
    ids=["box", "hole", "small_hole", "outside_fillet", "sphere", "dish", "cone"],
)
def test_parts_without_internal_corners_are_clean(to_mesh, part):
    mesh = to_mesh(part)
    assert find_internal_fillets(mesh) == []
    assert check_internal_corners(mesh, 3.0, vertical_only=True) is None
    assert check_internal_corners(mesh, 3.0, vertical_only=False) is None


def test_slot_ends_and_chamfers_are_not_fillets(to_mesh):
    slot = _block().faces(">Z").workplane().slot2D(20, 6).cutBlind(-5)
    chamfer = _sharp_pocket().edges(INSIDE).chamfer(2)
    assert find_internal_fillets(to_mesh(slot)) == []
    assert find_internal_fillets(to_mesh(chamfer)) == []


@pytest.mark.parametrize(
    "part",
    [
        cq.Workplane().box(60, 60, 5).faces(">Z").workplane().circle(10).extrude(12),
        cq.Workplane("XZ")
        .polyline([(0, 0), (40, 0), (40, 5), (5, 5), (5, 30), (0, 30)])
        .close()
        .extrude(20),
    ],
    ids=["boss_on_plate", "floor_to_wall"],
)
def test_sharp_edges_in_other_directions_count_for_casting_only(to_mesh, part):
    mesh = to_mesh(part)
    assert check_internal_corners(mesh, 3.0, vertical_only=True) is None
    defect = check_internal_corners(mesh, 3.0, vertical_only=False)
    assert defect.measured_value == 0.0
    assert "endmill" not in defect.summary


def test_rotated_copy_reuses_radii_and_scaled_copy_does_not(to_mesh):
    mesh = to_mesh(_pocket(2))
    find_internal_fillets(mesh)
    rotated = mesh.copy()
    rotated.apply_transform(trimesh.transformations.rotation_matrix(0.7, [1, 2, 3]))
    fillets = find_internal_fillets(rotated)
    assert [f.radius_mm for f in fillets] == pytest.approx([2] * 4, rel=0.03)
    expected = trimesh.transformations.rotation_matrix(0.7, [1, 2, 3])[:3, 2]
    assert all(abs(np.dot(f.axis, expected)) > 0.999 for f in fillets)

    scaled = mesh.copy()
    scaled.apply_scale(2.0)
    assert [f.radius_mm for f in find_internal_fillets(scaled)] == pytest.approx([4] * 4, rel=0.03)
