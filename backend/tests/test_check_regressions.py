"""Regression tests for parts the DFM kernel used to pass, or fail, incorrectly."""

from __future__ import annotations

import math
from pathlib import Path

import cadquery as cq
import numpy as np
import pytest
import trimesh

from backend.app.kernel.checks import (
    _face_chord_error,
    _facet_lean_error_deg,
    _slice_mesh_to_2d_polygon,
    check_mold_pull_and_draft,
    check_wall_thickness,
    compute_axis_profile_consistency,
)
from backend.app.kernel.engine import analyze_trimesh, run_process_shootout
from backend.app.kernel import loader
from backend.app.kernel.loader import load_cad_mesh
from backend.app.schemas import CustomOverrides

SAMPLES_DIR = Path(__file__).resolve().parents[2] / "sample_parts"
PULL_Z = CustomOverrides(build_axis="Z")
box = trimesh.creation.box


@pytest.fixture
def to_mesh(step_bytes):
    return lambda part: load_cad_mesh(step_bytes(part), "part.step")


def _report(mesh, profile, overrides=None):
    return analyze_trimesh(mesh, "part.step", profile, overrides, include_mesh=False).report


def _types(report) -> set[str]:
    return {d.defect_type for d in report.defects}


# --- Thin walls -------------------------------------------------------------------------------


@pytest.mark.parametrize("process_id", ["fdm_pla", "cnc_metal_3axis", "injection_molding"])
def test_thin_plate_with_two_triangle_faces_is_flagged(profiles, process_id):
    report = _report(box((80, 60, 0.3)), profiles[process_id])
    assert "thin_wall" in _types(report)
    assert report.verdict != "PASS"


def test_thin_wall_result_does_not_depend_on_tessellation(profiles):
    coarse = box((80, 60, 0.3))
    fine = coarse.subdivide().subdivide().subdivide()
    assert _types(_report(coarse, profiles["fdm_pla"])) == _types(_report(fine, profiles["fdm_pla"]))


def test_thin_plate_is_found_next_to_densely_tessellated_geometry(profiles):
    sphere = trimesh.creation.icosphere(subdivisions=5, radius=20).apply_translation((0, 0, 60))
    mesh = trimesh.util.concatenate([box((80, 60, 0.3)), sphere])
    assert "thin_wall" in _types(_report(mesh, profiles["fdm_pla"]))


def test_local_pocket_does_not_mark_the_whole_plate_as_thin(to_mesh):
    # 20 x 20 mm pocket leaves a 0.5 mm floor in the middle of a 100 x 100 x 5 mm plate
    plate = cq.Workplane().box(100, 100, 5).faces(">Z").workplane().rect(20, 20).cutBlind(-4.5)
    mesh = to_mesh(plate)
    (defect,) = check_wall_thickness(mesh, 0.8, None)
    assert defect.measured_value == pytest.approx(0.5, abs=0.02)
    assert mesh.area_faces[defect.face_indices].sum() < 2000


@pytest.mark.parametrize("sections", [16, 48, 160])
def test_thin_curved_shell_is_flagged_at_any_tessellation(sections):
    tube = trimesh.creation.annulus(r_min=49.5, r_max=50, height=40, sections=sections)
    assert [d.defect_type for d in check_wall_thickness(tube, 0.8, None)] == ["thin_wall"]


def test_adequate_wall_and_tiny_sliver_are_not_thin():
    assert check_wall_thickness(box((80, 60, 2)), 0.8, None) == []
    # 3 x 3 mm: genuinely thin, but below the 25 mm2 noise floor
    assert check_wall_thickness(box((3, 3, 0.3)), 0.8, None) == []


# --- Thick walls ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "mesh",
    [
        box((30, 30, 30)),
        box((100, 100, 20)),
        trimesh.creation.cylinder(radius=10, height=40, sections=48),
        trimesh.creation.icosphere(subdivisions=3, radius=20),
    ],
    ids=["cube", "slab", "cylinder", "sphere"],
)
def test_solid_blocks_are_thick(mesh, profiles):
    assert "thick_wall" in _types(_report(mesh, profiles["injection_molding"]))


def test_thickness_is_measured_correctly():
    (defect,) = check_wall_thickness(box((100, 100, 20)), None, 4.0)
    assert defect.measured_value == pytest.approx(20.0, abs=0.5)


def test_uncored_boss_is_thick_but_ribbed_plate_is_not(to_mesh):
    plate = cq.Workplane().box(80, 60, 2.5).faces(">Z").workplane()
    boss = to_mesh(plate.circle(5).extrude(18))
    ribbed = to_mesh(plate.rect(60, 2).extrude(15))
    assert [d.defect_type for d in check_wall_thickness(boss, None, 4.0)] == ["thick_wall"]
    assert check_wall_thickness(ribbed, None, 4.0) == []


def test_small_boss_does_not_paint_a_whole_thin_plate_as_thick(to_mesh):
    """Each large triangle's centre sits over a small boss; the rest of the plate is 3 mm."""
    plate = cq.Workplane().box(90, 90, 3)
    bosses = plate.faces("<Z").workplane().pushPoints(
        [(x, y) for x in (-15, 15) for y in (-15, 15)]
    ).rect(6, 6).extrude(6)
    mesh = to_mesh(bosses)
    assert np.max(mesh.area_faces) > 1000
    for defect in check_wall_thickness(mesh, None, 4.0):
        assert np.max(mesh.area_faces[defect.face_indices]) < 100


def test_wall_just_under_the_limit_is_not_thick():
    assert check_wall_thickness(box((60, 60, 3.9)), None, 4.0) == []


# --- Undercuts and draft ----------------------------------------------------------------------


def test_flat_flange_undercut_is_flagged(to_mesh, profiles):
    spool = (
        cq.Workplane().circle(30).extrude(5)
        .faces(">Z").workplane().circle(12).extrude(30)
        .faces(">Z").workplane().circle(30).extrude(5)
    )
    assert "undercut" in _types(_report(to_mesh(spool), profiles["injection_molding"], PULL_Z))


def test_side_window_is_an_undercut_but_plain_box_is_not(to_mesh, profiles):
    shell = cq.Workplane().box(80, 60, 40).faces(">Z").shell(-2.5)
    windowed = shell.faces(">X").workplane().rect(20, 12).cutThruAll()
    profile = profiles["injection_molding"]
    assert "undercut" in _types(_report(to_mesh(windowed), profile, PULL_Z))
    assert "undercut" not in _types(_report(to_mesh(shell), profile, PULL_Z))


def _revolved_bore(bore_points) -> cq.Workplane:
    """Ring, 40 mm outer radius and 30 mm tall, whose bore follows the given (radius, z) points."""
    outline = [(40, 0), (40, 30), *reversed(bore_points)]
    return cq.Workplane("XZ").polyline(outline).close().revolve(360, (0, 0, 0), (0, 1, 0))


@pytest.mark.parametrize(
    ("bore", "is_undercut"),
    [
        ([(18, 0), (10, 15), (18, 30)], False),  # double countersink: cores meet at the ridge
        ([(10, 0), (18, 15), (10, 30)], True),  # V-groove: traps the core
        ([(10, 0), (10, 10), (15, 15), (10, 20), (10, 30)], True),  # groove in a straight bore
    ],
    ids=["double-countersink", "v-groove", "internal-groove"],
)
def test_sloped_bores_are_undercuts_only_when_blocked(to_mesh, bore, is_undercut):
    _, defects = check_mold_pull_and_draft(to_mesh(_revolved_bore(bore)), 1.0)
    assert ("undercut" in {d.defect_type for d in defects}) == is_undercut


def test_drafted_cup_is_clean(to_mesh, profiles):
    cup = cq.Workplane().rect(60, 60).extrude(20, taper=2).faces("<Z").shell(-2.0)
    report = _report(to_mesh(cup), profiles["injection_molding"], PULL_Z)
    assert report.verdict == "PASS"
    assert report.defects == []


def _reverse_tapered_slot() -> cq.Workplane:
    """Block with a slot that narrows towards the opening by about 5.7 degrees per side."""
    profile = [(-30, 0), (30, 0), (30, 25), (6, 25), (8, 5), (-8, 5), (-6, 25), (-30, 25)]
    return cq.Workplane("XZ").polyline(profile).close().extrude(40)


def test_flat_negative_draft_walls_are_flagged(to_mesh):
    _, defects = check_mold_pull_and_draft(to_mesh(_reverse_tapered_slot()), 1.0)
    assert "negative_draft" in {d.defect_type for d in defects}


def _coarse_ring(sections: int) -> trimesh.Trimesh:
    """Lip with 2 deg draft standing on a flange, revolved with few facets.

    True surfaces are all reachable from +Z or -Z, but coarse facets lean and overlap.
    """
    section = np.array(
        [[90, 0], [112, 0], [112, 4], [106, 4], [105.78, 10.3], [102, 10.3], [101.78, 4], [90, 4], [90, 0]]
    )
    return trimesh.creation.revolve(section, sections=sections)


@pytest.mark.parametrize("sections", [40, 48, 160])
def test_curved_walls_do_not_create_tessellation_false_positives(sections):
    mesh = _coarse_ring(sections)
    # Mimic OCCT's uneven triangulation: rotate alternate rings of vertices along the arc
    vertices = mesh.vertices.copy()
    upper = np.isclose(vertices[:, 2], 10.3)
    angle = np.pi / sections
    rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    vertices[upper, :2] = vertices[upper, :2] @ rot.T
    mesh = trimesh.Trimesh(vertices, mesh.faces)
    _, defects = check_mold_pull_and_draft(mesh, 1.0)
    assert not {"negative_draft", "undercut"} & {d.defect_type for d in defects}


def test_skewed_facets_of_a_vertical_wall_never_exceed_the_lean_allowance():
    """Skewed triangles on a straight bore lean by more than sag / height; none may read as draft."""
    rng = np.random.default_rng(0)
    radius = 60.0
    angles = rng.uniform(0.0, 0.3, (500, 3))
    heights = rng.uniform(0.0, 15.0, (500, 3))
    points = np.stack([radius * np.cos(angles), radius * np.sin(angles), heights], axis=2)
    mesh = trimesh.Trimesh(points.reshape(-1, 3), np.arange(1500).reshape(-1, 3), process=False)
    lean = np.degrees(np.arcsin(np.abs(mesh.face_normals[:, 2])))
    sag = radius * (1.0 - np.cos(np.ptp(angles, axis=1) / 2.0))
    assert np.max(lean) > 2.0
    assert np.all(lean <= _facet_lean_error_deg(mesh, sag) + 0.01)


@pytest.mark.parametrize("taper", [1.25, 2.0, 4.0])
def test_curved_reverse_taper_is_still_die_lock(to_mesh, taper):
    """A round blind pocket that narrows towards its opening really does lock on the core."""
    narrowing = 25 * math.tan(math.radians(taper))
    pocket = cq.Solid.makeCone(20, 20 - narrowing, 25, cq.Vector(0, 0, 5))
    part = cq.Workplane().circle(30).extrude(30).cut(cq.Workplane(obj=pocket))
    _, defects = check_mold_pull_and_draft(to_mesh(part), 1.0)
    assert "negative_draft" in {d.defect_type for d in defects}


def test_chord_error_is_zero_on_flat_faces_and_positive_on_curves():
    assert np.all(_face_chord_error(box((10, 20, 30))) == 0.0)
    cylinder = trimesh.creation.cylinder(radius=50, height=10, sections=24)
    walls = np.abs(cylinder.face_normals[:, 2]) < 0.1
    sagitta = 50 * (1 - np.cos(np.pi / 24))
    assert np.all(_face_chord_error(cylinder)[walls] >= sagitta * 0.9)


# --- Extrusion slicing ------------------------------------------------------------------------


def test_drilled_rail_sample_is_extrudable(profiles):
    data = (SAMPLES_DIR / "03_extrusion_rail_with_holes.step").read_bytes()
    report = _report(load_cad_mesh(data, "rail.step"), profiles["aluminum_extrusion"])
    assert report.extrusion_assessment.is_constant_cross_section
    # Drilling is still needed after extruding, so this is workable but not a plain PASS
    assert report.verdict == "PASS_WITH_CHANGES"


def test_tube_slices_keep_their_hole(to_mesh):
    tube = to_mesh(cq.Workplane().rect(40, 30).rect(34, 24).extrude(200))
    consistency, section, _ = compute_axis_profile_consistency(tube)
    assert consistency == pytest.approx(100.0, abs=0.1)
    assert section.area == pytest.approx(40 * 30 - 34 * 24, rel=0.01)


def test_section_closes_when_shared_points_round_differently(to_mesh):
    # At this height two copies of one point sit at 10.15625 -/+ 1e-15, a rounding boundary
    outline = [(0, 0), (60, 0), (60, 5), (5, 5), (5, 40), (0, 40)]
    angle = to_mesh(cq.Workplane().polyline(outline).close().extrude(300))
    for z in (np.arange(16) + 0.5) * 300 / 16:
        section = _slice_mesh_to_2d_polygon(angle, 2, float(z))
        assert section is not None and section.area == pytest.approx(475)


def test_section_of_interpenetrating_bodies_uses_even_odd_rule():
    second = box((40, 40, 10)).apply_translation((30, 30, 0))
    mesh = trimesh.util.concatenate([box((40, 40, 10)), second])
    section = _slice_mesh_to_2d_polygon(mesh, 2, 0.5)
    # Two 40 mm squares sharing a 10 mm corner
    assert section.area == pytest.approx(2 * 40**2 - 2 * 10**2)


def test_molded_enclosure_is_not_extrudable(profiles):
    data = (SAMPLES_DIR / "02_mold_enclosure_bad_draft.step").read_bytes()
    report = _report(load_cad_mesh(data, "enclosure.step"), profiles["aluminum_extrusion"])
    assert report.verdict == "FAIL"
    assert report.extrusion_assessment.machined_away_pct > 60


def test_bracket_is_judged_on_the_l_profile_the_die_makes(profiles):
    data = (SAMPLES_DIR / "01_cnc_flip_bracket.step").read_bytes()
    report = _report(load_cad_mesh(data, "bracket.step"), profiles["aluminum_extrusion"])
    extrusion = report.extrusion_assessment
    assert report.verdict == "PASS_WITH_CHANGES"
    assert extrusion.machined_away_pct == pytest.approx(12.1, abs=0.3)
    assert extrusion.profile_type == "Solid"
    # Holes and the pocket are machined later: they must not count as thin die walls
    assert extrusion.wall_thickness_ratio < 1.5
    assert "extrusion_wall_ratio" not in {d.id for d in report.defects}


@pytest.mark.parametrize(
    ("outline", "expected"),
    [
        ([(0, 0), (60, 0), (60, 5), (5, 5), (5, 40), (0, 40)], "Solid"),  # angle
        ([(0, 0), (50, 0), (50, 30), (45, 30), (45, 5), (5, 5), (5, 30), (0, 30)], "Solid"),  # channel
        (
            # T-slot: a 30 x 20 mm void behind a 6 mm mouth
            [(0, 0), (40, 0), (40, 30), (23, 30), (23, 25), (35, 25), (35, 5), (5, 5), (5, 25),
             (17, 25), (17, 30), (0, 30)],
            "Semi-Hollow",
        ),
    ],
    ids=["angle", "channel", "t-slot"],
)
def test_constant_profiles_pass_and_are_classified_by_their_voids(
    to_mesh, profiles, outline, expected
):
    report = _report(
        to_mesh(cq.Workplane().polyline(outline).close().extrude(300)),
        profiles["aluminum_extrusion"],
    )
    assert report.extrusion_assessment.profile_type == expected
    assert report.extrusion_assessment.machined_away_pct == 0
    assert report.verdict == "PASS"


def test_tube_is_hollow_and_uneven_die_walls_are_still_flagged(to_mesh, profiles):
    tube = to_mesh(cq.Workplane().rect(40, 30).rect(34, 24).extrude(200))
    extrusion = _report(tube, profiles["aluminum_extrusion"]).extrusion_assessment
    assert extrusion.profile_type == "Hollow"
    assert extrusion.wall_thickness_ratio < 1.5

    uneven = cq.Workplane().rect(11, 11).extrude(200)
    uneven = uneven.union(cq.Workplane().center(20, 0).rect(40, 1.5).extrude(200))
    report = _report(to_mesh(uneven), profiles["aluminum_extrusion"])
    assert report.extrusion_assessment.wall_thickness_ratio == pytest.approx(11 / 1.5, rel=0.05)
    assert "extrusion_wall_ratio" in {d.id for d in report.defects}


def _channel(gap: float, depth: float, wall: float = 6) -> cq.Workplane:
    width, height = gap + 2 * wall, depth + wall
    block = cq.Workplane().rect(width, height, centered=False).extrude(200)
    slot = cq.Workplane().center(wall, wall).rect(gap, depth, centered=False).extrude(200)
    return block.cut(slot)


def _tongue_defects(report):
    return [d for d in report.defects if d.id == "extrusion_tongue_ratio"]


@pytest.mark.parametrize("angle", [0, 33])
def test_tongue_ratio_is_channel_depth_over_gap(to_mesh, profiles, angle):
    part = _channel(6, 25).rotate((0, 0, 0), (0, 0, 1), angle)
    mesh = to_mesh(part)
    report = _report(mesh, profiles["aluminum_extrusion"], PULL_Z)
    assert report.extrusion_assessment.tongue_ratio == pytest.approx(25 / 6, abs=0.03)
    (defect,) = _tongue_defects(report)
    # Two channel walls and its floor
    area = mesh.area_faces[defect.face_indices].sum()
    assert area == pytest.approx((25 + 25 + 6) * 200, rel=0.01)


def test_channel_exactly_at_the_tongue_limit_is_accepted(to_mesh, profiles):
    report = _report(to_mesh(_channel(8, 24)), profiles["aluminum_extrusion"], PULL_Z)
    assert report.extrusion_assessment.tongue_ratio == pytest.approx(3.0, abs=0.01)
    assert not _tongue_defects(report)


def test_tongue_limit_override_moves_the_result(to_mesh, profiles):
    mesh = to_mesh(_channel(6, 25))
    for limit, flagged in ((2.0, True), (4.0, True), (4.5, False)):
        overrides = CustomOverrides(build_axis="Z", max_tongue_ratio=limit)
        report = _report(mesh, profiles["aluminum_extrusion"], overrides)
        assert report.extrusion_assessment.max_tongue_ratio == limit
        assert bool(_tongue_defects(report)) is flagged


def test_enclosed_void_is_not_a_tongue(to_mesh, profiles):
    tube = to_mesh(cq.Workplane().rect(16, 60).rect(8, 52).extrude(200))
    report = _report(tube, profiles["aluminum_extrusion"], PULL_Z)
    assert report.extrusion_assessment.profile_type == "Hollow"
    assert not _tongue_defects(report)


def test_small_hole_in_a_long_rail_is_not_missed(to_mesh, profiles):
    rail = cq.Workplane().rect(20, 8).extrude(2000)
    rail = rail.cut(cq.Workplane("XZ", origin=(0, 10, 1234)).circle(2).extrude(20))
    report = _report(to_mesh(rail), profiles["aluminum_extrusion"])
    assert report.extrusion_assessment.secondary_ops_needed
    assert report.verdict == "PASS_WITH_CHANGES"


# --- Hard FAIL verdicts -----------------------------------------------------------------------


def test_part_larger_than_every_machine_fails_everywhere(profiles):
    result = run_process_shootout(box((5000, 5000, 5000)), "huge.stl", list(profiles.values()))
    assert {item.verdict for item in result.results} == {"FAIL"}
    assert all(item.score < 50 for item in result.results)


def test_sphere_cannot_be_extruded(profiles):
    sphere = trimesh.creation.icosphere(subdivisions=3, radius=20)
    assert _report(sphere, profiles["aluminum_extrusion"]).verdict == "FAIL"


def test_die_lock_fails_but_auto_orientation_avoids_it(to_mesh, profiles):
    mesh = to_mesh(_reverse_tapered_slot())
    profile = profiles["injection_molding"]
    assert _report(mesh, profile, PULL_Z).verdict == "FAIL"
    assert _report(mesh, profile).verdict != "FAIL"


# --- Loading ----------------------------------------------------------------------------------


def test_step_with_two_top_level_bodies_keeps_both(tmp_path):
    from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer

    writer = STEPControl_Writer()
    for x in (0, 30):
        solid = cq.Workplane().box(10, 10, 10).translate((x, 0, 0)).val()
        writer.Transfer(solid.wrapped, STEPControl_AsIs)
    path = tmp_path / "two.step"
    writer.Write(str(path))
    assert len(cq.importers.importStep(str(path)).vals()) == 2  # really two roots

    assert load_cad_mesh(path.read_bytes(), "two.step").volume == pytest.approx(2000.0, rel=1e-3)


def _max_sag(mesh: trimesh.Trimesh, radius: float) -> float:
    walls = np.abs(mesh.face_normals[:, 2]) < 0.1
    midpoints = mesh.triangles[walls].mean(axis=1)[:, :2]
    edges = (mesh.triangles[walls][:, [0, 1, 2], :2] + mesh.triangles[walls][:, [1, 2, 0], :2]) / 2
    return radius - min(np.linalg.norm(midpoints, axis=1).min(), np.linalg.norm(edges, axis=2).min())


def test_large_step_parts_are_meshed_finely_enough_for_wall_checks(to_mesh):
    disc = to_mesh(cq.Workplane().circle(120).extrude(10))
    assert _max_sag(disc, 120) < 0.4


def test_oversized_step_meshes_are_still_coarsened(monkeypatch, to_mesh):
    disc = cq.Workplane().circle(120).extrude(10)
    fine = to_mesh(disc)
    monkeypatch.setattr(loader, "MAX_STEP_TRIANGLES", 10)
    assert len(to_mesh(disc).faces) < len(fine.faces)
