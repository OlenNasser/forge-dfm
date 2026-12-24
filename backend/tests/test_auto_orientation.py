"""Automatic orientation must not tip a CNC part over just to hide its sharp corners."""

from __future__ import annotations

import cadquery as cq
import pytest

from backend.app.kernel.engine import analyze_trimesh
from backend.app.kernel.loader import load_cad_mesh


def _block(x, y, z):
    return cq.Workplane().box(x, y, z, centered=(True, True, False))


def _window():
    return _block(70, 50, 12).cut(_block(40, 24, 12))


def _l_pocket():
    pocket = _block(50, 16, 10).translate((0, -17, 10)).union(_block(16, 50, 10).translate((-17, 0, 10)))
    return _block(80, 80, 20).cut(pocket)


@pytest.fixture
def analyze(profiles, step_bytes):
    def run(part, process_id):
        mesh = load_cad_mesh(step_bytes(part), "part.step")
        return analyze_trimesh(mesh, "part.step", profiles[process_id], None, include_mesh=False).report

    return run


@pytest.mark.parametrize("process_id", ["cnc_metal_3axis", "cnc_metal_5axis", "cnc_woodshop_3axis"])
@pytest.mark.parametrize(
    "part",
    [_window(), _l_pocket(), _window().rotate((0, 0, 0), (1, 0, 0), 90)],
    ids=["window", "L pocket", "window on its side"],
)
def test_sharp_corners_stay_visible(analyze, part, process_id):
    report = analyze(part, process_id)
    assert report.cnc_assessment.min_axes_required == "3-axis (1 setup)"
    assert "sharp_internal_corner" in {d.defect_type for d in report.defects}


def test_parts_that_need_side_setups_still_get_them(analyze):
    part = _block(80, 60, 40).cut(_block(50, 30, 8).translate((0, 0, 32)))
    part = part.faces(">X").workplane(centerOption="CenterOfBoundBox").hole(6, 20)
    report = analyze(part, "cnc_metal_3axis")
    assert report.cnc_assessment.flips_required == 3
    assert report.verdict == "PASS"
