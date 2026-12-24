"""The cost estimate must react to the design the way a real quote would."""

from __future__ import annotations

import cadquery as cq
import pytest

from backend.app.kernel.engine import analyze_trimesh
from backend.app.kernel.loader import load_cad_mesh
from backend.app.schemas import CustomOverrides


@pytest.fixture
def estimate(profiles, step_bytes):
    def run(part, process_id, **overrides):
        mesh = load_cad_mesh(step_bytes(part), "part.step")
        custom = CustomOverrides(**overrides)
        return analyze_trimesh(
            mesh, "part.step", profiles[process_id], custom, include_mesh=False
        ).report.cost_estimate

    return run


def _per_part(cost, quantity):
    return sum(line.per_part + line.one_off / quantity for line in cost.lines)


def _box(size=40.0):
    return cq.Workplane().box(size, size, 20)


def test_sharp_corners_cost_more_and_are_avoidable(estimate):
    pocket = cq.Workplane().rect(24, 24).extrude(20)
    sharp = estimate(_box().cut(pocket), "cnc_metal_3axis")
    rounded = estimate(_box().cut(pocket.edges("|Z").fillet(4)), "cnc_metal_3axis")
    assert _per_part(sharp, 100) > _per_part(rounded, 100)
    assert any(line.avoidable for line in sharp.lines)
    assert not any(line.avoidable for line in rounded.lines)


def test_missing_draft_costs_more(estimate):
    straight = estimate(_box(), "injection_molding", max_wall_mm=30)
    tapered = estimate(
        cq.Workplane().rect(40, 40).extrude(20, taper=3), "injection_molding", max_wall_mm=30
    )
    assert _per_part(straight, 1000) > _per_part(tapered, 1000)


def test_molding_only_pays_off_in_quantity(estimate):
    part = cq.Workplane().rect(40, 40).extrude(4, taper=3)
    molded, printed = estimate(part, "injection_molding"), estimate(part, "fdm_pla")
    assert _per_part(molded, 1) > 50 * _per_part(printed, 1)
    assert _per_part(molded, 10_000) < _per_part(printed, 10_000)


def test_no_price_for_a_part_that_cannot_be_made(estimate):
    cost = estimate(cq.Workplane().box(900, 900, 20), "injection_molding")
    assert not cost.available and cost.reason and not cost.lines


def test_every_process_has_cost_assumptions(estimate, profiles):
    part = cq.Workplane().rect(60, 40).extrude(5)
    assert all(estimate(part, process_id).available for process_id in profiles)


def _die(estimate, width, height, webs=0, hollow=True):
    part = cq.Workplane().rect(width, height).extrude(400)
    if hollow:
        part = part.cut(cq.Workplane().rect(width - 6, height - 6).extrude(400))
        for i in range(webs):
            x = -width / 2 + (i + 1) * width / (webs + 1)
            part = part.union(cq.Workplane().center(x, 0).rect(3, height - 2).extrude(400))
    lines = estimate(part, "aluminum_extrusion").lines
    return next(line for line in lines if line.label.startswith("Extrusion die"))


def test_extrusion_die_price_follows_chambers_and_size(estimate):
    solid = _die(estimate, 60, 40, hollow=False)
    one, two, three = (_die(estimate, 60, 40, webs) for webs in range(3))
    large = _die(estimate, 160, 90, 1)
    assert solid.one_off < one.one_off < two.one_off < three.one_off
    assert "2 closed chambers" in two.label
    assert large.one_off > 2 * two.one_off
    assert 5500 < large.one_off < 8000
