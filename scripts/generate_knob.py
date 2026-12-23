"""Generate sample_parts/06_control_knob.step - a control knob modelled from two screenshots.

The outer diameter is known; all other sizes are proportions estimated from the images.
Change DIAMETER to rescale the whole part.

Usage (from project root with .venv activated):
    python scripts/generate_knob.py
"""

from __future__ import annotations

import math
from pathlib import Path

import cadquery as cq

DIAMETER = 19.4  # outer diameter, mm

# Everything below is in mm for a 50 mm knob and is scaled to DIAMETER at the end. Z=0 is the cap's rim plane, +Z is the grip side.
# The grip bar runs along Y.
R = 25.0
RIM_TOP, DOME_TOP = 13.5, 18.0  # top surface height at the rim / centre
FLOOR_RIM, FLOOR_MID = 10.0, 11.2  # finger-channel floor height at the rim / centre
WALL = 1.8
BAR_HALF = 3.0  # half width of the grip bar
PAD_X, PAD_ARC = 8.75, 50.0  # pad edge: closest approach to centre, arc radius
DRAFT = 5.0
FLOOR_FILLET = 2.4
TOP_FILLET = 1.9
RUNOUT = 8.0  # straight cutter length after the end rounding
TRIM = 3.0  # how far the channel cutters extend past the rim
END_TURN = 65.0  # degrees
# Plan-view rounding where the bar / pads meet the rim. Must stay ~0.6 above TOP_FILLET.
BAR_END_R, PAD_END_R = 2.6, 3.0
CAVITY_R = 21.0
RIB_T = 2.5
HUB_R, BORE_R, HUB_DROP, BORE_TOP = 11.0, 8.0, 14.0, 9.2
WEB_T = 2.5
SLOT_W, SLOT_DEPTH = 1.2, 3.0  # narrow slot in the bore floor, running along the bar


def dome(radius: float, z0: float, z_rim: float, z_mid: float) -> cq.Workplane:
    """Cylinder from z0 capped by a sphere through z_rim (at R) and z_mid (on axis)."""
    sag = z_mid - z_rim
    sphere_r = (R * R + sag * sag) / (2 * sag)
    zc = z_mid - sphere_r

    def z(r: float) -> float:
        return zc + math.sqrt(sphere_r**2 - r**2)

    return (
        cq.Workplane("XZ")
        .moveTo(0, z0)
        .lineTo(radius, z0)
        .lineTo(radius, z(radius))
        .threePointArc((radius / 2, z(radius / 2)), (0, z_mid))
        .close()
        .revolve(360, (0, 0, 0), (0, 1, 0))
    )


def channel(grow: float, fillet: float, round_ends: bool) -> cq.Workplane:
    """Solid occupying the +X finger channel, enlarged by `grow` on its walls and floor."""
    z0, h = 5.0, 20.0
    x_in = BAR_HALF - grow
    arc_r = PAD_ARC - grow
    cx = PAD_X + PAD_ARC
    # Draft opens the channel upward; widths are specified at mid-depth of the channel.
    shift = (13.5 - z0) * math.tan(math.radians(DRAFT))
    x_in, arc_r = x_in + shift, arc_r + shift
    turn = math.radians(END_TURN)

    def solve(point_at, lo: float, hi: float) -> float:
        """Parameter for which point_at() lands on the knob's rim radius."""
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if math.hypot(*point_at(mid)) < R else (lo, mid)
        return lo

    # Bar end: tangent arc curling towards the bar axis, then a straight run-out.
    def bar_pt(y0: float, a: float = turn) -> tuple[float, float]:
        return x_in - BAR_END_R + BAR_END_R * math.cos(a), y0 + BAR_END_R * math.sin(a)

    y0 = solve(bar_pt, 10.0, R)
    b0, b1, b2 = bar_pt(y0, 0.0), bar_pt(y0, turn / 2), bar_pt(y0)
    b3 = (b2[0] - RUNOUT * math.sin(turn), b2[1] + RUNOUT * math.cos(turn))

    # Pad end: same idea, curling away from the bar.
    def pad_pt(phi: float, a: float = turn) -> tuple[float, float]:
        c = arc_r - PAD_END_R
        return (
            cx - c * math.cos(phi) - PAD_END_R * math.cos(phi + a),
            c * math.sin(phi) + PAD_END_R * math.sin(phi + a),
        )

    phi = solve(pad_pt, 0.1, 0.6)
    p0, p1, p2 = pad_pt(phi, 0.0), pad_pt(phi, turn / 2), pad_pt(phi)
    p3 = (p2[0] + RUNOUT * math.sin(phi + turn), p2[1] + RUNOUT * math.cos(phi + turn))

    def neg(p: tuple[float, float]) -> tuple[float, float]:
        return p[0], -p[1]

    far = (12.0, 40.0)
    plan = cq.Workplane("XY", origin=(0, 0, z0))
    if round_ends:
        plan = (
            plan.moveTo(*neg(b0))
            .lineTo(*b0)
            .threePointArc(b1, b2)
            .lineTo(*b3)
            .lineTo(*far)
            .lineTo(*p3)
            .lineTo(*p2)
            .threePointArc(p1, p0)
            .threePointArc((cx - arc_r, 0), neg(p0))
            .threePointArc(neg(p1), neg(p2))
            .lineTo(*neg(p3))
            .lineTo(*neg(far))
            .lineTo(*neg(b3))
            .lineTo(*neg(b2))
            .threePointArc(neg(b1), neg(b0))
        )
    else:
        y = 32.0
        x_end = cx - math.sqrt(arc_r**2 - y**2)
        plan = (
            plan.moveTo(x_in, -y)
            .lineTo(x_end, -y)
            .threePointArc((cx - arc_r, 0), (x_end, y))
            .lineTo(x_in, y)
        )
    prism = plan.close().extrude(h, taper=-DRAFT)
    # Rotated so the revolve seam falls outside this channel; fillets fail across it.
    floor = dome(45.0, -30.0, FLOOR_RIM - grow, FLOOR_MID - grow)
    floor = floor.rotate((0, 0, 0), (0, 0, 1), 180)
    # Trim just outside the knob so the fillets end on near-perpendicular faces.
    trim = cq.Workplane("XY").circle(R + TRIM).extrude(40).rotate((0, 0, 0), (0, 0, 1), 180)
    tool = prism.cut(floor).intersect(trim)
    # Round every floor edge except those on the trimmed outer ends.
    edges = [
        e
        for e in tool.edges().vals()
        if max(q.z for q in e.positions([0, 0.5, 1])) < FLOOR_MID + 0.3
        and max(abs(math.hypot(q.x, q.y) - R - TRIM) for q in e.positions([0.3, 0.5])) > 0.1
    ]
    return tool.newObject(edges).fillet(fillet)


def build() -> cq.Workplane:
    ch = channel(0.0, FLOOR_FILLET, round_ends=True)
    body = dome(R, 0.0, RIM_TOP, DOME_TOP)
    body = body.cut(ch).cut(ch.mirror("YZ"))
    top_faces = [f for f in body.faces().vals() if f.Center().z > 13.2 and f.normalAt().z > 0.9]
    body = body.newObject(top_faces).edges().fillet(TOP_FILLET)

    # Cavity follows the outside at constant wall thickness.
    inner = channel(WALL, FLOOR_FILLET + WALL, round_ends=False)
    cavity = dome(CAVITY_R, 0.0, RIM_TOP - WALL, DOME_TOP - WALL)
    cavity = cavity.cut(inner).cut(inner.mirror("YZ"))
    cavity = cavity.cut(cq.Workplane("XY").circle(HUB_R).extrude(30))
    for w, d in ((RIB_T, 60), (60, RIB_T)):
        cavity = cavity.cut(cq.Workplane("XY").rect(w, d).extrude(30))
    body = body.cut(cavity)

    hub = cq.Workplane("XY", origin=(0, 0, -HUB_DROP)).circle(HUB_R).extrude(HUB_DROP + 3)
    hub = hub.faces("<Z").edges().chamfer(0.8)
    body = body.union(hub)

    # Bore, split by a web perpendicular to the grip bar, with chamfered mouths.
    bore = cq.Workplane("XY", origin=(0, 0, -HUB_DROP)).circle(BORE_R).extrude(HUB_DROP + BORE_TOP)
    bore = bore.cut(cq.Workplane("XY", origin=(0, 0, -HUB_DROP)).rect(60, WEB_T).extrude(60))
    for half in bore.solids().vals():
        body = body.cut(cq.Workplane(obj=half))
    slot = (
        cq.Workplane("XY", origin=(0, 0, BORE_TOP))
        .rect(SLOT_W, 60)
        .extrude(SLOT_DEPTH)
        .intersect(cq.Workplane("XY").circle(BORE_R).extrude(30))
    )
    body = body.cut(slot)
    edges = [
        e
        for e in body.faces("<Z").edges().vals()
        if max(math.hypot(v.X, v.Y) for v in e.Vertices()) < BORE_R + 0.01
    ]
    body = body.newObject(edges).chamfer(1.1)
    if DIAMETER != 2 * R:
        body = cq.Workplane(obj=body.val().scale(DIAMETER / (2 * R)))
    return body


if __name__ == "__main__":
    out = Path(__file__).resolve().parent.parent / "sample_parts" / "06_control_knob.step"
    part = build()
    shape = part.val()
    solids = part.solids().vals()
    assert len(solids) == 1 and solids[0].isValid(), "expected exactly one valid solid"
    cq.exporters.export(cq.Workplane(obj=solids[0]), str(out))
    bb = shape.BoundingBox()
    print(f"{out}: {bb.xlen:.2f} x {bb.ylen:.2f} x {bb.zlen:.2f} mm, {shape.Volume():.0f} mm3")
