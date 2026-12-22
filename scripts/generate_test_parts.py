"""Generate 5 mechanical benchmark CAD parts for Multi-Process DFM testing.

Exports each part as both STEP (.step) and STL (.stl) into sample_parts/.
All parts are valid watertight solids centered near the origin in millimeters.

Dependency: cadquery
"""

from __future__ import annotations

import math
import struct
from pathlib import Path
from typing import Callable, List, Tuple

import cadquery as cq


def build_01_cnc_flip_bracket() -> cq.Workplane:
    """L-bracket with +Z sharp-corner pocket and -Z counterbored recess.

    Triggers:
    - FAIL 1-sided woodshop CNC (requires -Z flip for counterbored recess)
    - PASS 3-axis CNC with 1 flip (all features aligned with +Z / -Z)
    - FLAG sharp 0 mm internal vertical pocket corners
    """
    # Base plate: 80 x 50 x 16 mm, Z from -20 to -4
    base = (
        cq.Workplane("XY")
        .workplane(offset=-12.0)
        .box(80.0, 50.0, 16.0, centered=(True, True, True))
    )

    # Vertical flange on +X end: 14 x 50 x 40 mm, Z from -20 to +20
    flange = (
        cq.Workplane("XY")
        .center(33.0, 0.0)
        .workplane(offset=0.0)
        .box(14.0, 50.0, 40.0, centered=(True, True, True))
    )

    part = base.union(flange)

    # Top (+Z) rectangular pocket with sharp 0 mm internal corners
    # Located on the base top face (Z = -4), cut 7 mm deep down to Z = -11
    top_pocket = (
        cq.Workplane("XY")
        .workplane(offset=-4.0)
        .center(-10.0, 0.0)
        .rect(36.0, 30.0)
        .extrude(-7.0)
    )
    part = part.cut(top_pocket)

    # Bottom (-Z) counterbored recess on base bottom face (Z = -20)
    # Outer counterbore: dia 18 mm, 5 mm deep (Z = -20 to -15)
    # Inner through bore: dia 8 mm up into the top pocket (Z = -20 to -11)
    cbore = (
        cq.Workplane("XY")
        .workplane(offset=-20.0)
        .center(-10.0, 0.0)
        .circle(9.0)
        .extrude(5.0)
    )
    through_bore = (
        cq.Workplane("XY")
        .workplane(offset=-20.0)
        .center(-10.0, 0.0)
        .circle(4.0)
        .extrude(10.0)
    )
    part = part.cut(cbore).cut(through_bore)

    # Two corner mounting holes along Z on the base (still strictly +Z/-Z accessible)
    part = (
        part.workplane(offset=-20.0)
        .pushPoints([(-33.0, -17.0), (-33.0, 17.0)])
        .circle(2.75)
        .cutThruAll()
    )

    return part


def build_02_mold_enclosure_bad_draft() -> cq.Workplane:
    """Hollow rectangular electronics housing with molding DFM defects.

    Features:
    - 2.5 mm walls and floor
    - 0-degree vertical walls (no draft)
    - One 6.0 mm radial-wall-thickness internal boss (sink mark risk)
    - Side snap-clip overhang protruding from +Y outer wall (undercut)
    """
    outer_x, outer_y, outer_z = 90.0, 60.0, 32.0
    wall = 2.5

    # Outer solid box centered at origin (Z: -16 to +16)
    housing = cq.Workplane("XY").box(
        outer_x, outer_y, outer_z, centered=(True, True, True)
    )

    # Hollow interior cavity with 0-degree vertical walls (Z: -13.5 to +16)
    cavity = (
        cq.Workplane("XY")
        .workplane(offset=-13.5)
        .rect(outer_x - 2 * wall, outer_y - 2 * wall)
        .extrude(outer_z)
    )
    part = housing.cut(cavity)

    # Overly thick boss: OD = 15 mm, ID = 3 mm -> 6.0 mm radial wall thickness
    boss_outer = (
        cq.Workplane("XY")
        .workplane(offset=-13.5)
        .center(-20.0, 0.0)
        .circle(7.5)
        .extrude(24.0)
    )
    boss_hole = (
        cq.Workplane("XY")
        .workplane(offset=-13.5)
        .center(-20.0, 0.0)
        .circle(1.5)
        .extrude(24.0)
    )
    part = part.union(boss_outer).cut(boss_hole)

    # Side snap-clip overhang on +Y outer wall (flat bottom face at Z = 6 creates undercut)
    clip_tab = (
        cq.Workplane("XY")
        .center(0.0, outer_y / 2.0 + 2.5)
        .workplane(offset=9.0)
        .box(16.0, 5.0, 6.0, centered=(True, True, True))
    )
    # Ramp chamfer on top (+Z) of the snap-clip for realism while keeping bottom flat
    clip_wedge = (
        cq.Workplane("YZ")
        .workplane(offset=-8.0)
        .moveTo(outer_y / 2.0, 12.0)
        .lineTo(outer_y / 2.0 + 5.0, 12.0)
        .lineTo(outer_y / 2.0, 15.0)
        .close()
        .extrude(16.0)
    )
    part = part.union(clip_tab).union(clip_wedge)

    return part


def build_03_extrusion_rail_with_holes() -> cq.Workplane:
    """120 mm C-channel / T-slot aluminum extrusion rail with two M5 side holes.

    Triggers:
    - PASS aluminum extrusion constant cross-section profile check
    - NOTE secondary CNC cross-drilling operation for perpendicular M5 holes
    """
    length = 120.0

    # Constant cross-section profile sketched in the YZ plane, extruded along X
    profile_pts = [
        (-20.0, -10.0),
        (20.0, -10.0),
        (20.0, 10.0),
        (6.0, 10.0),
        (6.0, 6.0),
        (16.0, 6.0),
        (16.0, -6.0),
        (-16.0, -6.0),
        (-16.0, 6.0),
        (-6.0, 6.0),
        (-6.0, 10.0),
        (-20.0, 10.0),
    ]

    rail = (
        cq.Workplane("YZ")
        .polyline(profile_pts)
        .close()
        .extrude(length / 2.0, both=True)
    )

    # Two perpendicular M5 mounting holes (5.0 mm dia) drilled through the side walls along Y
    hole_1 = (
        cq.Workplane("XZ")
        .center(-35.0, -1.0)
        .circle(2.5)
        .extrude(30.0, both=True)
    )
    hole_2 = (
        cq.Workplane("XZ")
        .center(35.0, -1.0)
        .circle(2.5)
        .extrude(30.0, both=True)
    )

    return rail.cut(hole_1).cut(hole_2)


def build_04_tpu_overhang_duct() -> cq.Workplane:
    """Curved air duct / bumper mount with 55-deg overhang and 0.7 mm thin fin.

    Overhang geometry:
    - Outer deflector hood flares at 55 degrees from vertical (35 degrees from horizontal),
      creating an unsupported overhang exceeding PLA (45 deg) / TPU (50 deg) limits.
    - Longitudinal guide fin is exactly 0.7 mm thick (below 0.8 mm PLA / 1.2 mm TPU min wall).
    """
    # Base mounting plate: 60 x 44 x 6 mm, Z from -18 to -12
    base = (
        cq.Workplane("XY")
        .workplane(offset=-15.0)
        .box(60.0, 44.0, 6.0, centered=(True, True, True))
    )

    # Curved air duct arch (revolved half-ring profile along X)
    # Center of curvature at Z = -12, inner radius 14 mm, outer radius 18 mm
    arch_outer = (
        cq.Workplane("YZ")
        .center(0.0, -12.0)
        .moveTo(-18.0, 0.0)
        .threePointArc((0.0, 18.0), (18.0, 0.0))
        .lineTo(14.0, 0.0)
        .threePointArc((0.0, 14.0), (-14.0, 0.0))
        .close()
        .extrude(26.0, both=True)
    )

    # Unsupported 55-degree overhang hood (55 deg from vertical => 35 deg rise from horizontal)
    dx = 18.0
    dz = dx * math.tan(math.radians(35.0))  # ~12.60 mm rise over 18 mm horizontal run
    thickness = 4.0
    overhang_hood = (
        cq.Workplane("XZ")
        .moveTo(16.0, 4.0)
        .lineTo(16.0 + dx, 4.0 + dz)
        .lineTo(16.0 + dx, 4.0 + dz + thickness)
        .lineTo(16.0, 4.0 + thickness)
        .close()
        .extrude(14.0, both=True)
    )

    # Rear connector block anchoring the overhang hood cleanly into the duct arch
    neck = (
        cq.Workplane("XY")
        .center(14.0, 0.0)
        .workplane(offset=2.0)
        .box(8.0, 28.0, 10.0, centered=(True, True, True))
    )

    # 0.7 mm thin aerodynamic fin anchored along the top centerline of the base inside the duct
    thin_fin = (
        cq.Workplane("XY")
        .center(0.0, 0.0)
        .workplane(offset=-7.0)
        .box(46.0, 0.7, 10.0, centered=(True, True, True))
    )

    # Side mounting holes in base flange
    part = base.union(arch_outer).union(neck).union(overhang_hood).union(thin_fin)
    part = (
        part.workplane(offset=-18.0)
        .pushPoints([(-22.0, -17.0), (22.0, -17.0), (-22.0, 17.0), (22.0, 17.0)])
        .circle(2.2)
        .cutThruAll()
    )

    return part


def build_05_5axis_impeller_housing() -> cq.Workplane:
    """Compact block with central bore and two pockets cut 35 deg off-axis.

    Triggers:
    - FAIL 3-axis CNC (angled pockets at 35 deg cannot be reached along cardinal axes)
    - PASS 5-axis CNC mill or Metal DMLS
    """
    block = cq.Workplane("XY").box(64.0, 64.0, 48.0, centered=(True, True, True))

    # Central impeller housing bore from +Z (Z: +4 to +24)
    bore = (
        cq.Workplane("XY")
        .workplane(offset=24.0)
        .circle(14.0)
        .extrude(-20.0)
    )
    part = block.cut(bore)

    # Angled pocket 1: tilted 35 deg off +Z axis toward +X
    # Tool enters from the +X / +Z quadrant
    pocket_1 = (
        cq.Workplane("XY")
        .transformed(offset=(24.0, 0.0, 18.0), rotate=(0.0, 35.0, 0.0))
        .rect(18.0, 22.0)
        .extrude(-18.0)
    )

    # Angled pocket 2: tilted 35 deg off +Z axis toward +Y
    # Tool enters from the +Y / +Z quadrant
    pocket_2 = (
        cq.Workplane("XY")
        .transformed(offset=(0.0, 24.0, 18.0), rotate=(-35.0, 0.0, 0.0))
        .rect(22.0, 18.0)
        .extrude(-18.0)
    )

    part = part.cut(pocket_1).cut(pocket_2)

    return part


def count_stl_triangles(stl_path: Path) -> int:
    """Return the triangle count of a binary or ASCII STL file."""
    data = stl_path.read_bytes()
    if len(data) >= 84:
        tri_count = struct.unpack("<I", data[80:84])[0]
        if 84 + tri_count * 50 == len(data):
            return tri_count
    # Fallback for ASCII STL
    text = data.decode("utf-8", errors="ignore")
    return text.count("facet normal")


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    out_dir = repo_root / "sample_parts"
    out_dir.mkdir(parents=True, exist_ok=True)

    builders: List[Tuple[str, Callable[[], cq.Workplane]]] = [
        ("01_cnc_flip_bracket", build_01_cnc_flip_bracket),
        ("02_mold_enclosure_bad_draft", build_02_mold_enclosure_bad_draft),
        ("03_extrusion_rail_with_holes", build_03_extrusion_rail_with_holes),
        ("04_tpu_overhang_duct", build_04_tpu_overhang_duct),
        ("05_5axis_impeller_housing", build_05_5axis_impeller_housing),
    ]

    rows: List[Tuple[str, str, str, int, str]] = []

    for name, builder in builders:
        part = builder()
        solid = part.val()
        is_valid = solid.isValid()

        step_path = out_dir / f"{name}.step"
        stl_path = out_dir / f"{name}.stl"

        cq.exporters.export(part, str(step_path))
        cq.exporters.export(part, str(stl_path))

        bb = solid.BoundingBox()
        dims = f"{bb.xlen:.1f} x {bb.ylen:.1f} x {bb.zlen:.1f}"
        tris = count_stl_triangles(stl_path)
        status = "VALID" if is_valid else "INVALID"

        rows.append((name, dims, f"({bb.center.x:.1f}, {bb.center.y:.1f}, {bb.center.z:.1f})", tris, status))

    header = f"{'Part Name':<32} | {'BBox (X x Y x Z mm)':<22} | {'Center (mm)':<19} | {'Triangles':>9} | {'Status'}"
    sep = "-" * len(header)
    print(sep)
    print(header)
    print(sep)
    for name, dims, center, tris, status in rows:
        print(f"{name:<32} | {dims:<22} | {center:<19} | {tris:>9,} | {status}")
    print(sep)
    print(f"Exported {len(rows)} parts (.step and .stl) to {out_dir}")


if __name__ == "__main__":
    main()
