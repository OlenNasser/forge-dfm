"""Generate 5 parametric DFM sample .STEP files in sample_parts/ and self-verify them.

Usage (from project root with .venv activated):
    python scripts/generate_samples.py
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import cadquery as cq

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.app.agents.patch_runner import try_apply_cadquery_patch
from backend.app.kernel.engine import analyze_trimesh, get_orientation_matrix
from backend.app.kernel.loader import load_cad_mesh

SAMPLES_DIR = REPO_ROOT / "sample_parts"
PROFILES_PATH = REPO_ROOT / "backend" / "app" / "data" / "process_profiles.json"


def build_01_cnc_pocket_bracket() -> cq.Workplane:
    """80x50x22 mm bracket with sharp 54x30x14 mm pocket, 4x Ø6 corner holes, underside relief slot."""
    return (
        cq.Workplane("XY")
        .box(80.0, 50.0, 22.0, centered=(True, True, False))
        # Centered rectangular pocket with deliberately sharp 0 mm vertical internal corners
        .faces(">Z")
        .workplane()
        .rect(54.0, 30.0)
        .cutBlind(-14.0)
        # 4 corner Ø6 mm through-holes outside the pocket
        .faces(">Z")
        .workplane()
        .pushPoints([(-33.5, -18.5), (33.5, -18.5), (-33.5, 18.5), (33.5, 18.5)])
        .hole(6.0)
        # Shallow underside relief slot (triggers 1-flip 3-axis CNC setup)
        .faces("<Z")
        .workplane()
        .rect(36.0, 12.0)
        .cutBlind(-3.5)
    )


def build_02_molded_housing_undercuts() -> cq.Workplane:
    """100x70x30 mm drafted enclosure (2.5 mm wall), ribs, 2 snap cutouts, 1 un-cored Ø10 boss."""
    draft_deg = 1.5
    outer_h = 30.0
    wall = 2.5
    base_t = 2.5
    inner_h = outer_h - base_t

    outer = cq.Workplane("XY").rect(100.0, 70.0).extrude(outer_h, taper=draft_deg)
    inner_w_top = 100.0 - 2.0 * wall
    inner_d_top = 70.0 - 2.0 * wall
    cavity = (
        cq.Workplane("XY")
        .workplane(offset=outer_h + 0.5)
        .rect(inner_w_top, inner_d_top)
        .extrude(-(inner_h + 0.5), taper=draft_deg)
    )
    housing = outer.cut(cavity)

    try:
        housing = housing.edges("<Z").fillet(1.2)
    except Exception:
        pass

    # Internal 1.5 mm drafted ribs spanning the floor
    for rx in (-24.0, 24.0):
        rib = (
            cq.Workplane("XY")
            .workplane(offset=base_t)
            .center(rx, 0.0)
            .rect(1.5, 58.0)
            .extrude(10.0, taper=draft_deg)
        )
        housing = housing.union(rib)

    # 1 un-cored solid Ø10 mm boss (> 4 mm thick wall / sink-mark region)
    boss = (
        cq.Workplane("XY")
        .workplane(offset=base_t)
        .center(0.0, 0.0)
        .circle(5.0)
        .extrude(18.0, taper=draft_deg)
    )
    housing = housing.union(boss)

    # 2 opposite rectangular snap-fit side cutouts (14x6 mm) in ±Y side walls
    cutout_box = (
        cq.Workplane("XZ")
        .workplane(offset=-50.0)
        .center(0.0, 18.0)
        .rect(14.0, 6.0)
        .extrude(100.0)
    )
    return housing.cut(cutout_box)


def build_03_molded_clean_cover() -> cq.Workplane:
    """110 mm OD flanged circular cover (2.5 mm wall, 1.5° draft, cored bosses, 0 undercuts)."""
    draft_deg = 1.5
    wall = 2.5
    flange_h = 2.5
    dome_h = 18.0
    outer_r = 45.0
    flange_r = 55.0  # 110 mm OD
    inner_r = outer_r - wall

    cover = (
        cq.Workplane("XY")
        .circle(flange_r)
        .extrude(flange_h, taper=draft_deg)
        .union(
            cq.Workplane("XY")
            .workplane(offset=flange_h)
            .circle(outer_r)
            .extrude(dome_h, taper=draft_deg)
        )
    )
    under_cavity = (
        cq.Workplane("XY")
        .workplane(offset=-0.2)
        .circle(inner_r)
        .extrude(flange_h + dome_h - wall + 0.2, taper=draft_deg)
    )
    cover = cover.cut(under_cavity)

    # 4 through mounting holes on the flange perimeter
    for deg in (0, 90, 180, 270):
        rad = math.radians(deg)
        bx, by = 49.5 * math.cos(rad), 49.5 * math.sin(rad)
        hole_cyl = (
            cq.Workplane("XY")
            .workplane(offset=-0.5)
            .center(bx, by)
            .circle(2.25)
            .extrude(flange_h + 1.0)
        )
        cover = cover.cut(hole_cyl)

    # 2 cored internal screw bosses (OD 8.0 mm, ID 4.0 mm -> 2.0 mm wall)
    for bx in (-20.0, 20.0):
        boss_out = (
            cq.Workplane("XY")
            .workplane(offset=flange_h + dome_h - wall - 10.0)
            .center(bx, 0.0)
            .circle(4.0)
            .extrude(10.0, taper=-draft_deg)
        )
        boss_in = (
            cq.Workplane("XY")
            .workplane(offset=flange_h + dome_h - wall - 10.5)
            .center(bx, 0.0)
            .circle(2.0)
            .extrude(10.5, taper=-draft_deg)
        )
        cover = cover.union(boss_out).cut(boss_in)

    # 4 radial drafted stiffening ribs inside the cover (1.6 mm thick)
    for deg in (45, 135, 225, 315):
        rib = (
            cq.Workplane("XY")
            .workplane(offset=flange_h + dome_h - wall - 7.0)
            .transformed(rotate=(0.0, 0.0, deg))
            .center(22.0, 0.0)
            .rect(28.0, 1.6)
            .extrude(7.0, taper=-draft_deg)
        )
        cover = cover.union(rib)

    return cover


def build_04_fdm_angled_shroud() -> cq.Workplane:
    """70x70x35 mm shroud with 15 mm overhanging ear at 20 mm height & 0.6 mm divider fin, rotated 90° X."""
    base = cq.Workplane("XY").box(70.0, 70.0, 4.0, centered=(True, True, False))
    rear_wall = (
        cq.Workplane("XY")
        .workplane(offset=4.0)
        .center(0.0, -33.5)
        .box(70.0, 3.0, 31.0, centered=(True, True, False))
    )
    side_l = (
        cq.Workplane("XY")
        .workplane(offset=4.0)
        .center(-33.5, 0.0)
        .box(3.0, 70.0, 26.0, centered=(True, True, False))
    )
    side_r = (
        cq.Workplane("XY")
        .workplane(offset=4.0)
        .center(33.5, 0.0)
        .box(3.0, 70.0, 26.0, centered=(True, True, False))
    )
    ear = (
        cq.Workplane("XY")
        .workplane(offset=20.0)
        .center(0.0, 42.5)
        .box(32.0, 15.0, 3.0, centered=(True, True, False))
    )
    fin = (
        cq.Workplane("XY")
        .workplane(offset=4.0)
        .center(0.0, -6.0)
        .box(0.6, 52.0, 22.0, centered=(True, True, False))
    )
    shroud = base.union(rear_wall).union(side_l).union(side_r).union(ear).union(fin)
    return shroud.rotate((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), 90.0)


def build_05_extrusion_heatsink_rail() -> cq.Workplane:
    """140 mm constant-profile heatsink (60x28 mm, 2.5 mm base, 6 fins, T-slot) + 2x Ø5 mm cross holes."""
    profile_pts = [
        (-30.0, 0.0),
        (30.0, 0.0),
        (30.0, 28.0),
        (26.5, 28.0),
        (26.5, 4.0),
        (20.0, 4.0),
        (20.0, 28.0),
        (16.5, 28.0),
        (16.5, 4.0),
        (10.0, 4.0),
        (10.0, 28.0),
        (6.5, 28.0),
        (6.5, 11.5),
        # Central T-slot channel
        (3.5, 11.5),
        (3.5, 8.5),
        (5.5, 8.5),
        (5.5, 2.5),
        (-5.5, 2.5),
        (-5.5, 8.5),
        (-3.5, 8.5),
        (-3.5, 11.5),
        (-6.5, 11.5),
        (-6.5, 28.0),
        (-10.0, 28.0),
        (-10.0, 4.0),
        (-16.5, 4.0),
        (-16.5, 28.0),
        (-20.0, 28.0),
        (-20.0, 4.0),
        (-26.5, 4.0),
        (-26.5, 28.0),
        (-30.0, 28.0),
    ]
    rail = cq.Workplane("YZ").polyline(profile_pts).close().extrude(140.0)
    holes = (
        cq.Workplane("XY")
        .workplane(offset=-1.0)
        .pushPoints([(12.0, -23.0), (128.0, 23.0)])
        .circle(2.5)
        .extrude(6.0)
    )
    return rail.cut(holes)


def main() -> int:
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    with open(PROFILES_PATH, "r", encoding="utf-8") as f:
        profiles_list = json.load(f)
    profiles_by_id = {p["id"]: p for p in profiles_list}

    specs = [
        ("01_cnc_pocket_bracket.step", build_01_cnc_pocket_bracket, "cnc_metal_3axis"),
        ("02_molded_housing_undercuts.step", build_02_molded_housing_undercuts, "injection_molding"),
        ("03_molded_clean_cover.step", build_03_molded_clean_cover, "injection_molding"),
        ("04_fdm_angled_shroud.step", build_04_fdm_angled_shroud, "fdm_pla"),
        ("05_extrusion_heatsink_rail.step", build_05_extrusion_heatsink_rail, "aluminum_extrusion"),
    ]

    print(f"Generating 5 parametric STEP samples into {SAMPLES_DIR}...\n")
    print(f"{'filename':<34} | {'tris':>6} | {'score':>5} | {'verdict':<17} | {'defects':>7} | {'elapsed':>8}")
    print("-" * 92)

    all_ok = True
    for filename, builder, process_id in specs:
        out_path = SAMPLES_DIR / filename
        wp = builder()
        cq.exporters.export(wp, str(out_path))
        raw_bytes = out_path.read_bytes()

        mesh = load_cad_mesh(raw_bytes, filename)
        profile = profiles_by_id[process_id]
        res = analyze_trimesh(mesh, filename=filename, profile=profile, include_mesh=False)
        rep = res.report
        defect_types = ", ".join(d.defect_type for d in rep.defects) or "none"
        print(
            f"{filename:<34} | {rep.triangle_count:>6} | {rep.manufacturability_score:>5} | "
            f"{rep.verdict:<17} | {len(rep.defects):>7} | {rep.elapsed_ms:>6.0f}ms"
        )
        print(f"   -> {process_id} | {rep.selected_orientation} | defects: {defect_types}")

        if filename == "01_cnc_pocket_bracket.step":
            orient_mat = get_orientation_matrix(mesh=mesh, build_axis="AUTO", flip_part=False, profile=profile)
            patch_res = try_apply_cadquery_patch(
                step_bytes=raw_bytes,
                code="result = fillet_internal_corners(part, 2.0)",
                filename=filename,
                profile=profile,
                overrides=None,
                baseline_report=rep,
                orient_mat=orient_mat,
            )
            if patch_res is None:
                print("   !! FAIL: auto-patcher did not verify improvement on 01_cnc_pocket_bracket.step")
                all_ok = False
            else:
                prep = patch_res["patched_report"]
                print(
                    f"   OK PATCH: score {rep.manufacturability_score} -> {prep.manufacturability_score}, "
                    f"defects {len(rep.defects)} -> {len(prep.defects)}"
                )

        if filename == "03_molded_clean_cover.step" and rep.manufacturability_score < 95:
            print(f"   !! WARN: expected score >= 95 on clean cover, got {rep.manufacturability_score}")
            all_ok = False

        if filename == "02_molded_housing_undercuts.step":
            fa = rep.formative_assessment
            if fa is None or fa.undercut_area_cm2 <= 0:
                print("   !! WARN: expected undercut_area_cm2 > 0 on molded housing")
                all_ok = False

    print("\nDone." if all_ok else "\nCompleted with warnings — check messages above.")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
