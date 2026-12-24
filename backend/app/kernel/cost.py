"""Rough manufacturing cost from measured geometry, to compare processes and designs.

This is not a quote. The rates below are typical small-shop assumptions in US dollars, kept together
here so they can be changed. What the estimate is good for is the difference between two options.
"""

from __future__ import annotations

from backend.app.schemas import CostEstimate, CostLine, ExtrusionAssessment, GeometryReport

# --- Assumed rates --------------------------------------------------------------------------------

CNC = {
    # $/h machine with operator, stock density g/cm³, stock $/kg, roughing cm³/min, finishing cm²/min
    "cnc_woodshop_3axis": (55.0, 0.65, 4.0, 60.0, 80.0),
    "cnc_metal_3axis": (80.0, 2.70, 9.0, 18.0, 25.0),
    "cnc_metal_5axis": (130.0, 2.70, 9.0, 20.0, 30.0),
}
CNC_STOCK_MARGIN_MM = 3.0  # on each side
CNC_PROGRAMMING_H = 1.0
CNC_SETUP_H = 0.5  # preparing one setup, once per batch
CNC_LOAD_H = 0.05  # loading one part into one setup

PRINT = {
    # $/h machine, density g/cm³, $/kg, printed cm³/h, share of the volume that is solid,
    # one-off preparation $, labour per part $
    "fdm_pla": (3.0, 1.24, 25.0, 18.0, 0.40, 10.0, 4.0),
    "fdm_tpu": (3.0, 1.21, 40.0, 9.0, 0.45, 10.0, 5.0),
    "dmls_metal": (70.0, 7.90, 70.0, 12.0, 1.0, 150.0, 45.0),
}
SUPPORT_FILL = 0.15

MOLD = {
    # tool base $, tool $ per cm² of footprint, slide $, density g/cm³, $/kg, $/h, base cycle s
    "injection_molding": (3500.0, 25.0, 1800.0, 1.05, 3.0, 50.0, 25.0),
    "die_casting": (9000.0, 45.0, 3000.0, 2.70, 4.5, 75.0, 45.0),
}

# Die price: a fixed part plus tool steel, which grows with the square of the profile's circle. The
# multipliers cover harder die types, and each closed chamber after the first needs its own mandrel.
# Set to land near one real shop quote for a large two-chamber profile; other shapes are guesses.
EXTRUSION_DIE_BASE = 600.0
EXTRUSION_DIE_PER_MM2 = 0.04
EXTRUSION_DIE_TYPE = {"Solid": 1.0, "Semi-Hollow": 1.5, "Hollow": 2.5}
EXTRUSION_DIE_EXTRA_CHAMBER = 0.4
EXTRUSION_DIE_MAX_EXTRA_CHAMBERS = 5
EXTRUSION_KG = 7.0
EXTRUSION_MINIMUM_RUN = 500.0
MACHINING_AFTER_EXTRUSION_H = 80.0


def _extrusion_die_cost(profile: ExtrusionAssessment) -> float:
    size = EXTRUSION_DIE_BASE + EXTRUSION_DIE_PER_MM2 * profile.circumscribing_circle_mm**2
    extra = min(max(0, profile.closed_chambers - 1), EXTRUSION_DIE_MAX_EXTRA_CHAMBERS)
    kind = EXTRUSION_DIE_TYPE[profile.profile_type]
    return size * kind * (1.0 + EXTRUSION_DIE_EXTRA_CHAMBER * extra)


def _unavailable(reason: str) -> CostEstimate:
    return CostEstimate(available=False, reason=reason)


def estimate_cost(report: GeometryReport) -> CostEstimate:
    """Break the cost into lines; those caused by a defect are marked as avoidable."""
    if report.verdict == "FAIL":
        return _unavailable("No estimate: this process cannot make the part as drawn.")
    if report.cnc_assessment and report.cnc_assessment.min_axes_required == "Not CNC machinable":
        return _unavailable("No estimate: some faces cannot be machined as drawn.")

    lines: list[CostLine] = []

    def add(label: str, per_part: float = 0.0, one_off: float = 0.0, avoidable: bool = False) -> None:
        if per_part > 0 or one_off > 0:
            lines.append(
                CostLine(
                    label=label,
                    per_part=round(per_part, 2),
                    one_off=round(one_off, 2),
                    avoidable=avoidable,
                )
            )

    found = {d.defect_type: d for d in report.defects}
    process = report.process_id
    size = report.bounding_box_mm
    volume, area = report.volume_cm3, report.surface_area_cm2

    if process in CNC:
        rate, density, price, roughing, finishing = CNC[process]
        stock = 1.0
        for side in size:
            stock *= (side + 2 * CNC_STOCK_MARGIN_MM) / 10.0
        setups = 1 + (report.cnc_assessment.flips_required if report.cnc_assessment else 0)
        cutting_h = max(0.0, stock - volume) / roughing / 60 + area / finishing / 60
        add("Stock material", stock * density / 1000 * price)
        add("Cutting time", cutting_h * rate)
        add("Loading the part", CNC_LOAD_H * setups * rate)
        add("Programming and setup", one_off=(CNC_PROGRAMMING_H + CNC_SETUP_H * setups) * rate)
        if "sharp_internal_corner" in found:
            add("Sharp corners: small tools or EDM", 0.25 * rate, 1.0 * rate, avoidable=True)
        if "tool_reach" in found or "deep_channel" in found:
            add("Deep features: slow long-reach cutting", 0.30 * cutting_h * rate, avoidable=True)
        if "thin_wall" in found:
            add("Thin walls: light finishing passes", 0.20 * cutting_h * rate, avoidable=True)
        if "undercut" in found:
            add("Hard-to-reach faces: extra setup", 0.10 * rate, 1.0 * rate, avoidable=True)
    elif process in PRINT:
        rate, density, price, speed, solid, preparation, labour = PRINT[process]
        printed = volume * solid
        add("Material", printed * density / 1000 * price)
        add("Machine time", printed / speed * rate)
        add("Handling and finishing", labour)
        add("Build preparation", one_off=preparation)
        if report.additive_assessment and "overhang" in found:
            overhang = report.additive_assessment.overhang_area_cm2
            support = overhang * report.additive_assessment.build_height_mm / 10 / 2 * SUPPORT_FILL
            add(
                "Supports: extra material, time and removal",
                support * density / 1000 * price + support / speed * rate + labour * 0.5,
                avoidable=True,
            )
        if "trapped_powder" in found:
            add("Trapped powder: manual clean-out", labour, avoidable=True)
    elif process in MOLD:
        base, per_cm2, slide, density, price, rate, cycle = MOLD[process]
        footprint = size[0] * size[1] / 100
        tool = base + footprint * per_cm2
        shot = volume * density / 1000 * price * 1.1 + cycle / 3600 * rate
        add("Tooling", one_off=tool)
        add("Material and cycle time", shot)
        mold = report.formative_assessment
        actions = (mold.internal_undercut_regions + mold.external_undercut_regions) if mold else 0
        if actions and "undercut" in found:
            add(
                f"Undercuts: {actions} slide(s) or lifter(s)",
                0.10 * shot * actions,
                actions * slide,
                avoidable=True,
            )
        if "draft_angle" in found:
            add("Missing draft: sticking, scrap, tool rework", 0.15 * shot, 0.15 * tool, avoidable=True)
        if "thick_wall" in found:
            # Cooling time grows with the square of the wall thickness
            extra = found["thick_wall"].measured_value ** 2 - found["thick_wall"].threshold_value ** 2
            add("Thick walls: longer cooling", min(300.0, 2.0 * extra) / 3600 * rate, avoidable=True)
        if "thin_wall" in found:
            add("Thin walls: rejected parts", 0.10 * shot, avoidable=True)
    elif process == "aluminum_extrusion" and report.extrusion_assessment:
        profile = report.extrusion_assessment
        chambers = profile.closed_chambers
        kind = f"{chambers} closed chamber{'s' if chambers > 1 else ''}" if chambers else profile.profile_type.lower()
        add(
            f"Extrusion die ({kind}, {profile.circumscribing_circle_mm:.0f} mm circle)",
            one_off=_extrusion_die_cost(profile),
        )
        add("Minimum run charge", one_off=EXTRUSION_MINIMUM_RUN)
        add("Aluminum", volume * 2.7 / 1000 * EXTRUSION_KG)
        add("Cutting to length", 1.5)
        if profile.secondary_ops_needed:
            hours = 0.10 + volume * profile.machined_away_pct / 100 / 18.0 / 60
            add(
                "Machining after extrusion",
                hours * MACHINING_AFTER_EXTRUSION_H,
                1.5 * MACHINING_AFTER_EXTRUSION_H,
                avoidable=True,
            )
    else:
        return _unavailable("No cost assumptions for this process yet.")

    return CostEstimate(available=True, lines=lines)
