from __future__ import annotations

import base64
import math
import time
from typing import Any, Literal, Optional

import numpy as np
import trimesh

from backend.app.kernel.additive_rules import apply_print_settings, check_trapped_powder
from backend.app.kernel.checks import (
    batched_ray_any,
    check_accessibility,
    check_angles,
    check_envelope,
    check_extrusion,
    check_mold_pull_and_draft,
    check_wall_thickness,
    compute_additive_assessment,
    compute_die_profile,
    sample_faces,
)
from backend.app.kernel.cost import estimate_cost
from backend.app.kernel.cnc_reach import check_tool_reach
from backend.app.kernel.fillets import check_internal_corners, find_internal_fillets
from backend.app.kernel.loader import load_cad_mesh
from backend.app.schemas import (
    AnalyzeResponse,
    CustomOverrides,
    DefectRegion,
    GeometryReport,
    MeshPayload,
    ShootoutItem,
    ShootoutResponse,
)

# Exact proper SO(3) 90/180-degree rotation matrices mapping each cardinal axis to +Z
_AXIS_TO_PLUS_Z: dict[str, np.ndarray] = {
    "+Z": np.eye(3, dtype=np.float64),
    "-Z": np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64),
    "+Y": np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float64),
    "-Y": np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]], dtype=np.float64),
    "+X": np.array([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float64),
    "-X": np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]], dtype=np.float64),
}

_CARDINAL_CANDIDATES: list[tuple[str, np.ndarray]] = [
    ("+Z", np.array([0.0, 0.0, 1.0], dtype=np.float64)),
    ("-Z", np.array([0.0, 0.0, -1.0], dtype=np.float64)),
    ("+Y", np.array([0.0, 1.0, 0.0], dtype=np.float64)),
    ("-Y", np.array([0.0, -1.0, 0.0], dtype=np.float64)),
    ("+X", np.array([1.0, 0.0, 0.0], dtype=np.float64)),
    ("-X", np.array([-1.0, 0.0, 0.0], dtype=np.float64)),
]


def _sample_direction_visibility(
    mesh: trimesh.Trimesh,
    s_centroids: np.ndarray,
    s_normals: np.ndarray,
    direction: np.ndarray,
    already_vis: np.ndarray,
) -> np.ndarray:
    """Fast chunked ray-cast visibility check on a face sample along one unit direction."""
    dots = s_normals @ direction
    cands = np.flatnonzero((~already_vis) & (dots >= -0.02))
    if cands.size == 0:
        return already_vis
    origins = s_centroids[cands] + s_normals[cands] * 0.05 + direction * 1e-2
    dirs = np.broadcast_to(direction, origins.shape).copy()
    hits = batched_ray_any(mesh, origins, dirs)
    updated = already_vis.copy()
    updated[cands[~hits]] = True
    return updated


def _get_orientation_candidates(mesh: trimesh.Trimesh) -> list[tuple[str, np.ndarray, bool]]:
    """Build candidate Up vectors: 6 world cardinal axes + deduplicated principal axes."""
    candidates: list[tuple[str, np.ndarray, bool]] = [
        (label, vec.copy(), True) for label, vec in _CARDINAL_CANDIDATES
    ]
    cos_3deg = math.cos(math.radians(3.0))

    p_vecs: Optional[np.ndarray] = None
    try:
        if mesh.is_watertight:
            raw_p = np.asarray(mesh.principal_inertia_vectors, dtype=np.float64)
            if raw_p.shape == (3, 3) and np.all(np.isfinite(raw_p)):
                p_vecs = raw_p
    except Exception:
        p_vecs = None

    if p_vecs is None:
        try:
            verts = np.asarray(mesh.vertices, dtype=np.float64)
            if len(verts) >= 3:
                cov = np.cov(verts.T)
                _, eigvecs = np.linalg.eigh(cov)
                p_vecs = eigvecs.T
        except Exception:
            p_vecs = None

    if p_vecs is not None:
        for i in range(p_vecs.shape[0]):
            v = np.asarray(p_vecs[i], dtype=np.float64)
            norm = float(np.linalg.norm(v))
            if norm < 1e-8 or not np.isfinite(norm):
                continue
            v = v / norm
            for sign, sign_lbl in ((1.0, "+"), (-1.0, "-")):
                cand = v * sign
                if any(abs(float(np.dot(cand, existing_v))) >= cos_3deg for _, existing_v, _ in candidates):
                    continue
                candidates.append((f"Principal {sign_lbl}P{i}", cand, False))

    return candidates


def _rotation_to_plus_z(up_vec: np.ndarray) -> np.ndarray:
    """Compute a proper 3x3 SO(3) rotation aligning up_vec to +Z."""
    u = np.asarray(up_vec, dtype=np.float64)
    norm = float(np.linalg.norm(u))
    if norm < 1e-8:
        return np.eye(3, dtype=np.float64)
    u = u / norm
    z_plus = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    dot = float(np.dot(u, z_plus))
    if dot >= 1.0 - 1e-9:
        return np.eye(3, dtype=np.float64)
    if dot <= -1.0 + 1e-9:
        return _AXIS_TO_PLUS_Z["-Z"].copy()
    mat4 = trimesh.geometry.align_vectors(u, z_plus)
    return np.asarray(mat4[:3, :3], dtype=np.float64)


def _flat_base_ratio(mesh: trimesh.Trimesh) -> float:
    """Fraction of surface area within 0.35 mm of min_z with downward normal (n_z < -0.95)."""
    areas = np.asarray(mesh.area_faces, dtype=np.float64)
    total_area = float(np.sum(areas))
    if total_area <= 1e-12:
        return 0.0
    min_z = float(mesh.bounds[0][2])
    centroids_z = np.asarray(mesh.triangles_center[:, 2], dtype=np.float64)
    normals_z = np.asarray(mesh.face_normals[:, 2], dtype=np.float64)
    mask = (centroids_z <= (min_z + 0.35)) & (normals_z < -0.95)
    return float(np.sum(areas[mask])) / total_area


def _compute_score(
    defects: list[DefectRegion],
    total_area: float,
    face_areas: Optional[np.ndarray] = None,
    cnc_assessment: Optional[Any] = None,
) -> int:
    """Shared area-aware manufacturability score (0-100) for both tournament ranking and final report."""
    safe_total = max(float(total_area), 1e-12)
    total_deduction = 0.0

    for d in defects:
        if d.face_indices and face_areas is not None:
            affected_area = float(np.sum(face_areas[np.asarray(d.face_indices, dtype=np.int64)]))
            area_ratio = min(1.0, affected_area / safe_total)
        else:
            area_ratio = 1.0

        # Scale linearly from 0% up to 20%+ affected surface area
        scale = min(1.0, area_ratio / 0.20)
        if d.severity == "critical":
            total_deduction += 10.0 + (15.0 * scale)
        elif d.severity == "warning":
            total_deduction += 5.0 + (7.0 * scale)

    # Deduct 3 pts per extra CNC flip beyond 1 flip (capped at 15 pts)
    if cnc_assessment is not None:
        flips = int(getattr(cnc_assessment, "flips_required", 0) or 0)
        flip_penalty = min(15, max(0, flips - 1) * 3)
        total_deduction += float(flip_penalty)

    return max(0, min(100, int(round(100.0 - total_deduction))))


# Critical defects no process change or extra setup can work around: the part cannot be made as drawn
_BLOCKING_DEFECT_TYPES = frozenset({"envelope_exceeded", "non_extrudable", "negative_draft"})
_MAX_FAIL_SCORE = 49


def _has_blocking_defect(defects: list[DefectRegion]) -> bool:
    return any(d.severity == "critical" and d.defect_type in _BLOCKING_DEFECT_TYPES for d in defects)


def _score_and_verdict(
    mesh: trimesh.Trimesh,
    defects: list[DefectRegion],
    cnc_assessment: Optional[Any] = None,
) -> tuple[int, Literal["PASS", "PASS_WITH_CHANGES", "FAIL"]]:
    """Compute area-aware manufacturability score (0-100) and overall DFM verdict."""
    face_areas = np.asarray(mesh.area_faces, dtype=np.float64)
    score = _compute_score(defects, float(mesh.area), face_areas, cnc_assessment=cnc_assessment)
    critical_count = sum(1 for d in defects if d.severity == "critical")

    if _has_blocking_defect(defects):
        # Cap the score too, so a blocked process never outranks a workable one in the shootout
        return min(score, _MAX_FAIL_SCORE), "FAIL"

    # An extrusion that still needs machining is workable, but never a plain PASS
    needs_machining = any(d.id == "extrusion_secondary_ops" for d in defects)
    if score >= 85 and critical_count == 0 and not needs_machining:
        verdict: Literal["PASS", "PASS_WITH_CHANGES", "FAIL"] = "PASS"
    elif score >= 50:
        verdict = "PASS_WITH_CHANGES"
    else:
        verdict = "FAIL"

    return score, verdict


def _apply_orientation(
    base_mesh: trimesh.Trimesh,
    label: str,
    up_vec: np.ndarray,
    is_cardinal: bool,
    flip_part: bool,
    is_auto: bool,
    auto_reason: str = "Auto",
) -> tuple[trimesh.Trimesh, str]:
    """Apply rotation, optional principal-axis XY yaw, and XY-center / Z=0 grounding to a mesh copy."""
    m = base_mesh.copy()
    if is_auto and not is_cardinal:
        rot_3x3 = _rotation_to_plus_z(up_vec)
    else:
        rot_3x3 = _AXIS_TO_PLUS_Z[label]

    if flip_part:
        rot_3x3 = _AXIS_TO_PLUS_Z["-Z"] @ rot_3x3

    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = rot_3x3
    if not np.allclose(rot_3x3, np.eye(3)):
        m.apply_transform(transform)

    # For non-cardinal principal-axis alignment, yaw around Z so longest XY principal axis aligns to +X
    if is_auto and not is_cardinal:
        try:
            verts_xy = np.asarray(m.vertices[:, :2], dtype=np.float64)
            if len(verts_xy) >= 3:
                cov_xy = np.cov(verts_xy.T)
                eigvals_xy, eigvecs_xy = np.linalg.eigh(cov_xy)
                major_xy = eigvecs_xy[:, int(np.argmax(eigvals_xy))]
                angle = math.atan2(float(major_xy[1]), float(major_xy[0]))
                if abs(angle) > 1e-4:
                    c, s = math.cos(-angle), math.sin(-angle)
                    yaw_t = np.eye(4, dtype=np.float64)
                    yaw_t[0, 0] = c
                    yaw_t[0, 1] = -s
                    yaw_t[1, 0] = s
                    yaw_t[1, 1] = c
                    m.apply_transform(yaw_t)
        except Exception:
            pass

    bounds = m.bounds
    center_xy = (bounds[0][:2] + bounds[1][:2]) / 2.0
    min_z = bounds[0][2]
    m.apply_translation(np.array([-center_xy[0], -center_xy[1], -min_z], dtype=np.float64))

    tags: list[str] = []
    if is_auto:
        tags.append(auto_reason)
    if flip_part:
        tags.append("Flipped 180°")
    suffix = f" ({', '.join(tags)})" if tags else ""
    if is_auto and not is_cardinal:
        axis_text = "Principal Axis -> +Z"
    else:
        axis_text = "+Z" if label == "+Z" else f"{label} -> +Z"
    return m, f"{axis_text}{suffix}"


def _corner_radius_from_profile(effective: dict[str, Any]) -> Optional[float]:
    corner_radius = effective.get("min_internal_corner_radius_mm")
    if effective.get("tool_diameter_mm") is not None:
        corner_radius = float(effective["tool_diameter_mm"]) / 2.0
    if corner_radius is not None and float(corner_radius) > 0.0:
        return float(corner_radius)
    return None


def _run_additive_orientation_checks(
    m: trimesh.Trimesh,
    effective: dict[str, Any],
) -> tuple[list[DefectRegion], Any]:
    defects: list[DefectRegion] = []
    env = check_envelope(m, effective.get("envelope_mm"))
    if env is not None:
        defects.append(env)
    angle_defects = check_angles(
        mesh=m,
        max_overhang_deg=effective.get("max_overhang_deg"),
        min_draft_deg=effective.get("min_draft_deg"),
        build_axis="Z",
    )
    defects.extend(angle_defects)
    overhang_faces: list[int] = []
    for d in angle_defects:
        if d.defect_type == "overhang":
            overhang_faces.extend(d.face_indices)
    add_assess = compute_additive_assessment(m, overhang_faces)
    return defects, add_assess


def _tool_reach_defects(
    m: trimesh.Trimesh, effective: dict[str, Any], allow_flips: bool
) -> list[DefectRegion]:
    return check_tool_reach(
        mesh=m,
        allowed_tool_axes=str(effective.get("allowed_tool_axes", "none")),
        allow_flips=allow_flips,
        max_setups=effective.get("max_setups"),
        tool_diameter_mm=effective.get("tool_diameter_mm"),
        max_reach_ratio=effective.get("max_pocket_depth_to_width_ratio"),
        max_cut_depth_mm=effective.get("max_cut_depth_mm"),
        fillets=find_internal_fillets(m),
        max_tilt_deg=effective.get("max_tilt_angle_deg"),
    )


def _run_subtractive_orientation_checks(
    m: trimesh.Trimesh,
    effective: dict[str, Any],
    allow_flips: bool,
) -> tuple[list[DefectRegion], Any]:
    defects: list[DefectRegion] = []
    env = check_envelope(m, effective.get("envelope_mm"))
    if env is not None:
        defects.append(env)
    cnc_assess, access_defects = check_accessibility(
        mesh=m,
        allowed_tool_axes=str(effective.get("allowed_tool_axes", "none")),
        allow_flips=allow_flips,
        build_axis="Z",
        category="subtractive",
        max_setups=effective.get("max_setups"),
        max_tilt_deg=effective.get("max_tilt_angle_deg"),
    )
    defects.extend(access_defects)
    corner_r = _corner_radius_from_profile(effective)
    if corner_r is not None:
        corner_defect = check_internal_corners(m, corner_r, vertical_only=True)
        if corner_defect is not None:
            defects.append(corner_defect)
    defects.extend(_tool_reach_defects(m, effective, allow_flips))
    return defects, cnc_assess


def _run_formative_orientation_checks(
    m: trimesh.Trimesh,
    effective: dict[str, Any],
) -> tuple[list[DefectRegion], Any]:
    defects: list[DefectRegion] = []
    env = check_envelope(m, effective.get("envelope_mm"))
    if env is not None:
        defects.append(env)
    form_assess, mold_defects = check_mold_pull_and_draft(
        mesh=m,
        min_draft_deg=effective.get("min_draft_deg"),
        allowed_slides=int(effective.get("allowed_slides", 0)),
    )
    defects.extend(mold_defects)
    return defects, form_assess


def _dedupe_undirected_axes(
    candidates: list[tuple[str, np.ndarray, bool]],
    max_principal: int = 3,
) -> list[tuple[str, np.ndarray, bool]]:
    """Keep 3 unique cardinal axes (+Z, +Y, +X) plus up to max_principal deduplicated principal axes."""
    cos_1deg = math.cos(math.radians(1.0))
    groups: list[tuple[str, np.ndarray, bool]] = []
    prin_count = 0
    for label, vec, is_card in candidates:
        if any(abs(float(np.dot(vec, g_vec))) >= cos_1deg for _, g_vec, _ in groups):
            continue
        if not is_card:
            if prin_count >= max_principal:
                continue
            prin_count += 1
        groups.append((label, vec, is_card))
    return groups


_SIMPLE_SETUPS = frozenset({"3-axis (1 setup)", "3-axis (1 flip)"})


def _run_orientation_tournament(
    mesh: trimesh.Trimesh,
    build_axis: str = "AUTO",
    flip_part: bool = False,
    profile: Optional[dict[str, Any]] = None,
    overrides: Optional[CustomOverrides] = None,
) -> tuple[trimesh.Trimesh, str, Optional[list[DefectRegion]], Optional[dict[str, Any]]]:
    """Select the best orientation via a fast DFM score tournament (for AUTO) or manual axis."""
    base_prof = profile or {}
    effective, allow_flips, _, _ = _merge_profile_and_overrides(base_prof, overrides)
    axis_key = (build_axis or "AUTO").upper()
    is_auto = axis_key == "AUTO"

    if not is_auto:
        if axis_key in {"X", "Y", "Z"}:
            chosen_label = f"+{axis_key}"
        elif axis_key in _AXIS_TO_PLUS_Z:
            chosen_label = axis_key
        else:
            chosen_label = "+Z"
        oriented, sel_label = _apply_orientation(
            mesh, chosen_label, np.array([0.0, 0.0, 1.0]), True, flip_part, False
        )
        return oriented, sel_label, None, None

    category = str(effective.get("category", "")).lower()
    process_id = str(effective.get("id", "")).lower()
    is_extrusion = (
        process_id == "aluminum_extrusion"
        or str(effective.get("allowed_tool_axes", "")).lower() == "constant_cross_section"
    )
    all_candidates = _get_orientation_candidates(mesh)
    total_area = float(mesh.area)

    if is_extrusion:
        auto_reason = "Auto: Extrusion Axis"
        max_ccd_mm = float(
            effective.get("max_ccd_mm")
            or effective.get("circumscribing_circle_mm")
            or 250.0
        )
        axes = _dedupe_undirected_axes(all_candidates, max_principal=3)
        best_rank: tuple[Any, ...] | None = None
        best_mesh: Optional[trimesh.Trimesh] = None
        best_label = "+Z"
        best_meta: tuple[str, np.ndarray, bool] = ("+Z", np.array([0.0, 0.0, 1.0]), True)

        for label, up_vec, is_card in axes:
            cand_mesh, cand_str = _apply_orientation(
                mesh, label, up_vec, is_card, False, True, auto_reason
            )
            _, machined_pct, _ = compute_die_profile(cand_mesh, max_slices=18)
            extents = np.asarray(cand_mesh.extents, dtype=np.float64)
            ccd_approx = float(math.hypot(extents[0], extents[1]))
            is_within_ccd = 1 if ccd_approx <= max_ccd_mm else 0
            axis_length = float(extents[2])
            rank = (is_within_ccd, -round(machined_pct, 1), axis_length, 1 if is_card else 0)
            if best_rank is None or rank > best_rank:
                best_rank = rank
                best_mesh = cand_mesh
                best_label = cand_str
                best_meta = (label, up_vec, is_card)

        # flip_part is intentionally ignored in AUTO mode
        return best_mesh, best_label, None, None  # type: ignore[return-value]

    if category == "additive":
        auto_reason = "Auto: Best Score"
        best_rank = None
        best_bundle: Optional[tuple[trimesh.Trimesh, str, list[DefectRegion], Any, tuple[str, np.ndarray, bool]]] = None

        for label, up_vec, is_card in all_candidates:
            cand_mesh, cand_str = _apply_orientation(
                mesh, label, up_vec, is_card, False, True, auto_reason
            )
            defects, add_assess = _run_additive_orientation_checks(cand_mesh, effective)
            face_areas = np.asarray(cand_mesh.area_faces, dtype=np.float64)
            partial_score = _compute_score(defects, total_area, face_areas)
            critical_count = sum(1 for d in defects if d.severity == "critical")
            overhang_area = sum(
                float(np.sum(face_areas[np.asarray(d.face_indices, dtype=np.int64)]))
                for d in defects
                if d.defect_type == "overhang" and d.face_indices
            )
            base_ratio = _flat_base_ratio(cand_mesh)
            z_height = float(cand_mesh.extents[2])
            rank = (
                partial_score,
                -critical_count,
                -overhang_area,
                base_ratio,
                -z_height,
                1 if is_card else 0,
            )
            if best_rank is None or rank > best_rank:
                best_rank = rank
                best_bundle = (cand_mesh, cand_str, defects, add_assess, (label, up_vec, is_card))

        assert best_bundle is not None
        win_mesh, win_str, win_defects, win_assess, _ = best_bundle
        return win_mesh, win_str, win_defects, {"additive_assessment": win_assess}

    if category == "subtractive":
        auto_reason = "Auto: Best Score"
        card_cands = [c for c in all_candidates if c[2]]
        prin_cands = [c for c in all_candidates if not c[2]][:2]
        eval_cands = card_cands + prin_cands

        best_rank = None
        best_bundle = None

        for label, up_vec, is_card in eval_cands:
            cand_mesh, cand_str = _apply_orientation(
                mesh, label, up_vec, is_card, False, True, auto_reason
            )
            defects, cnc_assess = _run_subtractive_orientation_checks(
                cand_mesh, effective, allow_flips
            )
            face_areas = np.asarray(cand_mesh.area_faces, dtype=np.float64)
            partial_score = _compute_score(
                defects, total_area, face_areas, cnc_assessment=cnc_assess
            )
            critical_count = sum(1 for d in defects if d.severity == "critical")
            required_flips = cnc_assess.flips_required if cnc_assess is not None else 0
            base_ratio = _flat_base_ratio(cand_mesh)
            has_flat_base = 1 if base_ratio >= 0.04 else 0
            vis_pct = 0.0
            if cnc_assess is not None:
                vis_map = cnc_assess.accessible_face_pct or {}
                vis_pct = float(vis_map.get("z_plus", 0.0)) + float(vis_map.get("z_both", 0.0))
            # Corners are only judged along the tool, so a part tipped on its side can hide its sharp
            # pocket corners. A machinist would not add setups for that: prefer one or two setups.
            simple_setup = (
                critical_count == 0
                and cnc_assess is not None
                and cnc_assess.min_axes_required in _SIMPLE_SETUPS
            )
            rank = (
                1 if simple_setup else 0,
                partial_score,
                -critical_count,
                -required_flips,
                -len(defects),
                has_flat_base,
                round(base_ratio, 3),
                round(vis_pct, 3),
                1 if is_card else 0,
            )
            if best_rank is None or rank > best_rank:
                best_rank = rank
                best_bundle = (cand_mesh, cand_str, defects, cnc_assess, (label, up_vec, is_card))

        assert best_bundle is not None
        win_mesh, win_str, win_defects, win_assess, _ = best_bundle
        return win_mesh, win_str, win_defects, {"cnc_assessment": win_assess}

    if category == "formative":
        auto_reason = "Auto: Best Mold Pull"
        axis_groups = _dedupe_undirected_axes(all_candidates, max_principal=3)
        best_rank = None
        best_bundle = None

        for label, up_vec, is_card in axis_groups:
            cand_mesh, cand_str = _apply_orientation(
                mesh, label, up_vec, is_card, False, True, auto_reason
            )
            defects, form_assess = _run_formative_orientation_checks(cand_mesh, effective)
            face_areas = np.asarray(cand_mesh.area_faces, dtype=np.float64)
            partial_score = _compute_score(defects, total_area, face_areas)
            critical_count = sum(1 for d in defects if d.severity == "critical")
            undercut_cm2 = form_assess.undercut_area_cm2 if form_assess is not None else 0.0
            neg_draft_cm2 = form_assess.negative_draft_area_cm2 if form_assess is not None else 0.0
            draft_pct = form_assess.draft_compliance_pct if form_assess is not None else 100.0
            rank = (
                0 if _has_blocking_defect(defects) else 1,
                partial_score,
                -critical_count,
                -undercut_cm2,
                -neg_draft_cm2,
                draft_pct,
                1 if is_card else 0,
            )
            if best_rank is None or rank > best_rank:
                best_rank = rank
                best_bundle = (cand_mesh, cand_str, defects, form_assess, (label, up_vec, is_card))

        assert best_bundle is not None
        win_mesh, win_str, win_defects, win_assess, win_meta = best_bundle
        w_label, w_vec, w_card = win_meta

        # Pick +axis vs -axis polarity by whichever has the larger flat base resting on Z=0
        neg_label = f"-{w_label[-1]}" if w_card else w_label
        neg_vec = -w_vec
        neg_mesh, neg_str = _apply_orientation(
            mesh, neg_label, neg_vec, w_card, False, True, auto_reason
        )
        pos_base = _flat_base_ratio(win_mesh)
        neg_base = _flat_base_ratio(neg_mesh)

        if neg_base > pos_base + 1e-6:
            w_label, w_vec = neg_label, neg_vec
            win_mesh, win_str = neg_mesh, neg_str
            win_defects, win_assess = _run_formative_orientation_checks(win_mesh, effective)

        return win_mesh, win_str, win_defects, {"formative_assessment": win_assess}

    # Generic fallback for any other category
    best_score = -math.inf
    best_meta = ("+Z", np.array([0.0, 0.0, 1.0]), True)
    best_mesh = None
    best_str = "+Z"
    max_extent = max(float(np.max(mesh.extents)), 1e-12)
    for label, up_vec, is_card in all_candidates:
        cand_mesh, cand_str = _apply_orientation(mesh, label, up_vec, is_card, False, True, "Auto")
        norm_h = float(cand_mesh.extents[2]) / max_extent
        score = (_flat_base_ratio(cand_mesh) * 2.0) + (1.0 - norm_h) + (0.03 if is_card else 0.0)
        if score > best_score:
            best_score = score
            best_mesh = cand_mesh
            best_str = cand_str
            best_meta = (label, up_vec, is_card)
    return best_mesh, best_str, None, None  # type: ignore[return-value]


def orient_mesh(
    mesh: trimesh.Trimesh,
    build_axis: str = "AUTO",
    flip_part: bool = False,
    profile: Optional[dict[str, Any]] = None,
    overrides: Optional[CustomOverrides] = None,
) -> tuple[trimesh.Trimesh, str]:
    """Orient mesh using the score-driven orientation tournament so the best axis maps to +Z."""
    oriented, selected_orientation, _, _ = _run_orientation_tournament(
        mesh=mesh,
        build_axis=build_axis,
        flip_part=flip_part,
        profile=profile,
        overrides=overrides,
    )
    return oriented, selected_orientation


def get_orientation_matrix(
    mesh: trimesh.Trimesh,
    build_axis: str = "AUTO",
    flip_part: bool = False,
    profile: Optional[dict[str, Any]] = None,
    overrides: Optional[CustomOverrides] = None,
) -> np.ndarray:
    """Compute the exact 4x4 alignment matrix mapping the raw CAD mesh to orient_mesh's +Z frame."""
    p = np.asarray(mesh.vertices, dtype=np.float64)
    if len(p) < 3:
        return np.eye(4, dtype=np.float64)

    oriented, _ = orient_mesh(
        mesh.copy(),
        build_axis=build_axis,
        flip_part=flip_part,
        profile=profile,
        overrides=overrides,
    )
    q = np.asarray(oriented.vertices, dtype=np.float64)
    if q.shape != p.shape:
        return np.eye(4, dtype=np.float64)

    # Recover exact rigid transform (R, t) from 1:1 indexed vertex pairs Q = R @ P + t
    p_mean = p.mean(axis=0)
    q_mean = q.mean(axis=0)
    h = (p - p_mean).T @ (q - q_mean)
    u, _, vt = np.linalg.svd(h)
    r = vt.T @ u.T
    if float(np.linalg.det(r)) < 0.0:
        vt[-1, :] *= -1.0
        r = vt.T @ u.T
    t = q_mean - (r @ p_mean)

    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = r
    mat[:3, 3] = t
    return mat


# Slider key in a process profile -> the CustomOverrides field and effective setting it controls
_SLIDER_SETTINGS = {
    "endmill_diameter_mm": "tool_diameter_mm",
    "max_cut_depth_mm": "max_cut_depth_mm",
    "max_setups": "max_setups",
    "max_tilt_angle_deg": "max_tilt_angle_deg",
    "nozzle_diameter_mm": "nozzle_diameter_mm",
    "layer_height_mm": "layer_height_mm",
    "build_plate_xy_mm": "build_plate_xy_mm",
    "shore_hardness_a": "shore_hardness_a",
    "min_escape_hole_mm": "min_escape_hole_mm",
    "min_internal_corner_radius_mm": "min_internal_corner_radius_mm",
}


def _merge_profile_and_overrides(
    profile: dict[str, Any],
    overrides: Optional[CustomOverrides],
) -> tuple[dict[str, Any], bool, str, bool]:
    """Merge optional user overrides on top of a base process profile."""
    effective = dict(profile)
    allow_flips = bool(effective.get("supports_flips", True))
    build_axis = "AUTO"
    flip_part = False

    # Start from the sliders' own defaults, so the shootout judges a part the same way the UI does
    for slider in profile.get("customizable_sliders") or []:
        setting = _SLIDER_SETTINGS.get(str(slider.get("key")))
        if setting is not None and slider.get("default") is not None:
            effective[setting] = slider["default"]

    if overrides is not None:
        for setting in _SLIDER_SETTINGS.values():
            value = getattr(overrides, setting)
            if value is not None:
                effective[setting] = value
        if overrides.max_tool_reach_ratio is not None:
            effective["max_pocket_depth_to_width_ratio"] = overrides.max_tool_reach_ratio
        if overrides.min_wall_mm is not None:
            effective["min_wall_mm"] = overrides.min_wall_mm
        if overrides.max_wall_mm is not None:
            effective["max_wall_mm"] = overrides.max_wall_mm
        if overrides.max_overhang_deg is not None:
            effective["max_overhang_deg"] = overrides.max_overhang_deg
        if overrides.min_draft_deg is not None:
            effective["min_draft_deg"] = overrides.min_draft_deg
        if overrides.allow_flips is not None:
            allow_flips = overrides.allow_flips
        if overrides.allowed_slides is not None:
            effective["allowed_slides"] = overrides.allowed_slides
        if overrides.max_ccd_mm is not None:
            effective["max_ccd_mm"] = overrides.max_ccd_mm
        if overrides.max_wall_ratio is not None:
            effective["max_wall_ratio"] = overrides.max_wall_ratio
        if overrides.max_tongue_ratio is not None:
            effective["max_tongue_ratio"] = overrides.max_tongue_ratio
        build_axis = overrides.build_axis
        flip_part = overrides.flip_part

    if str(effective.get("category", "")).lower() == "additive":
        effective = apply_print_settings(effective)
    return effective, allow_flips, build_axis, flip_part


def prepare_mesh_payload(mesh: trimesh.Trimesh) -> MeshPayload:
    """Serialize a Trimesh into compact base64 float32/uint32 binary buffers for Three.js."""
    verts = np.ascontiguousarray(mesh.vertices, dtype=np.float32)
    faces = np.ascontiguousarray(mesh.faces, dtype=np.uint32)
    return MeshPayload(
        vertices_b64=base64.b64encode(verts.tobytes()).decode("ascii"),
        faces_b64=base64.b64encode(faces.tobytes()).decode("ascii"),
        vertex_count=int(verts.shape[0]),
        face_count=int(faces.shape[0]),
    )


def analyze_trimesh(
    mesh: trimesh.Trimesh,
    filename: str,
    profile: dict[str, Any],
    overrides: Optional[CustomOverrides] = None,
    include_mesh: bool = True,
) -> AnalyzeResponse:
    """Orient a copy of an already-loaded Trimesh, run all DFM checks, and log stage timings."""
    t_total_start = time.perf_counter()
    effective, allow_flips, build_axis, flip_part = _merge_profile_and_overrides(profile, overrides)

    t0 = time.perf_counter()
    if str(effective.get("category", "")).lower() == "subtractive":
        # Cached on the mesh, so every orientation candidate copied from it can reuse the result
        find_internal_fillets(mesh)
    work_mesh, selected_orientation, pre_defects, pre_assess = _run_orientation_tournament(
        mesh=mesh,
        build_axis=build_axis,
        flip_part=flip_part,
        profile=profile,
        overrides=overrides,
    )
    t_orient_ms = (time.perf_counter() - t0) * 1000.0

    defects: list[DefectRegion] = []
    category = str(effective.get("category", "")).lower()
    process_id = str(effective.get("id", "unknown"))
    is_extrusion = (
        process_id == "aluminum_extrusion"
        or str(effective.get("allowed_tool_axes", "")).lower() == "constant_cross_section"
    )

    cnc_assessment = None
    additive_assessment = None
    formative_assessment = None
    extrusion_assessment = None

    if is_extrusion:
        envelope_defect = check_envelope(work_mesh, effective.get("envelope_mm"))
        if envelope_defect is not None:
            defects.append(envelope_defect)

        t_angles_ms = 0.0
        t3 = time.perf_counter()
        wall_defects = check_wall_thickness(
            mesh=work_mesh,
            min_wall_mm=effective.get("min_wall_mm"),
            max_wall_mm=effective.get("max_wall_mm"),
            exclude_z_caps=True,
        )
        defects.extend(wall_defects)
        t_wall_ms = (time.perf_counter() - t3) * 1000.0

        t2 = time.perf_counter()
        max_ccd = float(
            effective.get("max_ccd_mm")
            or effective.get("circumscribing_circle_mm")
            or 250.0
        )
        max_wall_ratio = float(
            effective.get("max_wall_ratio")
            or effective.get("max_wall_thickness_ratio")
            or 4.0
        )
        extrusion_assessment, extrusion_defects = check_extrusion(
            mesh=work_mesh,
            max_ccd_mm=max_ccd,
            max_wall_ratio=max_wall_ratio,
            max_tongue_ratio=float(
                effective.get("max_tongue_ratio")
                or effective.get("max_pocket_depth_to_width_ratio")
                or 3.0
            ),
        )
        defects.extend(extrusion_defects)
        t_access_ms = (time.perf_counter() - t2) * 1000.0
    else:
        if pre_defects is not None and pre_assess is not None:
            # Reuse winning tournament candidate's already-computed checks
            defects.extend(pre_defects)
            cnc_assessment = pre_assess.get("cnc_assessment")
            additive_assessment = pre_assess.get("additive_assessment")
            formative_assessment = pre_assess.get("formative_assessment")
            t_angles_ms = 0.0
            t_access_ms = 0.0
        else:
            envelope_defect = check_envelope(work_mesh, effective.get("envelope_mm"))
            if envelope_defect is not None:
                defects.append(envelope_defect)

            t1 = time.perf_counter()
            if category != "formative":
                angle_defects = check_angles(
                    mesh=work_mesh,
                    max_overhang_deg=effective.get("max_overhang_deg"),
                    min_draft_deg=effective.get("min_draft_deg"),
                    build_axis="Z",
                )
                defects.extend(angle_defects)
            else:
                angle_defects = []
            t_angles_ms = (time.perf_counter() - t1) * 1000.0

            t2 = time.perf_counter()
            if category == "subtractive":
                cnc_assessment, accessibility_defects = check_accessibility(
                    mesh=work_mesh,
                    allowed_tool_axes=str(effective.get("allowed_tool_axes", "none")),
                    allow_flips=allow_flips,
                    build_axis="Z",
                    category="subtractive",
                    max_setups=effective.get("max_setups"),
                    max_tilt_deg=effective.get("max_tilt_angle_deg"),
                )
                defects.extend(accessibility_defects)
                corner_r = _corner_radius_from_profile(effective)
                if corner_r is not None:
                    corner_defect = check_internal_corners(work_mesh, corner_r, vertical_only=True)
                    if corner_defect is not None:
                        defects.append(corner_defect)
                defects.extend(_tool_reach_defects(work_mesh, effective, allow_flips))
            elif category == "additive":
                overhang_faces: list[int] = []
                for d in angle_defects:
                    if d.defect_type == "overhang":
                        overhang_faces.extend(d.face_indices)
                additive_assessment = compute_additive_assessment(work_mesh, overhang_faces)
            elif category == "formative":
                formative_assessment, mold_defects = check_mold_pull_and_draft(
                    mesh=work_mesh,
                    min_draft_deg=effective.get("min_draft_deg"),
                    allowed_slides=int(effective.get("allowed_slides", 0)),
                )
                defects.extend(mold_defects)
            t_access_ms = (time.perf_counter() - t2) * 1000.0

        # These do not depend on the orientation, so once on the winner is enough
        t2 = time.perf_counter()
        if process_id == "die_casting":
            corner_r = effective.get("min_internal_corner_radius_mm")
            if corner_r is not None:
                corner_defect = check_internal_corners(
                    work_mesh, float(corner_r), vertical_only=False
                )
                if corner_defect is not None:
                    defects.append(corner_defect)
        elif effective.get("min_escape_hole_mm") is not None:
            defects.extend(check_trapped_powder(work_mesh, float(effective["min_escape_hole_mm"])))
        t_access_ms += (time.perf_counter() - t2) * 1000.0

        # Wall thickness is rotation-invariant; always run once on the winning orientation
        t3 = time.perf_counter()
        wall_defects = check_wall_thickness(
            mesh=work_mesh,
            min_wall_mm=effective.get("min_wall_mm"),
            max_wall_mm=effective.get("max_wall_mm"),
        )
        defects.extend(wall_defects)  # type: ignore[arg-type]
        t_wall_ms = (time.perf_counter() - t3) * 1000.0

    score, verdict = _score_and_verdict(work_mesh, defects, cnc_assessment=cnc_assessment)
    t_total_ms = (time.perf_counter() - t_total_start) * 1000.0
    print(
        f"[ForgeDFM] {filename} ({process_id}, {len(work_mesh.faces)} tris) | "
        f"orient={t_orient_ms:.0f}ms angles={t_angles_ms:.0f}ms "
        f"access={t_access_ms:.0f}ms wall={t_wall_ms:.0f}ms total={t_total_ms:.0f}ms",
        flush=True,
    )

    report = GeometryReport(
        filename=filename,
        process_id=process_id,
        bounding_box_mm=[round(float(v), 2) for v in work_mesh.extents],
        volume_cm3=round(float(abs(work_mesh.volume)) / 1000.0, 3),
        surface_area_cm2=round(float(work_mesh.area) / 100.0, 3),
        is_watertight=bool(work_mesh.is_watertight),
        triangle_count=int(len(work_mesh.faces)),
        manufacturability_score=score,
        verdict=verdict,
        selected_orientation=selected_orientation,
        elapsed_ms=round(t_total_ms, 1),
        cnc_assessment=cnc_assessment,
        additive_assessment=additive_assessment,
        formative_assessment=formative_assessment,
        extrusion_assessment=extrusion_assessment,
        defects=defects,
    )
    report.cost_estimate = estimate_cost(report)

    mesh_payload = (
        prepare_mesh_payload(work_mesh)
        if include_mesh
        else MeshPayload(vertices_b64="", faces_b64="", vertex_count=0, face_count=0)
    )
    return AnalyzeResponse(report=report, mesh=mesh_payload)


def _build_key_finding(report: GeometryReport) -> str:
    """Summarize the single most actionable outcome for a shootout row."""
    if report.cnc_assessment is not None:
        axes = report.cnc_assessment.min_axes_required
        sharp = any(d.defect_type == "sharp_internal_corner" for d in report.defects)
        return f"{axes} • sharp corner(s)" if sharp else axes

    if report.extrusion_assessment is not None:
        ext = report.extrusion_assessment
        if not ext.is_constant_cross_section:
            return f"Non-extrudable ({ext.machined_away_pct:.0f}% machined away)"
        if ext.secondary_ops_needed:
            return f"{ext.profile_type} extrusion + CNC ops"
        return f"{ext.profile_type} extrusion • CCD {ext.circumscribing_circle_mm:.0f} mm"

    if report.formative_assessment is not None:
        fa = report.formative_assessment
        total_uc = fa.internal_undercut_regions + fa.external_undercut_regions
        if total_uc == 0 and fa.negative_draft_area_cm2 <= 0:
            return "Straight 2-part pull • 0 undercuts"
        parts: list[str] = []
        if fa.internal_undercut_regions > 0:
            parts.append(f"{fa.internal_undercut_regions} int. lifter/core")
        if fa.external_undercut_regions > 0:
            parts.append(f"{fa.external_undercut_regions} ext. slide")
        if fa.negative_draft_area_cm2 > 0:
            parts.append("die-lock draft")
        return " • ".join(parts) if parts else f"{fa.undercut_area_cm2:.1f} cm² undercut"

    if report.additive_assessment is not None:
        add = report.additive_assessment
        return f"{add.support_risk} support risk • {add.overhang_area_cm2:.1f} cm² overhang"

    crit = next((d for d in report.defects if d.severity == "critical"), None)
    if crit is not None:
        return crit.defect_type.replace("_", " ").title()
    return "No major defects"


def run_process_shootout(
    mesh: trimesh.Trimesh,
    filename: str,
    profiles: list[dict[str, Any]],
) -> ShootoutResponse:
    """Rank all configured manufacturing processes for a cached mesh without serializing geometry."""
    t_start = time.perf_counter()
    items: list[ShootoutItem] = []

    for profile in profiles:
        res = analyze_trimesh(
            mesh=mesh,
            filename=filename,
            profile=profile,
            overrides=None,
            include_mesh=False,
        )
        rep = res.report
        critical_count = sum(1 for d in rep.defects if d.severity == "critical")
        items.append(
            ShootoutItem(
                process_id=rep.process_id,
                process_name=str(profile.get("name", rep.process_id)),
                category=str(profile.get("category", "")),
                score=rep.manufacturability_score,
                verdict=rep.verdict,
                selected_orientation=rep.selected_orientation,
                defect_count=len(rep.defects),
                critical_count=critical_count,
                key_finding=_build_key_finding(rep),
                cost_estimate=rep.cost_estimate,
            )
        )

    items.sort(key=lambda item: (-item.score, item.critical_count))
    elapsed_ms = int(round((time.perf_counter() - t_start) * 1000.0))
    return ShootoutResponse(filename=filename, elapsed_ms=elapsed_ms, results=items)


def analyze_mesh(
    file_bytes: bytes,
    filename: str,
    profile: dict[str, Any],
    overrides: Optional[CustomOverrides] = None,
) -> AnalyzeResponse:
    """Load a CAD file and run DFM analysis in one step."""
    mesh = load_cad_mesh(file_bytes=file_bytes, filename=filename)
    return analyze_trimesh(mesh=mesh, filename=filename, profile=profile, overrides=overrides)
