from __future__ import annotations

import base64
import math
import time
from typing import Any, Literal, Optional

import numpy as np
import trimesh

from backend.app.kernel.checks import (
    batched_ray_any,
    check_accessibility,
    check_angles,
    check_envelope,
    check_extrusion,
    check_mold_pull_and_draft,
    check_sharp_internal_corners,
    check_wall_thickness,
    compute_additive_assessment,
    compute_axis_profile_consistency,
    sample_faces,
)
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


def orient_mesh(
    mesh: trimesh.Trimesh,
    build_axis: str = "AUTO",
    flip_part: bool = False,
    profile: Optional[dict[str, Any]] = None,
    overrides: Optional[CustomOverrides] = None,
) -> tuple[trimesh.Trimesh, str]:
    """Orient mesh using process-aware auto-alignment so the build/pull axis maps to +Z."""
    axis_key = (build_axis or "AUTO").upper()
    is_auto = axis_key == "AUTO"
    auto_reason = "Auto"
    chosen_is_cardinal = True
    best_up_vec = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    if is_auto:
        normals = np.asarray(mesh.face_normals, dtype=np.float64)
        centroids = np.asarray(mesh.triangles_center, dtype=np.float64)
        areas = np.asarray(mesh.area_faces, dtype=np.float64)
        vertices = np.asarray(mesh.vertices, dtype=np.float64)

        total_area = max(float(np.sum(areas)), 1e-12)
        max_extent = max(float(np.max(mesh.extents)), 1e-12)
        cos_5deg = math.cos(math.radians(5.0))
        CARDINAL_BONUS = 0.03

        prof = profile or {}
        category = str(prof.get("category", "")).lower()
        is_extrusion = (
            str(prof.get("id", "")).lower() == "aluminum_extrusion"
            or str(prof.get("allowed_tool_axes", "")).lower() == "constant_cross_section"
        )
        max_overhang_deg = (
            float(overrides.max_overhang_deg)
            if (overrides is not None and overrides.max_overhang_deg is not None)
            else float(prof.get("max_overhang_deg") or 45.0)
        )
        min_draft_deg = (
            float(overrides.min_draft_deg)
            if (overrides is not None and overrides.min_draft_deg is not None)
            else float(prof.get("min_draft_deg") or 1.0)
        )

        best_label = "+Z"
        best_score = -math.inf

        if is_extrusion:
            auto_reason = "Auto: Extrusion Axis"
            extents = np.asarray(mesh.extents, dtype=np.float64)
            max_dim = max(float(np.max(extents)), 1e-12)
            for axis_idx, label in ((0, "+X"), (1, "+Y"), (2, "+Z")):
                consistency_pct, _, _ = compute_axis_profile_consistency(
                    mesh, axis_idx=axis_idx, n_slices=5
                )
                score = (consistency_pct * 3.0) + (float(extents[axis_idx]) / max_dim * 20.0)
                if score > best_score:
                    best_score = score
                    best_label = label
                    best_up_vec = _AXIS_TO_PLUS_Z[label].T @ np.array([0.0, 0.0, 1.0])
                    chosen_is_cardinal = True
        elif category == "additive":
            auto_reason = "Auto: Min Overhang"
            for label, up_vec, is_card in _get_orientation_candidates(mesh):
                vert_proj = vertices @ up_vec
                min_proj = float(np.min(vert_proj))
                max_proj = float(np.max(vert_proj))
                norm_height = (max_proj - min_proj) / max_extent

                centroid_proj = centroids @ up_vec
                dots = normals @ up_vec
                abs_dots = np.clip(np.abs(dots), 0.0, 1.0)
                overhang_deg = np.degrees(np.arcsin(abs_dots))
                overhang_mask = (
                    (dots < -0.05)
                    & (centroid_proj > (min_proj + 1.0))
                    & (overhang_deg > max_overhang_deg)
                )
                overhang_area_ratio = float(np.sum(areas[overhang_mask])) / total_area

                bed_mask = (dots <= -cos_5deg) & (centroid_proj <= (min_proj + 0.5))
                bed_contact_ratio = float(np.sum(areas[bed_mask])) / total_area

                score = (
                    (-5.0 * overhang_area_ratio)
                    + (2.0 * bed_contact_ratio)
                    - (0.5 * norm_height)
                    + (CARDINAL_BONUS if is_card else 0.0)
                )
                if score > best_score:
                    best_score = score
                    best_label = label
                    best_up_vec = up_vec
                    chosen_is_cardinal = is_card

        elif category == "formative":
            auto_reason = "Auto: Best Mold Pull"
            sample_idx = sample_faces(mesh, 500)
            s_normals = normals[sample_idx]
            s_centroids = centroids[sample_idx]
            s_areas = areas[sample_idx]
            s_total_area = max(float(np.sum(s_areas)), 1e-12)
            sin_draft = math.sin(math.radians(min_draft_deg))

            # Deduplicate undirected axes (+/- share pull visibility & draft compliance)
            candidates = _get_orientation_candidates(mesh)
            axis_groups: list[tuple[str, np.ndarray, bool]] = []
            for label, vec, is_card in candidates:
                if any(abs(float(np.dot(vec, g_vec))) >= math.cos(math.radians(1.0)) for _, g_vec, _ in axis_groups):
                    continue
                axis_groups.append((label, vec, is_card))

            best_axis_label = "+Z"
            best_axis_vec = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            best_is_card = True

            for axis_label, axis_vec, is_card in axis_groups:
                vert_proj = vertices @ axis_vec
                norm_height = (float(np.max(vert_proj)) - float(np.min(vert_proj))) / max_extent

                vis = np.zeros(sample_idx.size, dtype=bool)
                vis = _sample_direction_visibility(mesh, s_centroids, s_normals, axis_vec, vis)
                vis = _sample_direction_visibility(mesh, s_centroids, s_normals, -axis_vec, vis)
                pull_vis_ratio = float(np.sum(s_areas[vis])) / s_total_area

                abs_dots = np.clip(np.abs(s_normals @ axis_vec), 0.0, 1.0)
                wall_mask = abs_dots <= 0.7
                wall_area = float(np.sum(s_areas[wall_mask]))
                if wall_area > 1e-12:
                    draft_ok = wall_mask & (abs_dots >= sin_draft)
                    draft_compliance_ratio = float(np.sum(s_areas[draft_ok])) / wall_area
                else:
                    draft_compliance_ratio = 1.0

                score = (
                    (3.5 * pull_vis_ratio)
                    + (1.5 * draft_compliance_ratio)
                    - (0.3 * norm_height)
                    + (CARDINAL_BONUS if is_card else 0.0)
                )
                if score > best_score:
                    best_score = score
                    best_axis_label = axis_label
                    best_axis_vec = axis_vec
                    best_is_card = is_card

            # Choose + vs - polarity so the broader/flatter base rests on Z=0
            pos_proj = vertices @ best_axis_vec
            pos_min = float(np.min(pos_proj))
            pos_c_proj = centroids @ best_axis_vec
            pos_base = float(
                np.sum(areas[((normals @ (-best_axis_vec)) >= cos_5deg) & (pos_c_proj <= pos_min + 0.5)])
            )

            neg_vec = -best_axis_vec
            neg_proj = vertices @ neg_vec
            neg_min = float(np.min(neg_proj))
            neg_c_proj = centroids @ neg_vec
            neg_base = float(
                np.sum(areas[((normals @ (-neg_vec)) >= cos_5deg) & (neg_c_proj <= neg_min + 0.5)])
            )

            if neg_base > pos_base + 1e-6:
                best_up_vec = neg_vec
                if best_is_card:
                    axis_letter = best_axis_label[-1]
                    best_label = f"-{axis_letter}"
                else:
                    best_label = "Principal Axis"
            else:
                best_up_vec = best_axis_vec
                best_label = best_axis_label if best_is_card else "Principal Axis"
            chosen_is_cardinal = best_is_card

        elif category == "subtractive":
            auto_reason = "Auto: Best CNC Access"
            sample_idx = sample_faces(mesh, 500)
            s_normals = normals[sample_idx]
            s_centroids = centroids[sample_idx]
            s_areas = areas[sample_idx]
            s_total_area = max(float(np.sum(s_areas)), 1e-12)

            for label, up_vec, is_card in _get_orientation_candidates(mesh):
                vert_proj = vertices @ up_vec
                min_proj = float(np.min(vert_proj))
                max_proj = float(np.max(vert_proj))
                norm_height = (max_proj - min_proj) / max_extent

                base_mask = ((s_centroids @ up_vec) <= (min_proj + 0.20)) & ((s_normals @ up_vec) < -0.95)
                vis_plus = _sample_direction_visibility(mesh, s_centroids, s_normals, up_vec, base_mask)
                vis_both = _sample_direction_visibility(mesh, s_centroids, s_normals, -up_vec, vis_plus)

                plus_z_vis = float(np.sum(s_areas[vis_plus])) / s_total_area
                both_z_vis = float(np.sum(s_areas[vis_both])) / s_total_area

                score = (
                    (3.0 * plus_z_vis)
                    + (2.0 * both_z_vis)
                    - (0.3 * norm_height)
                    + (CARDINAL_BONUS if is_card else 0.0)
                )
                if score > best_score:
                    best_score = score
                    best_label = label
                    best_up_vec = up_vec
                    chosen_is_cardinal = is_card

        else:
            for label, up_vec, is_card in _get_orientation_candidates(mesh):
                vert_proj = vertices @ up_vec
                min_proj = float(np.min(vert_proj))
                max_proj = float(np.max(vert_proj))
                normalized_height = (max_proj - min_proj) / max_extent

                centroid_proj = centroids @ up_vec
                downward_align = normals @ (-up_vec)
                bottom_mask = (downward_align >= cos_5deg) & (centroid_proj <= (min_proj + 0.5))
                bottom_contact_area_ratio = float(np.sum(areas[bottom_mask])) / total_area

                score = (
                    (bottom_contact_area_ratio * 2.0)
                    + (1.0 - normalized_height)
                    + (CARDINAL_BONUS if is_card else 0.0)
                )
                if score > best_score:
                    best_score = score
                    best_label = label
                    best_up_vec = up_vec
                    chosen_is_cardinal = is_card

        chosen_label = best_label if chosen_is_cardinal else "Principal Axis"
    elif axis_key in {"X", "Y", "Z"}:
        chosen_label = f"+{axis_key}"
    elif axis_key in _AXIS_TO_PLUS_Z:
        chosen_label = axis_key
    else:
        chosen_label = "+Z"

    if is_auto and not chosen_is_cardinal:
        rot_3x3 = _rotation_to_plus_z(best_up_vec)
    else:
        rot_3x3 = _AXIS_TO_PLUS_Z[chosen_label]

    if flip_part:
        flip_x_180 = _AXIS_TO_PLUS_Z["-Z"]
        rot_3x3 = flip_x_180 @ rot_3x3

    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = rot_3x3

    if not np.allclose(rot_3x3, np.eye(3)):
        mesh.apply_transform(transform)

    # For non-cardinal principal-axis alignment, yaw around Z so longest XY principal axis aligns to +X
    if is_auto and not chosen_is_cardinal:
        try:
            verts_xy = np.asarray(mesh.vertices[:, :2], dtype=np.float64)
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
                    mesh.apply_transform(yaw_t)
        except Exception:
            pass

    # Re-center X/Y at 0 and rest min Z cleanly on Z = 0.0
    bounds = mesh.bounds
    center_xy = (bounds[0][:2] + bounds[1][:2]) / 2.0
    min_z = bounds[0][2]
    mesh.apply_translation(np.array([-center_xy[0], -center_xy[1], -min_z], dtype=np.float64))

    tags: list[str] = []
    if is_auto:
        tags.append(auto_reason)
    if flip_part:
        tags.append("Flipped 180°")
    suffix = f" ({', '.join(tags)})" if tags else ""
    if is_auto and not chosen_is_cardinal:
        axis_text = "Principal Axis -> +Z"
    else:
        axis_text = "+Z" if chosen_label == "+Z" else f"{chosen_label} -> +Z"
    selected_orientation = f"{axis_text}{suffix}"

    return mesh, selected_orientation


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


def _merge_profile_and_overrides(
    profile: dict[str, Any],
    overrides: Optional[CustomOverrides],
) -> tuple[dict[str, Any], bool, str, bool]:
    """Merge optional user overrides on top of a base process profile."""
    effective = dict(profile)
    allow_flips = bool(effective.get("supports_flips", True))
    build_axis = "AUTO"
    flip_part = False

    if overrides is not None:
        if overrides.min_wall_mm is not None:
            effective["min_wall_mm"] = overrides.min_wall_mm
        if overrides.max_wall_mm is not None:
            effective["max_wall_mm"] = overrides.max_wall_mm
        if overrides.max_overhang_deg is not None:
            effective["max_overhang_deg"] = overrides.max_overhang_deg
        if overrides.min_draft_deg is not None:
            effective["min_draft_deg"] = overrides.min_draft_deg
        if overrides.tool_diameter_mm is not None:
            effective["tool_diameter_mm"] = overrides.tool_diameter_mm
        if overrides.max_cut_depth_mm is not None:
            effective["max_cut_depth_mm"] = overrides.max_cut_depth_mm
        if overrides.allow_flips is not None:
            allow_flips = overrides.allow_flips
        if overrides.allowed_slides is not None:
            effective["allowed_slides"] = overrides.allowed_slides
        if overrides.max_ccd_mm is not None:
            effective["max_ccd_mm"] = overrides.max_ccd_mm
        if overrides.max_wall_ratio is not None:
            effective["max_wall_ratio"] = overrides.max_wall_ratio
        build_axis = overrides.build_axis
        flip_part = overrides.flip_part

    return effective, allow_flips, build_axis, flip_part


def _score_and_verdict(
    mesh: trimesh.Trimesh,
    defects: list[DefectRegion],
) -> tuple[int, Literal["PASS", "PASS_WITH_CHANGES", "FAIL"]]:
    """Compute area-aware manufacturability score (0-100) and overall DFM verdict."""
    total_area = max(float(mesh.area), 1e-12)
    face_areas = np.asarray(mesh.area_faces, dtype=np.float64)
    critical_count = 0
    total_deduction = 0.0

    for d in defects:
        if d.face_indices:
            affected_area = float(np.sum(face_areas[np.asarray(d.face_indices, dtype=np.int64)]))
            area_ratio = min(1.0, affected_area / total_area)
        else:
            area_ratio = 1.0

        # Scale linearly from 0% up to 20%+ affected surface area
        scale = min(1.0, area_ratio / 0.20)
        if d.severity == "critical":
            critical_count += 1
            total_deduction += 10.0 + (15.0 * scale)
        elif d.severity == "warning":
            total_deduction += 5.0 + (7.0 * scale)

    score = max(0, min(100, int(round(100.0 - total_deduction))))

    if score >= 85 and critical_count == 0:
        verdict: Literal["PASS", "PASS_WITH_CHANGES", "FAIL"] = "PASS"
    elif score >= 50:
        verdict = "PASS_WITH_CHANGES"
    else:
        verdict = "FAIL"

    return score, verdict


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
    work_mesh = mesh.copy()
    effective, allow_flips, build_axis, flip_part = _merge_profile_and_overrides(profile, overrides)

    t0 = time.perf_counter()
    work_mesh, selected_orientation = orient_mesh(
        work_mesh,
        build_axis=build_axis,
        flip_part=flip_part,
        profile=effective,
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

    envelope_defect = check_envelope(work_mesh, effective.get("envelope_mm"))
    if envelope_defect is not None:
        defects.append(envelope_defect)

    cnc_assessment = None
    additive_assessment = None
    formative_assessment = None
    extrusion_assessment = None

    if is_extrusion:
        t_angles_ms = 0.0
        t3 = time.perf_counter()
        wall_res = check_wall_thickness(
            mesh=work_mesh,
            min_wall_mm=effective.get("min_wall_mm"),
            max_wall_mm=effective.get("max_wall_mm"),
            exclude_z_caps=True,
            return_percentiles=True,
        )
        wall_defects, wall_p5, wall_p95 = wall_res  # type: ignore[misc]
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
            wall_p5=wall_p5,
            wall_p95=wall_p95,
        )
        defects.extend(extrusion_defects)
        t_access_ms = (time.perf_counter() - t2) * 1000.0
    else:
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
            )
            defects.extend(accessibility_defects)
            corner_radius = effective.get("min_internal_corner_radius_mm")
            if corner_radius is None and effective.get("tool_diameter_mm") is not None:
                corner_radius = float(effective["tool_diameter_mm"]) / 2.0
            if corner_radius is not None and float(corner_radius) > 0.0:
                corner_defect = check_sharp_internal_corners(work_mesh, float(corner_radius))
                if corner_defect is not None:
                    defects.append(corner_defect)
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

        t3 = time.perf_counter()
        wall_defects = check_wall_thickness(
            mesh=work_mesh,
            min_wall_mm=effective.get("min_wall_mm"),
            max_wall_mm=effective.get("max_wall_mm"),
        )
        defects.extend(wall_defects)  # type: ignore[arg-type]
        t_wall_ms = (time.perf_counter() - t3) * 1000.0

    score, verdict = _score_and_verdict(work_mesh, defects)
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
            return f"Non-extrudable ({ext.profile_consistency_pct:.0f}% match)"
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
