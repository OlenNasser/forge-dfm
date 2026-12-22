from __future__ import annotations

import math
from typing import Optional, Sequence

import numpy as np
import shapely
import trimesh
from scipy.spatial import cKDTree
from shapely.geometry import GeometryCollection, MultiPolygon, Polygon

from backend.app.schemas import (
    AdditiveAssessment,
    CNCAxisAssessment,
    DefectRegion,
    ExtrusionAssessment,
    FormativeAssessment,
    PullArrow,
)

_AXIS_MAP: dict[str, np.ndarray] = {
    "X": np.array([1.0, 0.0, 0.0], dtype=np.float64),
    "Y": np.array([0.0, 1.0, 0.0], dtype=np.float64),
    "Z": np.array([0.0, 0.0, 1.0], dtype=np.float64),
}

_AXIS_INDEX: dict[str, int] = {"X": 0, "Y": 1, "Z": 2}
MAX_RAY_SAMPLES: int = 2500


def sample_faces(mesh: trimesh.Trimesh, max_samples: int = MAX_RAY_SAMPLES) -> np.ndarray:
    """Return sorted unique face indices (all faces if <= max_samples, else deterministic stride)."""
    n_faces = len(mesh.faces)
    if n_faces <= max_samples:
        return np.arange(n_faces, dtype=np.int64)
    return np.unique(np.linspace(0, n_faces - 1, max_samples, dtype=np.int64))


def batched_ray_first(
    mesh: trimesh.Trimesh,
    origins: np.ndarray,
    dirs: np.ndarray,
    batch_size: int = 512,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Chunked closest-hit ray casting (multiple_hits=False) aligned to input ray indices."""
    n = len(origins)
    hit_mask = np.zeros(n, dtype=bool)
    hit_distances = np.full(n, np.inf, dtype=np.float64)
    hit_face_indices = np.full(n, -1, dtype=np.int64)
    if n == 0:
        return hit_mask, hit_distances, hit_face_indices

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        o_chunk = origins[start:end]
        d_chunk = dirs[start:end]
        locs, idx_ray, idx_tri = mesh.ray.intersects_location(
            ray_origins=o_chunk,
            ray_directions=d_chunk,
            multiple_hits=False,
        )
        if len(idx_ray) > 0:
            idx_ray_arr = np.asarray(idx_ray, dtype=np.int64)
            global_idx = start + idx_ray_arr
            dists = np.linalg.norm(locs - o_chunk[idx_ray_arr], axis=1)
            hit_mask[global_idx] = True
            hit_distances[global_idx] = dists
            hit_face_indices[global_idx] = np.asarray(idx_tri, dtype=np.int64)

    return hit_mask, hit_distances, hit_face_indices


def batched_ray_any(
    mesh: trimesh.Trimesh,
    origins: np.ndarray,
    dirs: np.ndarray,
    batch_size: int = 512,
) -> np.ndarray:
    """Chunked any-hit ray casting aligned to input ray indices."""
    n = len(origins)
    hits = np.zeros(n, dtype=bool)
    if n == 0:
        return hits

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        hits[start:end] = mesh.ray.intersects_any(origins[start:end], dirs[start:end])

    return hits


def _get_axis_vector(build_axis: str) -> np.ndarray:
    """Return the unit vector corresponding to the requested build axis."""
    return _AXIS_MAP.get(build_axis.upper(), _AXIS_MAP["Z"])


def _get_axis_index(build_axis: str) -> int:
    """Return the coordinate index (0, 1, or 2) for the requested build axis."""
    return _AXIS_INDEX.get(build_axis.upper(), 2)


def _weighted_centroid(mesh: trimesh.Trimesh, face_indices: np.ndarray) -> list[float]:
    """Compute the area-weighted 3D centroid (mm) for a subset of mesh faces."""
    if face_indices.size == 0:
        return [round(float(v), 3) for v in mesh.centroid]

    centers = mesh.triangles_center[face_indices]
    areas = mesh.area_faces[face_indices]
    total_area = float(np.sum(areas))
    if total_area > 1e-12:
        centroid = np.sum(centers * areas[:, None], axis=0) / total_area
    else:
        centroid = np.mean(centers, axis=0)
    return [round(float(v), 3) for v in centroid]


def _get_connected_clusters(
    mesh: trimesh.Trimesh,
    face_indices: np.ndarray,
) -> list[np.ndarray]:
    """Group a subset of face indices into connected components via mesh.face_adjacency."""
    if face_indices.size == 0:
        return []

    n_faces = len(mesh.faces)
    flagged_mask = np.zeros(n_faces, dtype=bool)
    flagged_mask[face_indices] = True

    adj = mesh.face_adjacency
    if adj is not None and len(adj) > 0:
        sub_adj = adj[flagged_mask[adj[:, 0]] & flagged_mask[adj[:, 1]]]
    else:
        sub_adj = np.empty((0, 2), dtype=np.int64)

    parent: dict[int, int] = {int(f): int(f) for f in face_indices}

    def find(x: int) -> int:
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:
            nxt = parent[x]
            parent[x] = root
            x = nxt
        return root

    for u, v in sub_adj:
        ru, rv = find(int(u)), find(int(v))
        if ru != rv:
            parent[rv] = ru

    groups: dict[int, list[int]] = {}
    for f in face_indices:
        fi = int(f)
        r = find(fi)
        groups.setdefault(r, []).append(fi)

    return [np.asarray(g, dtype=np.int64) for g in groups.values()]


def _filter_small_face_clusters(
    mesh: trimesh.Trimesh,
    face_indices: np.ndarray,
    min_cluster_area_mm2: float,
    min_cluster_faces: int = 1,
) -> np.ndarray:
    """Group flagged faces via mesh.face_adjacency and drop small/sparse clusters."""
    if face_indices.size == 0:
        return face_indices

    areas = np.asarray(mesh.area_faces, dtype=np.float64)
    clusters = _get_connected_clusters(mesh, face_indices)
    kept_parts: list[np.ndarray] = [
        c
        for c in clusters
        if c.size >= min_cluster_faces and float(np.sum(areas[c])) >= min_cluster_area_mm2
    ]
    if not kept_parts:
        return np.empty(0, dtype=np.int64)
    return np.concatenate(kept_parts)


def _fibonacci_sphere_directions(n: int = 14) -> np.ndarray:
    """Generate n evenly distributed unit direction vectors on the unit sphere."""
    indices = np.arange(n, dtype=np.float64) + 0.5
    z = 1.0 - 2.0 * indices / float(n)
    radius = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    golden_angle = math.pi * (3.0 - math.sqrt(5.0))
    theta = golden_angle * indices
    x = np.cos(theta) * radius
    y = np.sin(theta) * radius
    dirs = np.column_stack((x, y, z))
    norms = np.linalg.norm(dirs, axis=1, keepdims=True)
    return dirs / np.maximum(norms, 1e-12)


def check_envelope(
    mesh: trimesh.Trimesh,
    envelope_mm: Optional[Sequence[float]],
) -> Optional[DefectRegion]:
    """Check whether part bounding-box extents exceed the machine build envelope.

    Both part extents and envelope dimensions are sorted ascending so that valid
    90-degree axis-aligned orientations are respected before flagging an overflow.
    """
    if not envelope_mm or len(envelope_mm) != 3:
        return None

    extents = np.asarray(mesh.extents, dtype=np.float64)
    env = np.asarray(envelope_mm, dtype=np.float64)

    part_sorted = np.sort(extents)
    env_sorted = np.sort(env)
    excess = part_sorted - env_sorted

    if not np.any(excess > 1e-6):
        return None

    worst_idx = int(np.argmax(excess))
    measured = round(float(part_sorted[worst_idx]), 2)
    threshold = round(float(env_sorted[worst_idx]), 2)

    return DefectRegion(
        id="envelope_exceeded",
        defect_type="envelope_exceeded",
        severity="critical",
        summary=(
            f"Part extents ({extents[0]:.1f} x {extents[1]:.1f} x {extents[2]:.1f} mm) "
            f"exceed machine envelope ({env[0]:.0f} x {env[1]:.0f} x {env[2]:.0f} mm)."
        ),
        measured_value=measured,
        threshold_value=threshold,
        unit="mm",
        face_indices=[],
        centroid_mm=[round(float(v), 3) for v in mesh.centroid],
    )


def check_angles(
    mesh: trimesh.Trimesh,
    max_overhang_deg: Optional[float],
    min_draft_deg: Optional[float],
    build_axis: str = "Z",
) -> list[DefectRegion]:
    """Run vectorized overhang-angle (additive) and draft-angle (molding/casting) checks.

    Overhang convention (standard 3D printing):
    - 0 deg = vertical wall (self-supporting), 90 deg = flat horizontal ceiling.
    - For a downward-facing triangle (dot(n, axis) < -0.05), the angle between the
      face normal and the vertical axis is arccos(|dot(n, axis)|), which equals the
      surface angle from horizontal. Its complement is the overhang angle from
      vertical: theta_overhang = 90 - degrees(arccos(|dot(n, axis)|))
                               = degrees(arcsin(|dot(n, axis)|)).
    - Bottom bed-contact faces (centroid along build_axis <= min_axis + 0.25 mm)
      are excluded. Faces with theta_overhang > max_overhang_deg are flagged.

    Draft convention (injection molding / die casting):
    - Near-vertical walls (excluding top/bottom horizontal faces where |dot(n, axis)| > 0.7)
      must have draft angle >= min_draft_deg, i.e., |dot(n, axis)| >= sin(radians(min_draft_deg)).
    """
    defects: list[DefectRegion] = []
    axis = _get_axis_vector(build_axis)
    axis_idx = _get_axis_index(build_axis)

    normals = np.asarray(mesh.face_normals, dtype=np.float64)
    centroids = np.asarray(mesh.triangles_center, dtype=np.float64)
    dots = normals @ axis
    abs_dots = np.clip(np.abs(dots), 0.0, 1.0)

    if max_overhang_deg is not None:
        min_axis_coord = float(mesh.bounds[0][axis_idx])
        downward_mask = dots < -0.05
        # Exclude bottom bed contact and tiny bottom chamfers (<= 1.2 mm above build plate)
        not_bed_mask = centroids[:, axis_idx] > (min_axis_coord + 1.2)

        # Standard 3D printing overhang angle from vertical:
        # 0 deg = vertical wall, 90 deg = flat horizontal ceiling.
        overhang_deg = np.degrees(np.arcsin(abs_dots))
        flagged_mask = downward_mask & not_bed_mask & (overhang_deg > float(max_overhang_deg))
        raw_flagged = np.flatnonzero(flagged_mask)
        flagged_indices = _filter_small_face_clusters(mesh, raw_flagged, min_cluster_area_mm2=15.0)

        if flagged_indices.size > 0:
            overhang_area_mm2 = float(np.sum(mesh.area_faces[flagged_indices]))
            worst_overhang = float(np.max(overhang_deg[flagged_indices]))
            severity = "warning" if overhang_area_mm2 < 150.0 else "critical"
            defects.append(
                DefectRegion(
                    id="overhang_exceeded",
                    defect_type="overhang",
                    severity=severity,
                    summary=(
                        f"{overhang_area_mm2 / 100.0:.2f} cm² ({flagged_indices.size} faces) exceed the "
                        f"{max_overhang_deg:.1f} deg overhang limit (max {worst_overhang:.1f} deg from vertical)."
                    ),
                    measured_value=round(worst_overhang, 2),
                    threshold_value=round(float(max_overhang_deg), 2),
                    unit="deg",
                    face_indices=flagged_indices.tolist(),
                    centroid_mm=_weighted_centroid(mesh, flagged_indices),
                )
            )

    if min_draft_deg is not None:
        sin_threshold = math.sin(math.radians(float(min_draft_deg)))
        # Exclude horizontal/near-horizontal top and bottom faces (|dot(n, axis)| > 0.7)
        near_vertical_mask = abs_dots <= 0.7
        insufficient_draft_mask = near_vertical_mask & (abs_dots < sin_threshold)
        raw_flagged = np.flatnonzero(insufficient_draft_mask)

        # Filter out tiny fillet/chamfer tangency slivers (Z-span < 1.5 mm or area < 10.0 mm²)
        areas = np.asarray(mesh.area_faces, dtype=np.float64)
        vertices = np.asarray(mesh.vertices, dtype=np.float64)
        faces = np.asarray(mesh.faces, dtype=np.int64)
        kept_clusters: list[np.ndarray] = []
        for cluster in _get_connected_clusters(mesh, raw_flagged):
            if float(np.sum(areas[cluster])) < 10.0:
                continue
            cluster_z = vertices[faces[cluster], axis_idx]
            z_span = float(np.max(cluster_z) - np.min(cluster_z))
            if z_span < 1.5:
                continue
            kept_clusters.append(cluster)

        flagged_indices = (
            np.concatenate(kept_clusters) if kept_clusters else np.empty(0, dtype=np.int64)
        )

        if flagged_indices.size > 0:
            draft_angles = np.degrees(np.arcsin(abs_dots[flagged_indices]))
            min_measured = float(np.min(draft_angles))
            median_measured = float(np.median(draft_angles))
            defects.append(
                DefectRegion(
                    id="insufficient_draft",
                    defect_type="draft_angle",
                    severity="critical",
                    summary=(
                        f"{flagged_indices.size} vertical wall faces have less than the "
                        f"{min_draft_deg:.1f} deg minimum draft angle "
                        f"(median {median_measured:.2f} deg, min {min_measured:.2f} deg)."
                    ),
                    measured_value=round(min_measured, 2),
                    threshold_value=round(float(min_draft_deg), 2),
                    unit="deg",
                    face_indices=flagged_indices.tolist(),
                    centroid_mm=_weighted_centroid(mesh, flagged_indices),
                )
            )

    return defects


def _raycast_direction_accessibility(
    mesh: trimesh.Trimesh,
    face_centroids: np.ndarray,
    face_normals: np.ndarray,
    direction: np.ndarray,
    already_accessible: np.ndarray,
) -> np.ndarray:
    """Return a boolean mask of sampled faces newly accessible along a single unit direction."""
    dots = face_normals @ direction
    candidates = np.flatnonzero((~already_accessible) & (dots >= -0.02))
    if candidates.size == 0:
        return already_accessible

    origins = (
        face_centroids[candidates]
        + face_normals[candidates] * 0.05
        + direction * 1e-2
    )
    directions = np.broadcast_to(direction, origins.shape).copy()
    hits = batched_ray_any(mesh, origins, directions)

    updated = already_accessible.copy()
    updated[candidates[~hits]] = True
    return updated


def _map_sampled_flags_to_full(
    sample_idx: np.ndarray,
    sampled_flag: np.ndarray,
    full_centroids: np.ndarray,
    full_normals: np.ndarray,
    max_dist: float,
    tree: Optional[cKDTree] = None,
    nn_dists: Optional[np.ndarray] = None,
    nn_idx: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Map a boolean sampled defect flag back to full mesh faces with normal & distance bounds."""
    n_faces = len(full_centroids)
    if sample_idx.size == n_faces:
        return sampled_flag.copy()
    if not np.any(sampled_flag):
        return np.zeros(n_faces, dtype=bool)

    s_normals = full_normals[sample_idx]
    if nn_dists is None or nn_idx is None:
        if tree is None:
            tree = cKDTree(full_centroids[sample_idx])
        k_nn = min(4, sample_idx.size)
        nn_dists, nn_idx = tree.query(full_centroids, k=k_nn)
        if k_nn == 1:
            nn_dists = nn_dists[:, None]
            nn_idx = nn_idx[:, None]

    nbr_normals = s_normals[nn_idx]
    nbr_dots = np.einsum("ij,ikj->ik", full_normals, nbr_normals)
    valid = (nbr_dots >= 0.85) & (nn_dists <= max_dist)
    has_valid = np.any(valid, axis=1)
    first_col = np.argmax(valid, axis=1)

    mapped = np.zeros(n_faces, dtype=bool)
    rows = np.flatnonzero(has_valid)
    if rows.size > 0:
        mapped[rows] = sampled_flag[nn_idx[rows, first_col[rows]]]
    return mapped


def check_accessibility(
    mesh: trimesh.Trimesh,
    allowed_tool_axes: str,
    allow_flips: bool = True,
    build_axis: str = "Z",
    category: str = "subtractive",
    allowed_slides: int = 0,
) -> tuple[CNCAxisAssessment, list[DefectRegion]]:
    """Evaluate chunked, sampled ray-cast tool accessibility across 4 CNC axis sets."""
    face_normals = np.asarray(mesh.face_normals, dtype=np.float64)
    face_centroids = np.asarray(mesh.triangles_center, dtype=np.float64)
    face_areas = np.asarray(mesh.area_faces, dtype=np.float64)
    total_area = float(np.sum(face_areas))
    if total_area <= 1e-12:
        total_area = 1.0

    sample_idx = sample_faces(mesh, MAX_RAY_SAMPLES)
    s_normals = face_normals[sample_idx]
    s_centroids = face_centroids[sample_idx]
    s_areas = face_areas[sample_idx]
    s_total_area = max(float(np.sum(s_areas)), 1e-12)

    primary_axis = _get_axis_vector(build_axis)

    # Exclude flat fixture/spoilboard bottom-base faces from +Z single-setup penalty
    min_z = float(mesh.bounds[0][2])
    full_base_mask = (face_centroids[:, 2] <= (min_z + 0.20)) & (face_normals[:, 2] < -0.95)
    s_base_mask = full_base_mask[sample_idx]

    # 1. z_plus (+build_axis) — flat base faces pre-marked accessible across all sets
    acc_z_plus = s_base_mask.copy()
    acc_z_plus = _raycast_direction_accessibility(
        mesh, s_centroids, s_normals, primary_axis, acc_z_plus
    )

    # 2. z_both (+build_axis, -build_axis)
    acc_z_both = _raycast_direction_accessibility(
        mesh, s_centroids, s_normals, -primary_axis, acc_z_plus
    )

    # 3. cardinal_6 (±X, ±Y, ±Z)
    cardinal_dirs = [
        np.array([1.0, 0.0, 0.0], dtype=np.float64),
        np.array([-1.0, 0.0, 0.0], dtype=np.float64),
        np.array([0.0, 1.0, 0.0], dtype=np.float64),
        np.array([0.0, -1.0, 0.0], dtype=np.float64),
        np.array([0.0, 0.0, 1.0], dtype=np.float64),
        np.array([0.0, 0.0, -1.0], dtype=np.float64),
    ]
    acc_cardinal_6 = acc_z_both.copy()
    for d in cardinal_dirs:
        if abs(float(np.dot(d, primary_axis))) > 0.99:
            continue
        acc_cardinal_6 = _raycast_direction_accessibility(
            mesh, s_centroids, s_normals, d, acc_cardinal_6
        )

    # 4. hemisphere (8 evenly distributed Fibonacci sphere unit vectors, superset of cardinal_6)
    acc_hemisphere = acc_cardinal_6.copy()
    for d in _fibonacci_sphere_directions(8):
        acc_hemisphere = _raycast_direction_accessibility(
            mesh, s_centroids, s_normals, d, acc_hemisphere
        )

    pct_z_plus = round(100.0 * float(np.sum(s_areas[acc_z_plus])) / s_total_area, 2)
    pct_z_both = round(100.0 * float(np.sum(s_areas[acc_z_both])) / s_total_area, 2)
    pct_cardinal_6 = round(100.0 * float(np.sum(s_areas[acc_cardinal_6])) / s_total_area, 2)
    pct_hemisphere = round(100.0 * float(np.sum(s_areas[acc_hemisphere])) / s_total_area, 2)

    accessible_pct = {
        "z_plus": pct_z_plus,
        "z_both": pct_z_both,
        "cardinal_6": pct_cardinal_6,
        "hemisphere": pct_hemisphere,
    }

    # Map sampled undercut flags back to full mesh with normal >= 0.85 and distance bound
    diag = float(np.linalg.norm(mesh.extents))
    max_map_dist = max(6.0, diag * 0.04)
    tree: Optional[cKDTree] = None
    nn_dists: Optional[np.ndarray] = None
    nn_idx: Optional[np.ndarray] = None
    if sample_idx.size < len(mesh.faces) and (not np.all(acc_z_plus)):
        tree = cKDTree(s_centroids)
        k_nn = min(4, sample_idx.size)
        nn_dists, nn_idx = tree.query(face_centroids, k=k_nn)
        if k_nn == 1:
            nn_dists = nn_dists[:, None]
            nn_idx = nn_idx[:, None]

    def _remaining_clusters(sampled_acc: np.ndarray) -> np.ndarray:
        inacc_full = _map_sampled_flags_to_full(
            sample_idx,
            ~sampled_acc,
            face_centroids,
            face_normals,
            max_map_dist,
            tree=tree,
            nn_dists=nn_dists,
            nn_idx=nn_idx,
        )
        inacc_full &= ~full_base_mask
        return _filter_small_face_clusters(
            mesh, np.flatnonzero(inacc_full), min_cluster_area_mm2=10.0
        )

    rem_z_plus = _remaining_clusters(acc_z_plus)
    rem_z_both = _remaining_clusters(acc_z_both)
    rem_cardinal_6 = _remaining_clusters(acc_cardinal_6)
    rem_hemisphere = _remaining_clusters(acc_hemisphere)

    if rem_z_plus.size == 0:
        min_axes_required = "3-axis (1 setup)"
        flips_required = 0
    elif rem_z_both.size == 0:
        min_axes_required = "3-axis (1 flip)"
        flips_required = 1
    elif rem_cardinal_6.size == 0:
        min_axes_required = "3-axis (multi-setup / 3+2)"
        flips_required = 3
    elif rem_hemisphere.size == 0:
        min_axes_required = "5-axis"
        flips_required = 0
    else:
        min_axes_required = "Not CNC machinable"
        flips_required = 0

    assessment = CNCAxisAssessment(
        min_axes_required=min_axes_required,
        accessible_face_pct=accessible_pct,
        flips_required=flips_required,
    )

    defects: list[DefectRegion] = []
    axes_mode = (allowed_tool_axes or "none").lower()

    if axes_mode in {"none", "constant_cross_section"}:
        return assessment, defects

    if axes_mode == "z_plus":
        active_rem, active_label = rem_z_plus, "+Z single setup"
    elif axes_mode == "z_both":
        if not allow_flips:
            active_rem, active_label = rem_z_plus, "+Z single setup (flips disabled)"
        else:
            active_rem, active_label = rem_z_both, "±Z two-sided setup"
    elif axes_mode == "cardinal_6":
        if not allow_flips:
            active_rem, active_label = rem_z_plus, "+Z single setup (flips disabled)"
        else:
            active_rem, active_label = rem_cardinal_6, "6-axis cardinal indexing"
    elif axes_mode == "hemisphere":
        active_rem, active_label = rem_hemisphere, "5-axis hemisphere"
    elif axes_mode == "single_pull":
        active_rem, active_label = rem_z_both, "two-part mold pull (±Z)"
    else:
        return assessment, defects

    if active_rem.size > 0:
        inaccessible_pct = round(
            100.0 * float(np.sum(face_areas[active_rem])) / total_area, 2
        )
        is_formative = (category or "").lower() == "formative" or axes_mode == "single_pull"
        if is_formative:
            slide_clusters = [
                c
                for c in _get_connected_clusters(mesh, active_rem)
                if float(np.sum(face_areas[c])) >= 10.0
            ]
            estimated_slides = max(1, len(slide_clusters))
            severity = "warning" if estimated_slides <= int(allowed_slides) else "critical"
            summary = (
                f"{inaccessible_pct:.1f}% of surface area ({active_rem.size} faces) "
                f"forms {estimated_slides} undercut region(s) requiring side-action slide(s)/lifter(s)."
            )
        else:
            severity = "critical"
            summary = (
                f"{inaccessible_pct:.1f}% of surface area ({active_rem.size} faces) "
                f"is inaccessible under {active_label}; minimum required: {min_axes_required}."
            )
        defects.append(
            DefectRegion(
                id="undercut_inaccessible",
                defect_type="undercut",
                severity=severity,
                summary=summary,
                measured_value=inaccessible_pct,
                threshold_value=0.0,
                unit="%",
                face_indices=active_rem.tolist(),
                centroid_mm=_weighted_centroid(mesh, active_rem),
            )
        )

    return assessment, defects


def _stratified_formative_sample(
    face_normals: np.ndarray,
    face_centroids: np.ndarray,
    max_samples: int = 10000,
) -> np.ndarray:
    """Evaluate all faces <= 18k; otherwise sample 10k stratified by Z and normal tilt."""
    n_faces = len(face_normals)
    if n_faces <= 18000:
        return np.arange(n_faces, dtype=np.int64)

    rng = np.random.default_rng(42)
    abs_nz = np.abs(face_normals[:, 2])
    tilted_idx = np.flatnonzero(abs_nz < 0.92)
    flat_idx = np.flatnonzero(abs_nz >= 0.92)

    target_tilted = min(tilted_idx.size, int(max_samples * 0.85))
    target_flat = min(flat_idx.size, max_samples - target_tilted)
    if target_tilted + target_flat < max_samples and tilted_idx.size > target_tilted:
        target_tilted = min(tilted_idx.size, max_samples - target_flat)

    chosen_parts: list[np.ndarray] = []

    if target_tilted > 0:
        if tilted_idx.size <= target_tilted:
            chosen_parts.append(tilted_idx)
        else:
            z_vals = face_centroids[tilted_idx, 2]
            z_min, z_max = float(np.min(z_vals)), float(np.max(z_vals))
            n_bins = 10
            edges = np.linspace(z_min, z_max + 1e-6, n_bins + 1)
            bin_ids = np.clip(np.digitize(z_vals, edges) - 1, 0, n_bins - 1)
            per_bin = max(1, target_tilted // n_bins)
            picked: list[np.ndarray] = []
            picked_mask = np.zeros(tilted_idx.size, dtype=bool)
            for b in range(n_bins):
                in_b = np.flatnonzero(bin_ids == b)
                if in_b.size == 0:
                    continue
                take = min(in_b.size, per_bin)
                sel = rng.choice(in_b, size=take, replace=False)
                picked.append(tilted_idx[sel])
                picked_mask[sel] = True
            cur_count = sum(p.size for p in picked)
            rem = target_tilted - cur_count
            if rem > 0:
                leftover = np.flatnonzero(~picked_mask)
                if leftover.size > 0:
                    sel = rng.choice(leftover, size=min(rem, leftover.size), replace=False)
                    picked.append(tilted_idx[sel])
            chosen_parts.append(np.concatenate(picked))

    if target_flat > 0:
        if flat_idx.size <= target_flat:
            chosen_parts.append(flat_idx)
        else:
            chosen_parts.append(rng.choice(flat_idx, size=target_flat, replace=False))

    return np.sort(np.concatenate(chosen_parts))


def check_mold_pull_and_draft(
    mesh: trimesh.Trimesh,
    min_draft_deg: Optional[float],
    allowed_slides: int = 0,
) -> tuple[FormativeAssessment, list[DefectRegion]]:
    """Unified formative pull-visibility, parting line, internal/external undercut, and draft check."""
    SIN_WALL_MAX = float(np.sin(np.radians(15.0)))
    SIN_DIR = float(np.sin(np.radians(0.5)))
    SIN_8 = float(np.sin(np.radians(8.0)))
    SIN_82 = float(np.sin(np.radians(82.0)))
    EPS_LABEL = float(np.sin(np.radians(0.35)))
    DRAFT_TESS_TOL_DEG = 0.15
    MIN_DRAFT_CLUSTER_AREA_MM2 = 45.0
    MIN_DRAFT_CLUSTER_FACES = 6
    MIN_UC_CLUSTER_AREA_MM2 = 18.0
    MIN_UC_CLUSTER_FACES = 4

    n_faces = len(mesh.faces)
    face_normals = np.asarray(mesh.face_normals, dtype=np.float64)
    face_centroids = np.asarray(mesh.triangles_center, dtype=np.float64)
    face_areas = np.asarray(mesh.area_faces, dtype=np.float64)
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    vertex_normals = np.asarray(mesh.vertex_normals, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    total_area = max(float(np.sum(face_areas)), 1e-12)

    bounds = mesh.bounds
    min_z = float(bounds[0][2])
    max_z = float(bounds[1][2])
    z_extent = max(max_z - min_z, 1e-6)
    cx = 0.5 * float(bounds[0][0] + bounds[1][0])
    cy = 0.5 * float(bounds[0][1] + bounds[1][1])
    max_r = max(float(np.max(np.hypot(vertices[:, 0] - cx, vertices[:, 1] - cy))), 1e-6)
    diag = float(np.linalg.norm(mesh.extents))

    all_nz = np.clip(face_normals[:, 2], -1.0, 1.0)

    # ------------------------------------------------------------------
    # A. Exact Dense Sampling (all faces <= 18k; else 10k stratified)
    # ------------------------------------------------------------------
    sample_idx = _stratified_formative_sample(face_normals, face_centroids, max_samples=10000)
    n_samp = sample_idx.size
    s_centroids = face_centroids[sample_idx]
    s_normals = face_normals[sample_idx]
    nz = all_nz[sample_idx]

    # ------------------------------------------------------------------
    # B. Pass 1 — High-Precision Pull-Axis Ray Occlusion (offset = 0.02 mm)
    # ------------------------------------------------------------------
    def _check_obstructed_subset(
        sub_idx: np.ndarray, direction: np.ndarray, offset: float = 0.02
    ) -> np.ndarray:
        if sub_idx.size == 0:
            return np.empty(0, dtype=bool)
        sub_origins = s_centroids[sub_idx] + s_normals[sub_idx] * offset
        sub_dirs = np.broadcast_to(direction, sub_origins.shape).copy()
        hit_mask, hit_dist, hit_face = batched_ray_first(mesh, sub_origins, sub_dirs, batch_size=512)
        obs = np.zeros(sub_idx.size, dtype=bool)
        origin_faces = sample_idx[sub_idx]
        h_local = np.flatnonzero(hit_mask & (hit_face >= 0) & (hit_face != origin_faces))
        if h_local.size > 0:
            dots = np.einsum(
                "ij,ij->i",
                s_normals[sub_idx[h_local]],
                face_normals[hit_face[h_local]],
            )
            smooth_grazing = (hit_dist[h_local] < 0.55) & (dots > 0.65)
            obs[h_local] = ~smooth_grazing
        return obs

    plus_dir = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    minus_dir = np.array([0.0, 0.0, -1.0], dtype=np.float64)

    obs_plus = np.zeros(n_samp, dtype=bool)
    plus_idx = np.flatnonzero(nz > SIN_DIR)
    if plus_idx.size > 0:
        obs_plus[plus_idx] = _check_obstructed_subset(plus_idx, plus_dir, offset=0.02)
        blocked_plus = np.flatnonzero(obs_plus)
        if blocked_plus.size > 0:
            obs_plus[blocked_plus] = _check_obstructed_subset(
                blocked_plus, plus_dir, offset=0.18
            )

    obs_minus = np.zeros(n_samp, dtype=bool)
    minus_idx = np.flatnonzero(nz < -SIN_DIR)
    if minus_idx.size > 0:
        obs_minus[minus_idx] = _check_obstructed_subset(minus_idx, minus_dir, offset=0.02)
        blocked_minus = np.flatnonzero(obs_minus)
        if blocked_minus.size > 0:
            obs_minus[blocked_minus] = _check_obstructed_subset(
                blocked_minus, minus_dir, offset=0.18
            )

    blocked = ((nz > SIN_DIR) & obs_plus) | ((nz < -SIN_DIR) & obs_minus)
    is_wall_s = np.abs(nz) <= SIN_WALL_MAX

    sampled_undercut = blocked & (~is_wall_s)
    sampled_neg_draft = blocked & is_wall_s
    sampled_draft_deg = np.full(n_samp, np.nan, dtype=np.float64)
    sampled_draft_deg[sampled_neg_draft] = -np.degrees(np.arcsin(np.abs(nz[sampled_neg_draft])))

    clear_wall_s = is_wall_s & (~blocked)
    sampled_draft_deg[clear_wall_s] = np.degrees(np.arcsin(np.abs(nz[clear_wall_s])))

    min_draft = float(min_draft_deg) if min_draft_deg is not None else 0.0
    if min_draft_deg is not None:
        sampled_low_draft = clear_wall_s & (sampled_draft_deg < (min_draft - DRAFT_TESS_TOL_DEG))
    else:
        sampled_low_draft = np.zeros(n_samp, dtype=bool)

    # Map Pass 1 results to full mesh (direct when n_samp == n_faces)
    if n_samp == n_faces:
        full_undercut = sampled_undercut.copy()
        full_neg_draft = sampled_neg_draft.copy()
        full_low_draft = sampled_low_draft.copy()
        full_draft_deg = sampled_draft_deg.copy()
    else:
        full_undercut = np.zeros(n_faces, dtype=bool)
        full_neg_draft = np.zeros(n_faces, dtype=bool)
        full_low_draft = np.zeros(n_faces, dtype=bool)
        full_draft_deg = np.full(n_faces, np.nan, dtype=np.float64)
        if np.any(sampled_undercut) or np.any(sampled_neg_draft) or np.any(sampled_low_draft):
            tree = cKDTree(s_centroids)
            k_nn = min(4, n_samp)
            nn_dists, nn_idx = tree.query(face_centroids, k=k_nn)
            if k_nn == 1:
                nn_dists = nn_dists[:, None]
                nn_idx = nn_idx[:, None]
            nbr_normals = s_normals[nn_idx]
            nbr_dots = np.einsum("ij,ikj->ik", face_normals, nbr_normals)
            valid = (nbr_dots >= 0.85) & (nn_dists <= 3.5)
            has_valid = np.any(valid, axis=1)
            first_col = np.argmax(valid, axis=1)
            rows = np.flatnonzero(has_valid)
            if rows.size > 0:
                chosen = nn_idx[rows, first_col[rows]]
                full_undercut[rows] = sampled_undercut[chosen]
                full_neg_draft[rows] = sampled_neg_draft[chosen]
                full_low_draft[rows] = sampled_low_draft[chosen]
                full_draft_deg[rows] = sampled_draft_deg[chosen]

        is_wall_full = np.abs(all_nz) <= SIN_WALL_MAX
        full_neg_draft &= is_wall_full & (~full_undercut)
        full_low_draft &= is_wall_full & (~full_undercut) & (~full_neg_draft)

    # ------------------------------------------------------------------
    # C. Pass 3 — Enclosed Bore/Pocket Secondary-Reversal Check
    # ------------------------------------------------------------------
    SIN_10 = float(np.sin(np.radians(10.0)))
    adj = np.asarray(mesh.face_adjacency, dtype=np.int64)
    if len(adj) > 0:
        f1 = adj[:, 0]
        f2 = adj[:, 1]
        crest_dot = np.einsum("ij,ij->i", face_normals[f1], face_normals[f2])
        opposing_sloped = (
            (
                ((all_nz[f1] > SIN_10) & (all_nz[f2] < -SIN_10))
                | ((all_nz[f2] > SIN_10) & (all_nz[f1] < -SIN_10))
            )
            & (crest_dot < 0.70)
        )
        if np.any(opposing_sloped):
            sec_e = np.flatnonzero(opposing_sloped)
            seed_faces = np.unique(np.concatenate([f1[sec_e], f2[sec_e]]))
            sloped_eligible = (np.abs(all_nz) > SIN_10) & (np.abs(all_nz) < SIN_82)
            seed_faces = seed_faces[sloped_eligible[seed_faces]]

            # Expand at most 2 BFS hops over adjacent sloped faces to form candidate set
            e_sloped = sloped_eligible[f1] & sloped_eligible[f2]
            sloped_adj: dict[int, list[int]] = {}
            for a, b in adj[e_sloped]:
                ia, ib = int(a), int(b)
                sloped_adj.setdefault(ia, []).append(ib)
                sloped_adj.setdefault(ib, []).append(ia)

            cand_set = {int(sf) for sf in seed_faces}
            frontier = list(cand_set)
            for _ in range(2):
                if not frontier:
                    break
                next_frontier: list[int] = []
                for cur_f in frontier:
                    for nb_f in sloped_adj.get(cur_f, ()):
                        if nb_f not in cand_set:
                            cand_set.add(nb_f)
                            next_frontier.append(nb_f)
                frontier = next_frontier

            # Exact Bore/Pocket Verification: horizontal ray must HIT the mesh
            cand_arr = np.fromiter(cand_set, dtype=np.int64)
            if cand_arr.size > 0:
                h_xy = face_normals[cand_arr, :2]
                h_norm = np.hypot(h_xy[:, 0], h_xy[:, 1])
                valid_h = h_norm >= 0.15
                if np.any(valid_h):
                    v_faces = cand_arr[valid_h]
                    v_hdir = np.zeros((v_faces.size, 3), dtype=np.float64)
                    v_hdir[:, :2] = h_xy[valid_h] / h_norm[valid_h, None]
                    v_origins = face_centroids[v_faces] + face_normals[v_faces] * 0.05
                    h_hits = batched_ray_any(mesh, v_origins, v_hdir, batch_size=512)
                    enclosed_faces = set(v_faces[h_hits].tolist())

                    # Keep only seed faces that hit and their 2-hop enclosed neighbors
                    seed_enclosed = [int(sf) for sf in seed_faces if int(sf) in enclosed_faces]
                    if seed_enclosed:
                        keep_enclosed = set(seed_enclosed)
                        front = list(seed_enclosed)
                        for _ in range(2):
                            if not front:
                                break
                            nxt: list[int] = []
                            for cf in front:
                                for nf in sloped_adj.get(cf, ()):
                                    if nf in enclosed_faces and nf not in keep_enclosed:
                                        keep_enclosed.add(nf)
                                        nxt.append(nf)
                            front = nxt
                        full_undercut[np.fromiter(keep_enclosed, dtype=np.int64)] = True

    full_neg_draft &= ~full_undercut
    full_low_draft &= (~full_undercut) & (~full_neg_draft)

    # ------------------------------------------------------------------
    # E. Filtering & Internal vs. External Side-Action Classification
    # ------------------------------------------------------------------
    defects: list[DefectRegion] = []

    # 1. Undercuts: scale-aware area, min 5 faces, min 0.8 mm Z-span, plus residual noise floor
    min_undercut_area = max(25.0, float(mesh.area) * 0.0004)
    undercut_clusters: list[np.ndarray] = []
    for cluster in _get_connected_clusters(mesh, np.flatnonzero(full_undercut)):
        if cluster.size < 5:
            continue
        if float(np.sum(face_areas[cluster])) < min_undercut_area:
            continue
        cluster_z = vertices[faces[cluster], 2]
        if float(np.max(cluster_z) - np.min(cluster_z)) < 0.8:
            continue
        undercut_clusters.append(cluster)

    surviving_uc_area = (
        sum(float(np.sum(face_areas[c])) for c in undercut_clusters)
        if undercut_clusters
        else 0.0
    )
    if surviving_uc_area < total_area * 0.0020 and surviving_uc_area < 100.0:
        undercut_clusters = []

    internal_undercut_regions = 0
    external_undercut_regions = 0
    center_xy = np.array([cx, cy], dtype=np.float64)
    cluster_meta: list[tuple[float, np.ndarray, bool]] = []
    for cluster in undercut_clusters:
        c_areas = face_areas[cluster]
        c_area_sum = max(float(np.sum(c_areas)), 1e-12)
        c_centroid_xy = np.sum(face_centroids[cluster, :2] * c_areas[:, None], axis=0) / c_area_sum
        radial_vec = c_centroid_xy - center_xy
        avg_n_xy = np.mean(face_normals[cluster, :2], axis=0)
        r_norm = float(np.linalg.norm(radial_vec))
        n_norm = float(np.linalg.norm(avg_n_xy))
        is_internal = (
            r_norm > 1e-6
            and n_norm > 1e-6
            and float(np.dot(avg_n_xy / n_norm, radial_vec / r_norm)) < -0.15
        )
        if is_internal:
            internal_undercut_regions += 1
        else:
            external_undercut_regions += 1
        cluster_meta.append((c_area_sum, cluster, is_internal))

    undercut_indices = (
        np.concatenate(undercut_clusters) if undercut_clusters else np.empty(0, dtype=np.int64)
    )
    undercut_area_mm2 = float(np.sum(face_areas[undercut_indices])) if undercut_indices.size > 0 else 0.0
    undercut_area_pct = 100.0 * undercut_area_mm2 / total_area
    estimated_slides = len(undercut_clusters)

    if undercut_indices.size > 0:
        uc_severity = "warning" if estimated_slides <= int(allowed_slides) else "critical"
        defects.append(
            DefectRegion(
                id="undercut_inaccessible",
                defect_type="undercut",
                severity=uc_severity,
                summary=(
                    f"{undercut_area_pct:.1f}% of surface area ({undercut_indices.size} faces) "
                    f"forms {estimated_slides} undercut region(s): "
                    f"{internal_undercut_regions} internal (collapsible core/lifter) and "
                    f"{external_undercut_regions} external (side-action slide)."
                ),
                measured_value=round(undercut_area_pct, 2),
                threshold_value=0.0,
                unit="%",
                face_indices=undercut_indices.tolist(),
                centroid_mm=_weighted_centroid(mesh, undercut_indices),
            )
        )

    # 2. Negative Draft (Die-Lock): connected components with >= 45 mm^2 and >= 6 faces
    neg_clusters: list[np.ndarray] = []
    for cluster in _get_connected_clusters(mesh, np.flatnonzero(full_neg_draft)):
        if cluster.size < MIN_DRAFT_CLUSTER_FACES:
            continue
        if float(np.sum(face_areas[cluster])) < MIN_DRAFT_CLUSTER_AREA_MM2:
            continue
        neg_clusters.append(cluster)

    neg_draft_indices = (
        np.concatenate(neg_clusters) if neg_clusters else np.empty(0, dtype=np.int64)
    )
    neg_draft_area_mm2 = float(np.sum(face_areas[neg_draft_indices])) if neg_draft_indices.size > 0 else 0.0
    if neg_draft_indices.size > 0:
        worst_neg = float(np.nanmin(full_draft_deg[neg_draft_indices]))
        defects.append(
            DefectRegion(
                id="negative_draft_dielock",
                defect_type="negative_draft",
                severity="critical",
                summary=(
                    f"{neg_draft_area_mm2 / 100.0:.2f} cm² ({neg_draft_indices.size} faces) "
                    f"have negative draft causing mold die-lock (worst {worst_neg:.1f} deg)."
                ),
                measured_value=round(worst_neg, 2),
                threshold_value=0.0,
                unit="deg",
                face_indices=neg_draft_indices.tolist(),
                centroid_mm=_weighted_centroid(mesh, neg_draft_indices),
            )
        )

    # 3. Low Positive Draft: drop fillet tangency bands with Z-span < 1.8 mm, area < 45 mm^2, or < 6 faces
    low_draft_clusters: list[np.ndarray] = []
    for cluster in _get_connected_clusters(mesh, np.flatnonzero(full_low_draft)):
        if cluster.size < MIN_DRAFT_CLUSTER_FACES:
            continue
        if float(np.sum(face_areas[cluster])) < MIN_DRAFT_CLUSTER_AREA_MM2:
            continue
        cluster_z = vertices[faces[cluster], 2]
        if float(np.max(cluster_z) - np.min(cluster_z)) < 1.8:
            continue
        low_draft_clusters.append(cluster)

    low_draft_indices = (
        np.concatenate(low_draft_clusters) if low_draft_clusters else np.empty(0, dtype=np.int64)
    )
    low_draft_area_mm2 = float(np.sum(face_areas[low_draft_indices])) if low_draft_indices.size > 0 else 0.0
    if low_draft_indices.size > 0 and min_draft_deg is not None:
        pos_angles = full_draft_deg[low_draft_indices]
        median_pos = float(np.nanmedian(pos_angles))
        min_pos = float(np.nanmin(pos_angles))
        defects.append(
            DefectRegion(
                id="insufficient_draft",
                defect_type="draft_angle",
                severity="warning",
                summary=(
                    f"{low_draft_indices.size} vertical wall faces have less than the "
                    f"{min_draft:.1f} deg minimum draft angle "
                    f"(median {median_pos:.2f} deg, min {min_pos:.2f} deg)."
                ),
                measured_value=round(min_pos, 2),
                threshold_value=round(min_draft, 2),
                unit="deg",
                face_indices=low_draft_indices.tolist(),
                centroid_mm=_weighted_centroid(mesh, low_draft_indices),
            )
        )

    # 4. Build 3D Pull Direction Arrows (Cavity +Z, Core -Z, and top 4 Slide/Lifter clusters)
    gap = max(2.0, diag * 0.04)
    pull_arrows: list[PullArrow] = [
        PullArrow(
            origin=[round(cx, 2), round(cy, 2), round(max_z + gap, 2)],
            direction=[0.0, 0.0, 1.0],
            kind="cavity",
            label="Cavity Pull (+Z)",
        ),
        PullArrow(
            origin=[round(cx, 2), round(cy, 2), round(min_z - gap, 2)],
            direction=[0.0, 0.0, -1.0],
            kind="core",
            label="Core Pull (-Z)",
        ),
    ]

    cluster_meta.sort(key=lambda item: item[0], reverse=True)
    for _, cluster, is_internal in cluster_meta[:4]:
        c_centroid = np.asarray(_weighted_centroid(mesh, cluster), dtype=np.float64)
        avg_n_xy = np.mean(face_normals[cluster, :2], axis=0)
        n_len = float(np.linalg.norm(avg_n_xy))
        if n_len > 1e-4:
            p_xy = avg_n_xy / n_len
        else:
            radial_vec = c_centroid[:2] - center_xy
            r_len = float(np.linalg.norm(radial_vec))
            p_xy = (radial_vec / r_len) if r_len > 1e-4 else np.array([1.0, 0.0], dtype=np.float64)
        origin = c_centroid + np.array([p_xy[0], p_xy[1], 0.0], dtype=np.float64) * (gap * 0.5)
        pull_arrows.append(
            PullArrow(
                origin=[round(float(v), 2) for v in origin],
                direction=[round(float(p_xy[0]), 4), round(float(p_xy[1]), 4), 0.0],
                kind="lifter" if is_internal else "slide",
                label="Internal Lifter / Core" if is_internal else "Side-Action Slide",
            )
        )

    # 5. FormativeAssessment computed strictly from surviving filtered defects
    pull_vis_pct = round(max(0.0, min(100.0, 100.0 - undercut_area_pct)), 2)
    surviving_uc_mask = np.zeros(n_faces, dtype=bool)
    if undercut_indices.size > 0:
        surviving_uc_mask[undercut_indices] = True

    raw_walls = np.flatnonzero((np.abs(all_nz) <= SIN_WALL_MAX) & (~surviving_uc_mask))
    valid_wall_area = 0.0
    for cluster in _get_connected_clusters(mesh, raw_walls):
        cluster_z = vertices[faces[cluster], 2]
        if float(np.max(cluster_z) - np.min(cluster_z)) >= 1.8:
            valid_wall_area += float(np.sum(face_areas[cluster]))

    bad_draft_area = neg_draft_area_mm2 + low_draft_area_mm2
    if valid_wall_area > 1e-12:
        draft_compliance_pct = round(
            max(0.0, min(100.0, 100.0 * (1.0 - bad_draft_area / valid_wall_area))), 2
        )
    else:
        draft_compliance_pct = 100.0

    undercut_area_cm2 = round(undercut_area_mm2 / 100.0, 2)
    negative_draft_area_cm2 = round(neg_draft_area_mm2 / 100.0, 2)
    requires_side_actions = (estimated_slides > 0) or (neg_draft_indices.size > 0)

    assessment = FormativeAssessment(
        pull_axis_visibility_pct=pull_vis_pct,
        draft_compliance_pct=draft_compliance_pct,
        undercut_area_cm2=undercut_area_cm2,
        negative_draft_area_cm2=negative_draft_area_cm2,
        requires_side_actions=requires_side_actions,
        pull_arrows=pull_arrows,
        internal_undercut_regions=internal_undercut_regions,
        external_undercut_regions=external_undercut_regions,
    )
    return assessment, defects


def check_wall_thickness(
    mesh: trimesh.Trimesh,
    min_wall_mm: Optional[float],
    max_wall_mm: Optional[float],
    exclude_z_caps: bool = False,
    return_percentiles: bool = False,
) -> list[DefectRegion] | tuple[list[DefectRegion], Optional[float], Optional[float]]:
    """Estimate local wall thickness via chunked closest-hit rays & 18-ray inscribed sphere check."""
    if min_wall_mm is None and max_wall_mm is None:
        return ([], None, None) if return_percentiles else []

    n_faces = len(mesh.faces)
    if n_faces == 0:
        return ([], None, None) if return_percentiles else []

    centroids = np.asarray(mesh.triangles_center, dtype=np.float64)
    normals = np.asarray(mesh.face_normals, dtype=np.float64)

    if exclude_z_caps:
        eligible_mask = np.abs(normals[:, 2]) <= 0.70
        eligible_idx = np.flatnonzero(eligible_mask)
        if eligible_idx.size == 0:
            return ([], None, None) if return_percentiles else []
        if eligible_idx.size <= MAX_RAY_SAMPLES:
            sample_idx = eligible_idx
        else:
            areas = np.asarray(mesh.area_faces[eligible_idx], dtype=np.float64)
            total_a = float(np.sum(areas))
            rng = np.random.default_rng(42)
            if total_a > 1e-12:
                probs = areas / total_a
                chosen = rng.choice(eligible_idx, size=MAX_RAY_SAMPLES, replace=False, p=probs)
            else:
                chosen = rng.choice(eligible_idx, size=MAX_RAY_SAMPLES, replace=False)
            sample_idx = np.sort(chosen)
    else:
        eligible_mask = np.ones(n_faces, dtype=bool)
        sample_idx = sample_faces(mesh, MAX_RAY_SAMPLES)

    s_centroids = centroids[sample_idx]
    s_normals = normals[sample_idx]

    inward_offset = 0.05
    ray_origins = s_centroids - s_normals * inward_offset
    ray_directions = -s_normals

    hit_mask, hit_dists, hit_tris = batched_ray_first(mesh, ray_origins, ray_directions)

    sampled_thickness = np.full(sample_idx.size, np.nan, dtype=np.float64)
    valid_hits = hit_mask & (hit_tris >= 0) & (hit_tris != sample_idx)
    if np.any(valid_hits):
        vh_idx = np.flatnonzero(valid_hits)
        opposing_dot = np.einsum("ij,ij->i", s_normals[vh_idx], normals[hit_tris[vh_idx]])
        total_dists = hit_dists[vh_idx] + inward_offset
        keep = (opposing_dot < -0.88) & (total_dists >= 0.05)
        sampled_thickness[vh_idx[keep]] = total_dists[keep]

    sampled_thin = np.zeros(sample_idx.size, dtype=bool)
    if min_wall_mm is not None:
        min_wall = float(min_wall_mm)
        sampled_thin = np.isfinite(sampled_thickness) & (sampled_thickness < min_wall)
        thin_cand = np.flatnonzero(sampled_thin)
        if thin_cand.size > 0:
            # Drop tiny rounded-fillet tips (both faces < 0.8 mm²) and vertex-adjacent hits
            faces_arr = np.asarray(mesh.faces, dtype=np.int64)
            area_faces = np.asarray(mesh.area_faces, dtype=np.float64)
            orig_f = sample_idx[thin_cand]
            hit_f = hit_tris[thin_cand]

            both_tiny = (area_faces[orig_f] < 0.8) & (area_faces[hit_f] < 0.8)
            orig_v = faces_arr[orig_f]
            hit_v = faces_arr[hit_f]
            shares_vertex = (
                (orig_v[:, :, None] == hit_v[:, None, :]).any(axis=(1, 2))
            )
            valid_thin_cand = ~(both_tiny | shares_vertex)

            # Reset all first; only candidates passing sliver + reciprocal ray checks stay True
            sampled_thin[thin_cand] = False
            rec_cand = thin_cand[valid_thin_cand]
            if rec_cand.size > 0:
                rec_hit_f = hit_tris[rec_cand]
                rec_hit_n = normals[rec_hit_f]
                rec_hit_pt = (
                    ray_origins[rec_cand] + ray_directions[rec_cand] * hit_dists[rec_cand, None]
                )
                rev_origin = rec_hit_pt - rec_hit_n * 0.05
                rev_dir = -rec_hit_n
                rev_hit, rev_dist, rev_tri = batched_ray_first(
                    mesh, rev_origin, rev_dir, batch_size=512
                )
                rev_ok = (
                    rev_hit
                    & (rev_tri >= 0)
                    & (rev_tri != rec_hit_f)
                    & ((rev_dist + 0.05) <= min_wall * 1.15)
                )
                sampled_thin[rec_cand[rev_ok]] = True

    sampled_thick = np.zeros(sample_idx.size, dtype=bool)
    if max_wall_mm is not None:
        max_wall = float(max_wall_mm)
        thick_cand = np.flatnonzero(np.isfinite(sampled_thickness) & (sampled_thickness > max_wall))
        if thick_cand.size > 0:
            cand_d = sampled_thickness[thick_cand]
            cand_n = s_normals[thick_cand]
            probe_depth = np.minimum(cand_d * 0.45, max_wall * 0.45)
            probe_pts = s_centroids[thick_cand] - cand_n * probe_depth[:, None]

            # 18 fixed unit-vector rays (9 opposing pairs: ±X, ±Y, ±Z + 6 face diagonals)
            s2 = 1.0 / math.sqrt(2.0)
            dirs_18 = np.array(
                [
                    [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0], [0.0, -1.0, 0.0],
                    [0.0, 0.0, 1.0], [0.0, 0.0, -1.0],
                    [s2, s2, 0.0], [-s2, -s2, 0.0],
                    [s2, -s2, 0.0], [-s2, s2, 0.0],
                    [s2, 0.0, s2], [-s2, 0.0, -s2],
                    [s2, 0.0, -s2], [-s2, 0.0, s2],
                    [0.0, s2, s2], [0.0, -s2, -s2],
                    [0.0, s2, -s2], [0.0, -s2, s2],
                ],
                dtype=np.float64,
            )

            k_cand = thick_cand.size
            span_origins = np.repeat(probe_pts, 18, axis=0)
            span_dirs = np.tile(dirs_18, (k_cand, 1))
            hit_18, dist_18, tri_18 = batched_ray_first(mesh, span_origins, span_dirs)

            # Zero-cost interior containment check: rays from an interior point hit backfaces
            # (dot(ray_dir, hit_normal) > 0); rays from escaped exterior points hit frontfaces (< 0).
            valid_18 = hit_18 & (tri_18 >= 0)
            neg_dot_18 = np.zeros(valid_18.shape, dtype=bool)
            if np.any(valid_18):
                v_idx = np.flatnonzero(valid_18)
                hit_norms = normals[tri_18[v_idx]]
                ray_dots = np.einsum("ij,ij->i", span_dirs[v_idx], hit_norms)
                neg_dot_18[v_idx] = ray_dots < 0.0

            valid_mat = valid_18.reshape(k_cand, 18)
            neg_mat = neg_dot_18.reshape(k_cand, 18)
            total_hits = np.sum(valid_mat, axis=1)
            neg_hits = np.sum(neg_mat, axis=1)
            escaped = (total_hits == 0) | ((neg_hits / np.maximum(total_hits, 1)) > 0.25)

            dist_pairs = dist_18.reshape(k_cand, 9, 2)
            pair_spans = dist_pairs[:, :, 0] + dist_pairs[:, :, 1]
            min_pair_span = np.min(pair_spans, axis=1)
            min_sphere_diam = 2.0 * np.min(dist_18.reshape(k_cand, 18), axis=1)

            true_thickness = np.minimum(cand_d, np.minimum(min_pair_span, min_sphere_diam))
            sampled_thickness[thick_cand] = np.where(escaped, np.nan, true_thickness)
            sampled_thick[thick_cand] = (~escaped) & (true_thickness > max_wall * 1.08)

    wall_p5: Optional[float] = None
    wall_p95: Optional[float] = None
    if return_percentiles:
        valid_t = sampled_thickness[np.isfinite(sampled_thickness) & (sampled_thickness >= 0.05)]
        if valid_t.size >= 10:
            wall_p5 = float(np.percentile(valid_t, 5))
            wall_p95 = float(np.percentile(valid_t, 95))

    # Map sampled thin/thick flags & thicknesses with SEPARATE tight radii to prevent smearing
    thin_map_radius = min(2.5, float(min_wall_mm) * 1.5) if min_wall_mm is not None else 0.0
    thick_map_radius = min(6.0, float(max_wall_mm) * 1.25) if max_wall_mm is not None else 0.0
    if sample_idx.size == n_faces and not exclude_z_caps:
        full_thin = sampled_thin
        full_thick = sampled_thick
        face_thickness = sampled_thickness
    else:
        full_thin = np.zeros(n_faces, dtype=bool)
        full_thick = np.zeros(n_faces, dtype=bool)
        face_thickness = np.full(n_faces, np.nan, dtype=np.float64)
        if np.any(sampled_thin) or np.any(sampled_thick):
            tree = cKDTree(s_centroids)
            k_nn = min(4, sample_idx.size)
            nn_dists, nn_idx = tree.query(centroids, k=k_nn)
            if k_nn == 1:
                nn_dists = nn_dists[:, None]
                nn_idx = nn_idx[:, None]
            nbr_normals = s_normals[nn_idx]
            nbr_dots = np.einsum("ij,ikj->ik", normals, nbr_normals)

            if np.any(sampled_thick) and thick_map_radius > 0.0:
                valid_thick = (nbr_dots >= 0.88) & (nn_dists <= thick_map_radius)
                has_valid_thick = np.any(valid_thick, axis=1) & eligible_mask
                thick_rows = np.flatnonzero(has_valid_thick)
                if thick_rows.size > 0:
                    thick_col = np.argmax(valid_thick[thick_rows], axis=1)
                    chosen_thick = nn_idx[thick_rows, thick_col]
                    full_thick[thick_rows] = sampled_thick[chosen_thick]
                    face_thickness[thick_rows] = sampled_thickness[chosen_thick]

            if np.any(sampled_thin) and thin_map_radius > 0.0:
                valid_thin = (nbr_dots >= 0.92) & (nn_dists <= thin_map_radius)
                has_valid_thin = np.any(valid_thin, axis=1) & eligible_mask
                thin_rows = np.flatnonzero(has_valid_thin)
                if thin_rows.size > 0:
                    thin_col = np.argmax(valid_thin[thin_rows], axis=1)
                    chosen_thin = nn_idx[thin_rows, thin_col]
                    thin_hit_rows = thin_rows[sampled_thin[chosen_thin]]
                    if thin_hit_rows.size > 0:
                        full_thin[thin_hit_rows] = True
                        face_thickness[thin_hit_rows] = sampled_thickness[
                            chosen_thin[sampled_thin[chosen_thin]]
                        ]

    defects: list[DefectRegion] = []

    if min_wall_mm is not None and np.any(full_thin):
        min_thin_cluster_area = max(25.0, float(mesh.area) * 0.0005)
        raw_thin = np.flatnonzero(full_thin)
        thin_indices = _filter_small_face_clusters(
            mesh,
            raw_thin,
            min_cluster_area_mm2=min_thin_cluster_area,
            min_cluster_faces=5,
        )
        if thin_indices.size > 0:
            thin_area_mm2 = float(np.sum(mesh.area_faces[thin_indices]))
            if thin_area_mm2 >= min_thin_cluster_area:
                min_measured = float(np.nanmin(face_thickness[thin_indices]))
                severity = "warning" if thin_area_mm2 < 40.0 else "critical"
                defects.append(
                    DefectRegion(
                        id="thin_wall",
                        defect_type="thin_wall",
                        severity=severity,
                        summary=(
                            f"{thin_area_mm2:.1f} mm² ({thin_indices.size} faces) measure thinner than the "
                            f"{min_wall_mm:.2f} mm minimum wall thickness (min {min_measured:.2f} mm)."
                        ),
                        measured_value=round(min_measured, 2),
                        threshold_value=round(float(min_wall_mm), 2),
                        unit="mm",
                        face_indices=thin_indices.tolist(),
                        centroid_mm=_weighted_centroid(mesh, thin_indices),
                    )
                )

    if max_wall_mm is not None and np.any(full_thick):
        max_wall = float(max_wall_mm)
        raw_thick = np.flatnonzero(full_thick)
        thick_indices = _filter_small_face_clusters(
            mesh, raw_thick, min_cluster_area_mm2=40.0, min_cluster_faces=6
        )
        if thick_indices.size > 0:
            max_measured = float(np.nanmax(face_thickness[thick_indices]))
            defects.append(
                DefectRegion(
                    id="thick_wall",
                    defect_type="thick_wall",
                    severity="warning",
                    summary=(
                        f"{thick_indices.size} faces exceed the "
                        f"{max_wall_mm:.2f} mm maximum wall thickness (max {max_measured:.2f} mm)."
                    ),
                    measured_value=round(max_measured, 2),
                    threshold_value=round(max_wall, 2),
                    unit="mm",
                    face_indices=thick_indices.tolist(),
                    centroid_mm=_weighted_centroid(mesh, thick_indices),
                )
            )

    if return_percentiles:
        return defects, wall_p5, wall_p95
    return defects


def _extract_polygonal(geom: object) -> Optional[Polygon | MultiPolygon]:
    """Return a clean Polygon/MultiPolygon from any shapely geometry, or None if empty."""
    if geom is None or getattr(geom, "is_empty", True):
        return None
    if isinstance(geom, (Polygon, MultiPolygon)):
        return geom if geom.area > 1e-4 else None
    if isinstance(geom, GeometryCollection):
        polys: list[Polygon] = []
        for g in geom.geoms:
            if isinstance(g, Polygon) and g.area > 1e-4:
                polys.append(g)
            elif isinstance(g, MultiPolygon):
                polys.extend(p for p in g.geoms if p.area > 1e-4)
        if not polys:
            return None
        return polys[0] if len(polys) == 1 else MultiPolygon(polys)
    return None


def _slice_mesh_to_2d_polygon(
    mesh: trimesh.Trimesh,
    axis_idx: int,
    coord: float,
) -> Optional[Polygon | MultiPolygon]:
    """Slice mesh orthogonal to axis_idx using raw 2D coordinates (never to_planar or networkx)."""
    plane_origin = np.zeros(3, dtype=np.float64)
    plane_origin[axis_idx] = float(coord)
    plane_normal = np.zeros(3, dtype=np.float64)
    plane_normal[axis_idx] = 1.0

    try:
        lines = trimesh.intersections.mesh_plane(
            mesh=mesh,
            plane_normal=plane_normal,
            plane_origin=plane_origin,
        )
    except Exception:
        return None
    if lines is None or len(lines) < 3:
        return None

    proj_cols = [i for i in range(3) if i != axis_idx]
    segs_2d = np.asarray(lines, dtype=np.float64)[:, :, proj_cols]
    seg_lens = np.linalg.norm(segs_2d[:, 1] - segs_2d[:, 0], axis=1)
    segs_2d = segs_2d[seg_lens > 1e-6]
    if len(segs_2d) < 3:
        return None

    try:
        raw_polys = list(shapely.polygonize(shapely.linestrings(segs_2d)).geoms)
    except Exception:
        return None

    polys: list[Polygon] = []
    for poly in raw_polys:
        try:
            if not poly.is_valid:
                poly = poly.buffer(0)
            poly_clean = _extract_polygonal(poly)
            if poly_clean is None:
                continue
            if isinstance(poly_clean, Polygon):
                polys.append(poly_clean)
            else:
                polys.extend(list(poly_clean.geoms))
        except Exception:
            continue

    if not polys:
        return None

    polys.sort(key=lambda p: p.area, reverse=True)
    combined: object = polys[0]
    for poly in polys[1:]:
        try:
            combined = combined.symmetric_difference(poly)
        except Exception:
            try:
                combined = combined.buffer(0).symmetric_difference(poly.buffer(0))
            except Exception:
                continue

    if not getattr(combined, "is_valid", True):
        combined = combined.buffer(0)
    return _extract_polygonal(combined)


def compute_axis_profile_consistency(
    mesh: trimesh.Trimesh,
    axis_idx: int = 2,
    n_slices: int = 7,
) -> tuple[float, Optional[Polygon | MultiPolygon], list[tuple[float, float]]]:
    """Compute cross-section IoU consistency (0-100%) along a cardinal axis."""
    min_c = float(mesh.bounds[0][axis_idx])
    max_c = float(mesh.bounds[1][axis_idx])
    span = max_c - min_c
    if span < 1e-4 or n_slices < 2:
        return 0.0, None, []

    coords = np.linspace(min_c + 0.05 * span, max_c - 0.05 * span, n_slices)
    slices: list[tuple[float, Optional[Polygon | MultiPolygon]]] = [
        (float(c), _slice_mesh_to_2d_polygon(mesh, axis_idx, float(c))) for c in coords
    ]
    valid_slices = [(c, p) for c, p in slices if p is not None and p.area > 1e-4]
    if not valid_slices:
        return 0.0, None, [(float(c), 0.0) for c in coords]

    areas = [p.area for _, p in valid_slices]
    med_area = float(np.median(areas))
    ref_idx = int(np.argmin([abs(a - med_area) for a in areas]))
    ref_poly = valid_slices[ref_idx][1]

    slice_ious: list[tuple[float, float]] = []
    for c, poly in slices:
        if poly is None or poly.area <= 1e-4:
            slice_ious.append((c, 0.0))
            continue
        try:
            inter = ref_poly.intersection(poly).area
            union = ref_poly.union(poly).area
            iou = float(inter / max(union, 1e-6))
        except Exception:
            try:
                rp = ref_poly.buffer(0)
                pp = poly.buffer(0)
                iou = float(rp.intersection(pp).area / max(rp.union(pp).area, 1e-6))
            except Exception:
                iou = 0.0
        slice_ious.append((c, max(0.0, min(1.0, iou))))

    consistency_pct = float(np.clip(np.mean([iou for _, iou in slice_ious]) * 100.0, 0.0, 100.0))
    return consistency_pct, ref_poly, slice_ious


def check_extrusion(
    mesh: trimesh.Trimesh,
    max_ccd_mm: float = 250.0,
    max_wall_ratio: float = 4.0,
    wall_p5: Optional[float] = None,
    wall_p95: Optional[float] = None,
) -> tuple[ExtrusionAssessment, list[DefectRegion]]:
    """Evaluate aluminum extrusion cross-section consistency, CCD, profile type, and wall ratio."""
    consistency_pct, ref_poly, slice_ious = compute_axis_profile_consistency(
        mesh, axis_idx=2, n_slices=7
    )

    if ref_poly is not None:
        if isinstance(ref_poly, MultiPolygon):
            has_holes = any(len(p.interiors) > 0 for p in ref_poly.geoms)
        else:
            has_holes = len(ref_poly.interiors) > 0

        if has_holes:
            profile_type: str = "Hollow"
        elif ref_poly.convex_hull.area / max(ref_poly.area, 1e-6) > 1.35:
            profile_type = "Semi-Hollow"
        else:
            profile_type = "Solid"

        ccd_mm = float(shapely.minimum_bounding_radius(ref_poly) * 2.0)
    else:
        profile_type = "Solid"
        ccd_mm = float(math.hypot(float(mesh.extents[0]), float(mesh.extents[1])))

    if wall_p5 is not None and wall_p95 is not None and wall_p5 > 0.0:
        wall_ratio = max(1.0, round(float(wall_p95) / max(float(wall_p5), 0.1), 2))
    else:
        wall_ratio = 1.0

    is_constant = consistency_pct >= 82.0
    secondary_ops_needed = 82.0 <= consistency_pct < 97.5

    defects: list[DefectRegion] = []
    centroids = np.asarray(mesh.triangles_center, dtype=np.float64)
    z_min = float(mesh.bounds[0][2])
    z_max = float(mesh.bounds[1][2])
    band_half = max((z_max - z_min) / (2.0 * max(len(slice_ious), 1)), 1.0)

    if ccd_mm > float(max_ccd_mm):
        defects.append(
            DefectRegion(
                id="extrusion_ccd_exceeded",
                defect_type="envelope_exceeded",
                severity="critical",
                summary=(
                    f"Profile circumscribing circle ({ccd_mm:.1f} mm) exceeds the "
                    f"{float(max_ccd_mm):.1f} mm press CCD limit."
                ),
                measured_value=round(ccd_mm, 2),
                threshold_value=round(float(max_ccd_mm), 2),
                unit="mm",
                face_indices=[],
                centroid_mm=[round(float(v), 2) for v in mesh.centroid],
            )
        )

    if consistency_pct < 82.0:
        bad_mask = np.zeros(len(mesh.faces), dtype=bool)
        for z_c, iou in slice_ious:
            if iou < 0.85:
                bad_mask |= np.abs(centroids[:, 2] - z_c) <= band_half
        bad_indices = np.flatnonzero(bad_mask)
        defects.append(
            DefectRegion(
                id="non_extrudable_profile",
                defect_type="non_extrudable",
                severity="critical",
                summary=(
                    f"Cross-section consistency is {consistency_pct:.1f}% (< 82% threshold); "
                    "geometry varies along the extrusion axis and cannot be formed as a pure extrusion."
                ),
                measured_value=round(consistency_pct, 1),
                threshold_value=82.0,
                unit="%",
                face_indices=bad_indices.tolist(),
                centroid_mm=_weighted_centroid(mesh, bad_indices)
                if bad_indices.size > 0
                else [round(float(v), 2) for v in mesh.centroid],
            )
        )
    elif secondary_ops_needed:
        ops_mask = np.zeros(len(mesh.faces), dtype=bool)
        for z_c, iou in slice_ious:
            if iou < 0.95:
                ops_mask |= np.abs(centroids[:, 2] - z_c) <= band_half
        ops_indices = np.flatnonzero(ops_mask)
        defects.append(
            DefectRegion(
                id="extrusion_secondary_ops",
                defect_type="non_extrudable",
                severity="info",
                summary="Base profile is extrudable; localized features require secondary CNC machining.",
                measured_value=round(consistency_pct, 1),
                threshold_value=97.5,
                unit="%",
                face_indices=ops_indices.tolist(),
                centroid_mm=_weighted_centroid(mesh, ops_indices)
                if ops_indices.size > 0
                else [round(float(v), 2) for v in mesh.centroid],
            )
        )

    if wall_ratio > float(max_wall_ratio):
        defects.append(
            DefectRegion(
                id="extrusion_wall_ratio",
                defect_type="thick_wall",
                severity="warning",
                summary=(
                    f"Wall thickness ratio ({wall_ratio:.2f}:1) exceeds the {float(max_wall_ratio):.1f}:1 "
                    "extrusion limit, risking uneven die flow and profile distortion."
                ),
                measured_value=round(wall_ratio, 2),
                threshold_value=round(float(max_wall_ratio), 2),
                unit=":1",
                face_indices=[],
                centroid_mm=[round(float(v), 2) for v in mesh.centroid],
            )
        )

    assessment = ExtrusionAssessment(
        is_constant_cross_section=is_constant,
        profile_consistency_pct=round(consistency_pct, 1),
        profile_type=profile_type,  # type: ignore[arg-type]
        circumscribing_circle_mm=round(ccd_mm, 2),
        max_ccd_mm=round(float(max_ccd_mm), 2),
        wall_thickness_ratio=wall_ratio,
        secondary_ops_needed=secondary_ops_needed,
    )
    return assessment, defects


def compute_additive_assessment(
    mesh: trimesh.Trimesh,
    overhang_face_indices: Sequence[int],
) -> AdditiveAssessment:
    """Compute build-plate contact, overhang area, support risk, and height for additive parts."""
    bounds = mesh.bounds
    min_z = float(bounds[0][2])
    max_z = float(bounds[1][2])
    build_height_mm = round(max(0.0, max_z - min_z), 2)

    normals = np.asarray(mesh.face_normals, dtype=np.float64)
    centroids = np.asarray(mesh.triangles_center, dtype=np.float64)
    areas = np.asarray(mesh.area_faces, dtype=np.float64)

    bed_mask = (normals[:, 2] < -0.95) & (centroids[:, 2] <= (min_z + 0.5))
    bed_contact_area_cm2 = round(float(np.sum(areas[bed_mask])) / 100.0, 2)

    oh_idx = np.asarray(overhang_face_indices, dtype=np.int64)
    overhang_area_mm2 = float(np.sum(areas[oh_idx])) if oh_idx.size > 0 else 0.0
    overhang_area_cm2 = round(overhang_area_mm2 / 100.0, 2)

    if overhang_area_mm2 <= 1e-6:
        support_risk = "None"
    elif overhang_area_mm2 < 150.0:
        support_risk = "Low"
    elif overhang_area_mm2 < 500.0:
        support_risk = "Medium"
    else:
        support_risk = "High"

    return AdditiveAssessment(
        bed_contact_area_cm2=bed_contact_area_cm2,
        overhang_area_cm2=overhang_area_cm2,
        support_risk=support_risk,
        build_height_mm=build_height_mm,
    )


def compute_formative_assessment(
    mesh: trimesh.Trimesh,
    pull_vis_pct: float,
    draft_bad_faces: Sequence[int],
    undercut_faces: Sequence[int],
) -> FormativeAssessment:
    """Compute pull-axis visibility, draft compliance, undercut area, and side-action need."""
    normals = np.asarray(mesh.face_normals, dtype=np.float64)
    areas = np.asarray(mesh.area_faces, dtype=np.float64)
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)

    # Compute valid wall area strictly over wall clusters with Z-span >= 1.5 mm
    raw_walls = np.flatnonzero(np.abs(normals[:, 2]) <= 0.7)
    valid_wall_area = 0.0
    for cluster in _get_connected_clusters(mesh, raw_walls):
        cluster_z = vertices[faces[cluster], 2]
        if float(np.max(cluster_z) - np.min(cluster_z)) >= 1.5:
            valid_wall_area += float(np.sum(areas[cluster]))

    bad_draft_idx = np.asarray(draft_bad_faces, dtype=np.int64)
    bad_draft_area = float(np.sum(areas[bad_draft_idx])) if bad_draft_idx.size > 0 else 0.0
    if valid_wall_area > 1e-12:
        draft_compliance_pct = round(
            max(0.0, min(100.0, 100.0 * (1.0 - bad_draft_area / valid_wall_area))), 2
        )
    else:
        draft_compliance_pct = 100.0

    uc_idx = np.asarray(undercut_faces, dtype=np.int64)
    undercut_area_mm2 = float(np.sum(areas[uc_idx])) if uc_idx.size > 0 else 0.0
    undercut_area_cm2 = round(undercut_area_mm2 / 100.0, 2)
    requires_side_actions = uc_idx.size > 0 and undercut_area_mm2 >= 10.0

    return FormativeAssessment(
        pull_axis_visibility_pct=round(max(0.0, min(100.0, float(pull_vis_pct))), 2),
        draft_compliance_pct=draft_compliance_pct,
        undercut_area_cm2=undercut_area_cm2,
        requires_side_actions=requires_side_actions,
    )


def check_sharp_internal_corners(
    mesh: trimesh.Trimesh,
    min_radius_mm: float,
) -> Optional[DefectRegion]:
    """Detect sharp concave vertical internal pocket corners using pure NumPy adjacency (<30ms)."""
    adj = np.asarray(mesh.face_adjacency, dtype=np.int64)
    if adj.shape[0] == 0:
        return None

    angles_deg = np.degrees(np.asarray(mesh.face_adjacency_angles, dtype=np.float64))
    edges = np.asarray(mesh.face_adjacency_edges, dtype=np.int64)
    face_normals = np.asarray(mesh.face_normals, dtype=np.float64)
    face_areas = np.asarray(mesh.area_faces, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    vertices = np.asarray(mesh.vertices, dtype=np.float64)

    f1 = adj[:, 0]
    f2 = adj[:, 1]

    # 1. Ignore sliver faces
    area_mask = (face_areas[f1] >= 1.0) & (face_areas[f2] >= 1.0)

    # 2. Dihedral bend angle between 60° and 135° and near-vertical walls
    angle_mask = (angles_deg >= 60.0) & (angles_deg <= 135.0)
    vertical_wall_mask = (np.abs(face_normals[f1, 2]) < 0.35) & (np.abs(face_normals[f2, 2]) < 0.35)

    # 3. Require true vertical tool-axis edge (length >= 1.5 mm and |dz/len| >= 0.85)
    v_a_idx = edges[:, 0]
    v_b_idx = edges[:, 1]
    edge_vecs = vertices[v_b_idx] - vertices[v_a_idx]
    all_edge_lengths = np.linalg.norm(edge_vecs, axis=1)
    safe_len = np.maximum(all_edge_lengths, 1e-12)
    vertical_edge_mask = (all_edge_lengths >= 1.5) & (np.abs(edge_vecs[:, 2] / safe_len) >= 0.85)

    cand_idx = np.flatnonzero(area_mask & angle_mask & vertical_wall_mask & vertical_edge_mask)
    if cand_idx.size == 0:
        return None

    # 4. True 3D concave depth check using opposite vertices of both faces
    cf1 = f1[cand_idx]
    cf2 = f2[cand_idx]
    ca_idx = v_a_idx[cand_idx]
    cb_idx = v_b_idx[cand_idx]

    opp1_idx = np.sum(faces[cf1], axis=1) - ca_idx - cb_idx
    opp2_idx = np.sum(faces[cf2], axis=1) - ca_idx - cb_idx

    va_pts = vertices[ca_idx]
    v_opp1 = vertices[opp1_idx]
    v_opp2 = vertices[opp2_idx]
    n1 = face_normals[cf1]
    n2 = face_normals[cf2]

    depth_1 = np.einsum("ij,ij->i", v_opp2 - va_pts, n1)
    depth_2 = np.einsum("ij,ij->i", v_opp1 - va_pts, n2)
    concave_depth_mask = (depth_1 >= 0.35) & (depth_2 >= 0.35)

    hit_idx = cand_idx[concave_depth_mask]
    if hit_idx.size == 0:
        return None

    hit_edges = edges[hit_idx]
    edge_lengths = all_edge_lengths[hit_idx]
    total_length_mm = float(np.sum(edge_lengths))

    if hit_idx.size < 2 or total_length_mm < 6.0:
        return None

    # Group connected sharp edges via vertex union-find to count distinct physical corners
    parent: dict[int, int] = {}

    def _find(x: int) -> int:
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:
            parent[x], x = root, parent[x]
        return root

    for u_raw, v_raw in hit_edges:
        u, v = int(u_raw), int(v_raw)
        if u not in parent:
            parent[u] = u
        if v not in parent:
            parent[v] = v
        ru, rv = _find(u), _find(v)
        if ru != rv:
            parent[rv] = ru

    corner_count = len({_find(v) for v in parent})
    incident_faces = np.unique(np.concatenate([f1[hit_idx], f2[hit_idx]]))
    radius = round(float(min_radius_mm), 2)

    return DefectRegion(
        id="sharp_internal_corners",
        defect_type="sharp_internal_corner",
        severity="warning",
        summary=(
            f"{corner_count} sharp internal vertical corner(s) detected (0 mm radius, "
            f"{total_length_mm:.1f} mm total edge length) — add >= R{radius} mm fillets "
            f"or dogbones for endmill clearance."
        ),
        measured_value=0.0,
        threshold_value=radius,
        unit="mm",
        face_indices=incident_faces.tolist(),
        centroid_mm=_weighted_centroid(mesh, incident_faces),
    )
