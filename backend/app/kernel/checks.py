from __future__ import annotations

import itertools
import math
from typing import Any, Optional, Sequence

import numpy as np
import shapely
import trimesh
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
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

# Extruding stops making sense once this share of the extruded bar has to be machined away
MAX_EXTRUSION_MACHINING_PCT: float = 30.0
# A void is semi-hollow when its area exceeds this many times its mouth width squared
_SEMI_HOLLOW_RATIO: float = 3.0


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


def _triangle_sample_points(
    mesh: trimesh.Trimesh,
    face_indices: np.ndarray,
    subdivisions: int = 6,
) -> tuple[np.ndarray, np.ndarray]:
    """Return evenly spread interior points for each face and the face index owning each point.

    A CAD plane tessellates to a couple of large triangles, so one centroid ray says little about
    the rest of the triangle. These points measure how much of each triangle is really affected.
    """
    n = int(subdivisions)
    bary = np.array(
        [
            ((3 * i + 1) / (3 * n), (3 * j + 1) / (3 * n))
            for i in range(n)
            for j in range(n - i)
        ],
        dtype=np.float64,
    )
    bary = np.column_stack([1.0 - bary.sum(axis=1), bary])
    tris = np.asarray(mesh.triangles, dtype=np.float64)[face_indices]
    points = np.einsum("kb,fbd->fkd", bary, tris).reshape(-1, 3)
    return points, np.repeat(np.asarray(face_indices, dtype=np.int64), len(bary))


def _face_chord_error(mesh: trimesh.Trimesh) -> np.ndarray:
    """Estimate per face how far (mm) its flat triangle may sit from the true curved surface.

    A facet of a curved surface bends gently into neighbours of comparable size; an arc of chord L
    turning by angle a has a sag of about L * a / 8. Flat CAD faces score ~0 because their
    neighbours are coplanar, across a sharp edge, or much smaller fillet facets.
    """
    n_faces = len(mesh.faces)
    adj = np.asarray(mesh.face_adjacency, dtype=np.int64)
    if len(adj) == 0:
        return np.zeros(n_faces, dtype=np.float64)
    angles = np.asarray(mesh.face_adjacency_angles, dtype=np.float64)
    areas = np.asarray(mesh.area_faces, dtype=np.float64)
    smooth = (angles > math.radians(0.5)) & (angles < math.radians(40.0))

    turning = np.zeros(n_faces, dtype=np.float64)
    for own, other in ((adj[:, 0], adj[:, 1]), (adj[:, 1], adj[:, 0])):
        comparable = smooth & (areas[other] >= 0.1 * areas[own])
        np.add.at(turning, own[comparable], angles[comparable])

    tris = np.asarray(mesh.triangles, dtype=np.float64)
    longest_edge = np.max(np.linalg.norm(tris - np.roll(tris, 1, axis=1), axis=2), axis=1)
    error = longest_edge * turning / 8.0

    # The two triangles of one facet are coplanar; share the larger estimate between them
    flat = adj[angles <= math.radians(0.5)]
    if len(flat) > 0:
        shared = np.maximum(error[flat[:, 0]], error[flat[:, 1]])
        np.maximum.at(error, flat[:, 0], shared)
        np.maximum.at(error, flat[:, 1], shared)
    return error


def _facet_lean_error_deg(mesh: trimesh.Trimesh, chord_error: np.ndarray) -> np.ndarray:
    """Estimate how far (deg) each wall facet may lean in Z from the curved wall it approximates.

    The sine of the lean is the sag across the facet over its lever arm. A skewed triangle's arm is
    much shorter than its overall height: it is twice the area over the horizontal span.
    """
    xy = np.asarray(mesh.triangles, dtype=np.float64)[:, :, :2]
    span = np.max(np.linalg.norm(xy - np.roll(xy, 1, axis=1), axis=2), axis=1)
    lever = 2.0 * np.asarray(mesh.area_faces, dtype=np.float64) / np.maximum(span, 1e-6)
    return np.degrees(np.arcsin(np.minimum(chord_error / np.maximum(lever, 1e-6), 1.0)))


def _confirm_coarse_cluster(
    cluster: np.ndarray,
    face_areas: np.ndarray,
    flagged_fraction: np.ndarray,
    min_area_mm2: float,
) -> np.ndarray:
    """Apply the area floor to the confirmed part of a coarse cluster; drop mostly unaffected faces."""
    if float(np.sum(face_areas[cluster] * flagged_fraction)) < min_area_mm2:
        return np.empty(0, dtype=np.int64)
    kept = cluster[flagged_fraction >= 0.5]
    return kept if kept.size > 0 else cluster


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


def _tilt_directions(max_tilt_deg: float, allow_flips: bool) -> list[np.ndarray]:
    """Tool directions within max_tilt_deg of +Z (and of -Z when the part can be flipped).

    Rings sit every 5 deg (the slider step) so a larger limit always includes a smaller one.
    """
    limit = min(max(float(max_tilt_deg), 0.0), 180.0)
    coarse = [t for t in (30.0, 60.0, 90.0) if t <= limit] + [limit]
    candidates = [np.array(v, dtype=np.float64) for v in np.vstack([np.eye(3), -np.eye(3)])]
    candidates += list(_fibonacci_sphere_directions(8))
    azimuths = np.arange(8) * (math.pi / 4.0)
    for tilt_deg in coarse + [float(t) for t in range(5, int(limit) + 1, 5)]:
        t = math.radians(tilt_deg)
        for sign in (1.0, -1.0):
            candidates += [
                np.array([math.sin(t) * math.cos(a), math.sin(t) * math.sin(a), sign * math.cos(t)])
                for a in azimuths
            ]

    min_z = math.cos(math.radians(limit)) - 1e-6
    unique: dict[tuple[float, ...], np.ndarray] = {}
    for d in candidates:
        if d[2] >= min_z or (allow_flips and -d[2] >= min_z):
            unique.setdefault(tuple(np.round(d, 6) + 0.0), d)
    return list(unique.values())


def check_accessibility(
    mesh: trimesh.Trimesh,
    allowed_tool_axes: str,
    allow_flips: bool = True,
    build_axis: str = "Z",
    category: str = "subtractive",
    allowed_slides: int = 0,
    max_setups: Optional[int] = None,
    max_tilt_deg: Optional[float] = None,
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

    axes_mode = (allowed_tool_axes or "none").lower()

    # Best set of extra orientations when the setup count is capped; +Z is always the first setup
    acc_limited: Optional[np.ndarray] = None
    if axes_mode == "cardinal_6" and allow_flips and max_setups is not None and max_setups < 6:
        others = [-primary_axis] + [
            d for d in cardinal_dirs if abs(float(np.dot(d, primary_axis))) <= 0.99
        ]
        masks = [
            _raycast_direction_accessibility(mesh, s_centroids, s_normals, d, acc_z_plus)
            for d in others
        ]
        acc_limited = max(
            (
                np.logical_or.reduce([acc_z_plus, *combo])
                for combo in itertools.combinations(masks, max(0, int(max_setups) - 1))
            ),
            key=lambda mask: float(np.sum(s_areas[mask])),
        )

    # A tilt limit restricts which tool directions the 5-axis head can actually take
    tilt = float(max_tilt_deg) if axes_mode == "hemisphere" and max_tilt_deg is not None else None
    acc_tilted: Optional[np.ndarray] = None
    if tilt is not None:
        acc_tilted = acc_z_plus
        for d in _tilt_directions(tilt, allow_flips):
            acc_tilted = _raycast_direction_accessibility(
                mesh, s_centroids, s_normals, d, acc_tilted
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
    if acc_tilted is not None:
        accessible_pct["hemisphere"] = round(
            100.0 * float(np.sum(s_areas[acc_tilted])) / s_total_area, 2
        )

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

    rem_tilted: Optional[np.ndarray] = None
    higher_tilt_reaches_all = False
    if acc_tilted is not None:
        rem_tilted = _remaining_clusters(acc_tilted)
        if rem_tilted.size > 0:
            acc_any = acc_hemisphere | acc_tilted
            for d in _tilt_directions(180.0, True):
                acc_any = _raycast_direction_accessibility(
                    mesh, s_centroids, s_normals, d, acc_any
                )
            higher_tilt_reaches_all = _remaining_clusters(acc_any).size == 0

    if rem_tilted is not None and rem_tilted.size > 0:
        if higher_tilt_reaches_all:
            min_axes_required = "5-axis"
        else:
            min_axes_required = "Not CNC machinable"
        flips_required = 0
    elif rem_z_plus.size == 0:
        min_axes_required = "3-axis (1 setup)"
        flips_required = 0
    elif rem_z_both.size == 0:
        min_axes_required = "3-axis (1 flip)"
        flips_required = 1
    elif rem_cardinal_6.size == 0:
        min_axes_required = "3-axis (multi-setup / 3+2)"
        flips_required = 3
    elif rem_hemisphere.size == 0 or rem_tilted is not None:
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

    if axes_mode in {"none", "constant_cross_section"}:
        return assessment, defects

    if axes_mode == "z_plus":
        active_rem, active_label = rem_z_plus, "+Z single setup"
    elif axes_mode == "z_both":
        if not allow_flips:
            active_rem, active_label = rem_z_plus, "+Z single setup (flips disabled)"
        elif max_setups == 1:
            active_rem, active_label = rem_z_plus, "+Z single setup (1 setup allowed)"
        else:
            active_rem, active_label = rem_z_both, "±Z two-sided setup"
    elif axes_mode == "cardinal_6":
        if not allow_flips:
            active_rem, active_label = rem_z_plus, "+Z single setup (flips disabled)"
        elif acc_limited is not None:
            active_rem = _remaining_clusters(acc_limited)
            active_label = f"cardinal indexing limited to {max_setups} setup(s)"
        else:
            active_rem, active_label = rem_cardinal_6, "6-axis cardinal indexing"
    elif axes_mode == "hemisphere":
        if rem_tilted is None:
            active_rem, active_label = rem_hemisphere, "5-axis hemisphere"
        else:
            active_rem, active_label = rem_tilted, f"5-axis with {tilt:.0f} deg max tilt"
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
            advice = (
                "no tool direction reaches it, so the design must change there"
                if min_axes_required == "Not CNC machinable"
                else f"minimum required: {min_axes_required}"
            )
            summary = (
                f"{inaccessible_pct:.1f}% of surface area ({active_rem.size} faces) "
                f"is inaccessible under {active_label}; {advice}."
            )
            if acc_limited is not None:
                summary = (
                    f"{inaccessible_pct:.1f}% of surface area ({active_rem.size} faces) "
                    f"cannot be reached within {max_setups} setup(s) of cardinal indexing."
                )
            elif higher_tilt_reaches_all:
                summary += f" All of it is reachable with more than {tilt:.0f} deg of tilt."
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
    # Clusters below these limits are not dropped: they are re-measured with many rays per face
    # (see _blocked_fraction), because flat CAD faces tessellate to only two triangles.
    COARSE_DRAFT_CLUSTER_FACES = 6
    COARSE_UC_CLUSTER_FACES = 5
    FLAT_UC_CLUSTER_Z_SPAN_MM = 0.8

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
    def _check_obstructed_points(
        points: np.ndarray, origin_faces: np.ndarray, direction: np.ndarray, offset: Any
    ) -> np.ndarray:
        if origin_faces.size == 0:
            return np.empty(0, dtype=bool)
        origins = points + face_normals[origin_faces] * offset
        dirs = np.broadcast_to(direction, origins.shape).copy()
        hit_mask, hit_dist, hit_face = batched_ray_first(mesh, origins, dirs, batch_size=512)
        obs = np.zeros(origin_faces.size, dtype=bool)
        h_local = np.flatnonzero(hit_mask & (hit_face >= 0) & (hit_face != origin_faces))
        if h_local.size > 0:
            dots = np.einsum(
                "ij,ij->i",
                face_normals[origin_faces[h_local]],
                face_normals[hit_face[h_local]],
            )
            smooth_grazing = (hit_dist[h_local] < 0.55) & (dots > 0.65)
            obs[h_local] = ~smooth_grazing
        return obs

    def _check_obstructed_subset(
        sub_idx: np.ndarray, direction: np.ndarray, offset: float = 0.02
    ) -> np.ndarray:
        return _check_obstructed_points(
            s_centroids[sub_idx], sample_idx[sub_idx], direction, offset
        )

    chord_error = _face_chord_error(mesh)
    # A facet on a curved wall can lean several degrees away from the surface it approximates
    draft_error_deg = _facet_lean_error_deg(mesh, chord_error)

    def _blocked_fraction(cluster: np.ndarray) -> np.ndarray:
        """Fraction of each face blocked along its own pull side, at both 0.02 mm and 0.18 mm.

        For walls, the second ray starts further out when the facet's chord error is larger, and
        where tessellation makes the draft sign itself uncertain both pull directions must be
        blocked.
        """
        points, owners = _triangle_sample_points(
            mesh, cluster, subdivisions=6 if cluster.size <= 50 else 1
        )
        is_wall = np.abs(all_nz[owners]) <= SIN_WALL_MAX
        confirm_offset = np.where(is_wall, np.clip(chord_error[owners], 0.18, 1.0), 0.18)[:, None]

        def _blocked_along(idx: np.ndarray, direction: np.ndarray) -> np.ndarray:
            result = np.zeros(owners.size, dtype=bool)
            idx = idx[_check_obstructed_points(points[idx], owners[idx], direction, 0.02)]
            idx = idx[
                _check_obstructed_points(points[idx], owners[idx], direction, confirm_offset[idx])
            ]
            result[idx] = True
            return result

        nz_pts = all_nz[owners]
        uncertain = is_wall & (
            np.degrees(np.arcsin(np.abs(nz_pts))) <= draft_error_deg[owners]
        )
        up = _blocked_along(np.flatnonzero((nz_pts > SIN_DIR) | uncertain), plus_dir)
        down = _blocked_along(np.flatnonzero((nz_pts < -SIN_DIR) | uncertain), minus_dir)
        blocked_pts = np.where(uncertain, up & down, up | down)
        return blocked_pts.reshape(cluster.size, -1).mean(axis=1)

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
                        # Opposing slopes alone are not an undercut: cores from +Z and -Z can meet at a
                        # ridge or double countersink. Keep only faces their own core cannot reach.
                        enclosed = np.fromiter(sorted(keep_enclosed), dtype=np.int64)
                        full_undercut[enclosed[_blocked_fraction(enclosed) >= 0.5]] = True

    full_neg_draft &= ~full_undercut
    full_low_draft &= (~full_undercut) & (~full_neg_draft)

    # ------------------------------------------------------------------
    # E. Filtering & Internal vs. External Side-Action Classification
    # ------------------------------------------------------------------
    defects: list[DefectRegion] = []

    # 1. Undercuts: scale-aware area floor plus residual noise floor. Coarse or flat clusters (window
    #    ledges, flange undersides) are kept only if the area floor holds for their confirmed area.
    min_undercut_area = max(25.0, float(mesh.area) * 0.0004)
    undercut_clusters: list[np.ndarray] = []
    for cluster in _get_connected_clusters(mesh, np.flatnonzero(full_undercut)):
        if float(np.sum(face_areas[cluster])) < min_undercut_area:
            continue
        cluster_z = vertices[faces[cluster], 2]
        is_flat = float(np.max(cluster_z) - np.min(cluster_z)) < FLAT_UC_CLUSTER_Z_SPAN_MM
        if is_flat or cluster.size < COARSE_UC_CLUSTER_FACES:
            cluster = _confirm_coarse_cluster(
                cluster, face_areas, _blocked_fraction(cluster), min_undercut_area
            )
            if cluster.size == 0:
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

    # 2. Negative Draft (Die-Lock): connected components with >= 45 mm^2 of confirmed area
    neg_clusters: list[np.ndarray] = []
    for cluster in _get_connected_clusters(mesh, np.flatnonzero(full_neg_draft)):
        if float(np.sum(face_areas[cluster])) < MIN_DRAFT_CLUSTER_AREA_MM2:
            continue
        # Die-lock fails the part outright, so every cluster is confirmed, not just coarse ones
        cluster = _confirm_coarse_cluster(
            cluster, face_areas, _blocked_fraction(cluster), MIN_DRAFT_CLUSTER_AREA_MM2
        )
        if cluster.size > 0:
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

    # 3. Low Positive Draft: drop fillet tangency bands with Z-span < 1.8 mm, or area < 45 mm^2
    low_draft_clusters: list[np.ndarray] = []
    for cluster in _get_connected_clusters(mesh, np.flatnonzero(full_low_draft)):
        if cluster.size < COARSE_DRAFT_CLUSTER_FACES:
            # Too few facets to average out tessellation tilt: keep only clearly low-draft faces
            cluster = cluster[
                full_draft_deg[cluster] + draft_error_deg[cluster] < min_draft
            ]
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


class _SurfaceClearance:
    """Distance from interior points to the nearest mesh surface."""

    def __init__(self, mesh: trimesh.Trimesh, max_wall_mm: float) -> None:
        spacing = max(float(max_wall_mm) / 4.0, 0.25)
        count = int(np.clip(float(mesh.area) / spacing**2, 4000, 120000))
        points, self._owners = trimesh.sample.sample_surface(mesh, count, seed=42)
        self._triangles = np.asarray(mesh.triangles, dtype=np.float64)
        self._tree = cKDTree(points)
        self._k = min(8, count)

    def distance(self, points: np.ndarray) -> np.ndarray:
        """Nearest-sample search, refined with exact point-to-triangle distances."""
        _, idx = self._tree.query(points, k=self._k)
        tris = self._triangles[self._owners[idx.reshape(-1)]]
        queries = np.repeat(points, self._k, axis=0)
        closest = trimesh.triangles.closest_point(tris, queries)
        dist = np.linalg.norm(closest - queries, axis=1).reshape(len(points), self._k)
        return np.min(dist, axis=1)


# 18 fixed unit-vector rays (9 opposing pairs: X, Y, Z axes + 6 face diagonals)
_DIRS_18: np.ndarray = np.array(
    [
        [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0], [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0], [0.0, 0.0, -1.0],
        [1.0, 1.0, 0.0], [-1.0, -1.0, 0.0],
        [1.0, -1.0, 0.0], [-1.0, 1.0, 0.0],
        [1.0, 0.0, 1.0], [-1.0, 0.0, -1.0],
        [1.0, 0.0, -1.0], [-1.0, 0.0, 1.0],
        [0.0, 1.0, 1.0], [0.0, -1.0, -1.0],
        [0.0, 1.0, -1.0], [0.0, -1.0, 1.0],
    ],
    dtype=np.float64,
)
_DIRS_18 /= np.linalg.norm(_DIRS_18, axis=1, keepdims=True)


def _measure_walls(
    mesh: trimesh.Trimesh,
    points: np.ndarray,
    owner_faces: np.ndarray,
    min_wall_mm: Optional[float],
    max_wall_mm: Optional[float],
    clearance: Optional[_SurfaceClearance],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Measure (thickness, is_thin, is_thick) at surface points lying on owner_faces."""
    normals = np.asarray(mesh.face_normals, dtype=np.float64)
    p_normals = normals[owner_faces]
    n_pts = owner_faces.size

    inward_offset = 0.05
    ray_origins = points - p_normals * inward_offset
    ray_directions = -p_normals
    hit_mask, hit_dists, hit_tris = batched_ray_first(mesh, ray_origins, ray_directions)

    thickness = np.full(n_pts, np.nan, dtype=np.float64)
    valid_hits = hit_mask & (hit_tris >= 0) & (hit_tris != owner_faces)
    if np.any(valid_hits):
        vh_idx = np.flatnonzero(valid_hits)
        opposing_dot = np.einsum("ij,ij->i", p_normals[vh_idx], normals[hit_tris[vh_idx]])
        total_dists = hit_dists[vh_idx] + inward_offset
        keep = (opposing_dot < -0.88) & (total_dists >= 0.05)
        thickness[vh_idx[keep]] = total_dists[keep]

    is_thin = np.zeros(n_pts, dtype=bool)
    if min_wall_mm is not None:
        min_wall = float(min_wall_mm)
        thin_cand = np.flatnonzero(np.isfinite(thickness) & (thickness < min_wall))
        if thin_cand.size > 0:
            # Drop tiny rounded-fillet tips (both faces < 0.8 mm²) and vertex-adjacent hits
            faces_arr = np.asarray(mesh.faces, dtype=np.int64)
            area_faces = np.asarray(mesh.area_faces, dtype=np.float64)
            orig_f = owner_faces[thin_cand]
            hit_f = hit_tris[thin_cand]
            both_tiny = (area_faces[orig_f] < 0.8) & (area_faces[hit_f] < 0.8)
            shares_vertex = (
                (faces_arr[orig_f][:, :, None] == faces_arr[hit_f][:, None, :]).any(axis=(1, 2))
            )

            # Only candidates passing the sliver and reciprocal ray checks are thin
            rec_cand = thin_cand[~(both_tiny | shares_vertex)]
            if rec_cand.size > 0:
                rec_hit_f = hit_tris[rec_cand]
                rec_hit_n = normals[rec_hit_f]
                rec_hit_pt = (
                    ray_origins[rec_cand] + ray_directions[rec_cand] * hit_dists[rec_cand, None]
                )
                rev_hit, rev_dist, rev_tri = batched_ray_first(
                    mesh, rec_hit_pt - rec_hit_n * 0.05, -rec_hit_n, batch_size=512
                )
                rev_ok = (
                    rev_hit
                    & (rev_tri >= 0)
                    & (rev_tri != rec_hit_f)
                    & ((rev_dist + 0.05) <= min_wall * 1.15)
                )
                is_thin[rec_cand[rev_ok]] = True

    is_thick = np.zeros(n_pts, dtype=bool)
    if max_wall_mm is not None and clearance is not None:
        max_wall = float(max_wall_mm)
        thick_cand = np.flatnonzero(np.isfinite(thickness) & (thickness > max_wall))
        if thick_cand.size > 0:
            # Local thickness = diameter of the largest inscribed sphere centred on the inward ray.
            # Centres go deeper than max_wall / 2, so the surface the ray started from can never
            # cap the result below the limit; ribs and thin plates stay capped by their side walls.
            cand_d = thickness[thick_cand]
            depths = np.column_stack(
                [np.full(cand_d.size, max_wall * f) for f in (0.56, 0.75, 1.0)]
                + [cand_d * 0.25, cand_d * 0.5]
            )
            depths = np.minimum(depths, cand_d[:, None] * 0.5)
            centers = points[thick_cand, None, :] - p_normals[thick_cand, None, :] * depths[:, :, None]
            radii = clearance.distance(centers.reshape(-1, 3)).reshape(depths.shape)
            best = np.argmax(radii, axis=1)
            rows = np.arange(thick_cand.size)
            best_centers = centers[rows, best]
            sphere_diam = 2.0 * radii[rows, best]

            # Interior containment check: rays from an interior point hit backfaces
            # (dot(ray_dir, hit_normal) > 0); rays from escaped exterior points hit frontfaces (< 0).
            span_dirs = np.tile(_DIRS_18, (thick_cand.size, 1))
            hit_18, _, tri_18 = batched_ray_first(mesh, np.repeat(best_centers, 18, axis=0), span_dirs)
            valid_18 = hit_18 & (tri_18 >= 0)
            front_18 = np.zeros(valid_18.shape, dtype=bool)
            v_idx = np.flatnonzero(valid_18)
            if v_idx.size > 0:
                front_18[v_idx] = (
                    np.einsum("ij,ij->i", span_dirs[v_idx], normals[tri_18[v_idx]]) < 0.0
                )
            total_hits = np.sum(valid_18.reshape(-1, 18), axis=1)
            front_hits = np.sum(front_18.reshape(-1, 18), axis=1)
            escaped = (total_hits == 0) | ((front_hits / np.maximum(total_hits, 1)) > 0.25)

            true_thickness = np.minimum(cand_d, sphere_diam)
            thickness[thick_cand] = np.where(escaped, np.nan, true_thickness)
            is_thick[thick_cand] = (~escaped) & (true_thickness > max_wall * 1.08)

    return thickness, is_thin, is_thick


def check_wall_thickness(
    mesh: trimesh.Trimesh,
    min_wall_mm: Optional[float],
    max_wall_mm: Optional[float],
    exclude_z_caps: bool = False,
) -> list[DefectRegion]:
    """Estimate local wall thickness via chunked closest-hit rays & an inscribed-sphere check."""
    if min_wall_mm is None and max_wall_mm is None:
        return []

    n_faces = len(mesh.faces)
    if n_faces == 0:
        return []

    centroids = np.asarray(mesh.triangles_center, dtype=np.float64)
    normals = np.asarray(mesh.face_normals, dtype=np.float64)

    if exclude_z_caps:
        eligible_mask = np.abs(normals[:, 2]) <= 0.70
        eligible_idx = np.flatnonzero(eligible_mask)
        if eligible_idx.size == 0:
            return []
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
        if sample_idx.size < n_faces:
            # Stride sampling skips most faces of a dense mesh; always include the largest ones so
            # flat two-triangle walls are measured no matter how finely the rest is tessellated.
            face_areas = np.asarray(mesh.area_faces, dtype=np.float64)
            largest = np.argsort(-face_areas, kind="stable")[: MAX_RAY_SAMPLES // 2]
            sample_idx = np.union1d(sample_idx, largest)

    s_centroids = centroids[sample_idx]
    s_normals = normals[sample_idx]
    clearance = _SurfaceClearance(mesh, max_wall_mm) if max_wall_mm is not None else None

    sampled_thickness, sampled_thin, sampled_thick = _measure_walls(
        mesh, s_centroids, sample_idx, min_wall_mm, max_wall_mm, clearance
    )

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
        all_areas = np.asarray(mesh.area_faces, dtype=np.float64)
        thin_parts: list[np.ndarray] = []
        for cluster in _get_connected_clusters(mesh, np.flatnonzero(full_thin)):
            if float(np.sum(all_areas[cluster])) < min_thin_cluster_area:
                continue
            # One centroid ray cannot speak for a large triangle: measure those across their whole face
            large = np.flatnonzero(all_areas[cluster] >= 5.0)
            if large.size > 0:
                thin_fraction = np.ones(cluster.size, dtype=np.float64)
                pts, owners = _triangle_sample_points(mesh, cluster[large])
                _, thin_pts, _ = _measure_walls(mesh, pts, owners, min_wall_mm, None, None)
                thin_fraction[large] = thin_pts.reshape(large.size, -1).mean(axis=1)
                cluster = _confirm_coarse_cluster(
                    cluster, all_areas, thin_fraction, min_thin_cluster_area
                )
                if cluster.size == 0:
                    continue
            thin_parts.append(cluster)
        thin_indices = np.concatenate(thin_parts) if thin_parts else np.empty(0, dtype=np.int64)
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
        min_thick_cluster_area = 40.0
        all_areas = np.asarray(mesh.area_faces, dtype=np.float64)
        thick_indices = _filter_small_face_clusters(
            mesh, np.flatnonzero(full_thick), min_cluster_area_mm2=min_thick_cluster_area
        )
        if thick_indices.size > 0:
            # A flag may come from one ray that met a rib or boss, or from a neighbouring face.
            # Measure every flagged face itself, and large ones across their whole area.
            thick_fraction = np.zeros(n_faces, dtype=np.float64)
            is_large = all_areas[thick_indices] >= 5.0
            for group, subdivisions in ((thick_indices[is_large], 6), (thick_indices[~is_large], 1)):
                if group.size == 0:
                    continue
                pts, owners = _triangle_sample_points(mesh, group, subdivisions)
                pt_thickness, _, pt_thick = _measure_walls(
                    mesh, pts, owners, None, max_wall_mm, clearance
                )
                thick_fraction[group] = pt_thick.reshape(group.size, -1).mean(axis=1)
                face_thickness[group] = np.max(
                    np.where(pt_thick, pt_thickness, 0.0).reshape(group.size, -1), axis=1
                )
            thick_parts = [
                _confirm_coarse_cluster(
                    cluster, all_areas, thick_fraction[cluster], min_thick_cluster_area
                )
                for cluster in _get_connected_clusters(mesh, thick_indices)
            ]
            thick_indices = np.concatenate(thick_parts)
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


def _merge_close_points(segments: np.ndarray, tolerance: float = 1e-4) -> np.ndarray:
    """Give segment endpoints within `tolerance` mm identical coordinates.

    polygonize only joins exact matches, and rounding can still split two nearly equal points.
    """
    points = segments.reshape(-1, 2)
    pairs = cKDTree(points).query_pairs(tolerance, output_type="ndarray")
    links = coo_matrix(
        (np.ones(len(pairs), dtype=bool), (pairs[:, 0], pairs[:, 1])), shape=(len(points),) * 2
    )
    _, labels = connected_components(links, directed=False)
    _, first = np.unique(labels, return_index=True)
    return points[first[labels]].reshape(segments.shape)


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
    segs_2d = _merge_close_points(np.asarray(lines, dtype=np.float64)[:, :, proj_cols])
    seg_lens = np.linalg.norm(segs_2d[:, 1] - segs_2d[:, 0], axis=1)
    segs_2d = segs_2d[seg_lens > 1e-6]
    if len(segs_2d) < 3:
        return None

    try:
        raw_polys = list(shapely.polygonize(shapely.linestrings(segs_2d)).geoms)
    except Exception:
        return None

    if not raw_polys:
        return None

    # polygonize returns every enclosed region, holes included. A region is solid when an odd number
    # of outlines surround it (even-odd rule).
    faces = np.array(raw_polys, dtype=object)
    outlines = shapely.polygons(shapely.get_exterior_ring(faces))
    for shapes in (faces, outlines):
        invalid = ~shapely.is_valid(shapes)
        shapes[invalid] = shapely.buffer(shapes[invalid], 0)
    face_area = float(np.sum(shapely.area(faces)))
    if abs(float(shapely.union_all(faces).area) - face_area) <= 1e-6 * face_area:
        inside, _ = shapely.STRtree(outlines).query(
            shapely.point_on_surface(faces), predicate="within"
        )
        depth = np.bincount(inside, minlength=len(faces))
        combined = shapely.union_all(faces[depth % 2 == 1])
    else:
        # Interpenetrating bodies: regions overlap, so combine the outlines one by one (slower)
        combined = outlines[0]
        for outline in outlines[1:]:
            combined = combined.symmetric_difference(outline)
    if not combined.is_valid:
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


def compute_die_profile(
    mesh: trimesh.Trimesh,
    max_slices: int = 48,
) -> tuple[Optional[Polygon | MultiPolygon], float, bool]:
    """Find the profile a die must produce along Z and how much is then machined away.

    The profile is everything any cross-section covers, because machining only removes metal.
    Returns (profile, machined-away %, whether any secondary machining is needed).
    """
    z_min, z_max = float(mesh.bounds[0][2]), float(mesh.bounds[1][2])
    length = z_max - z_min
    if length < 1e-4:
        return None, 100.0, True

    # Slice between vertex levels so short features on long parts are not stepped over
    levels = np.unique(np.round(np.asarray(mesh.vertices[:, 2], dtype=np.float64), 3))
    middles = (levels[1:] + levels[:-1])[np.diff(levels) > 2e-3] / 2.0
    n_even = max_slices // 3
    if middles.size > max_slices - n_even:
        picks = np.linspace(0, middles.size - 1, max_slices - n_even).round().astype(int)
        middles = middles[picks]
    even = z_min + (np.arange(n_even) + 0.5) * length / n_even
    coords = np.unique(np.concatenate([middles, even]))

    sections = [_slice_mesh_to_2d_polygon(mesh, 2, float(z)) for z in coords]
    solid_sections = [p for p in sections if p is not None]
    if not solid_sections:
        return None, 100.0, True
    # Close hairline gaps left by rounding between sections
    profile = _extract_polygonal(
        shapely.union_all(solid_sections).buffer(0.01, join_style="mitre").buffer(-0.01, join_style="mitre")
    )
    if profile is None:
        return None, 100.0, True

    areas = np.array([0.0 if p is None else p.area for p in sections])
    if mesh.is_volume:
        volume = float(mesh.volume)
    else:
        edges = np.concatenate([[z_min], (coords[1:] + coords[:-1]) / 2.0, [z_max]])
        volume = float(np.sum(areas * np.diff(edges)))
    machined_pct = float(np.clip(100.0 * (1.0 - volume / (profile.area * length)), 0.0, 100.0))
    needs_machining = bool(np.any(profile.area - areas > max(1.0, profile.area * 0.002)))
    return profile, machined_pct, needs_machining


def _polygon_parts(geom: Optional[Polygon | MultiPolygon]) -> list[Polygon]:
    if geom is None or geom.is_empty:
        return []
    return list(geom.geoms) if isinstance(geom, MultiPolygon) else [geom]


def _classify_die_profile(profile: Polygon | MultiPolygon) -> str:
    """Classify a die profile by its voids: Hollow (enclosed), Semi-Hollow (narrow mouth) or Solid."""
    parts = _polygon_parts(profile)
    if any(ring for part in parts for ring in part.interiors):
        return "Hollow"
    x0, y0, x1, y1 = profile.bounds
    # Closing the profile by a gap width seals every mouth narrower than it; see what that encloses
    for gap in np.geomspace(0.25, max(min(x1 - x0, y1 - y0), 0.5), 24):
        closed = _extract_polygonal(profile.buffer(gap / 2.0).buffer(-gap / 2.0))
        filled = shapely.union_all([Polygon(p.exterior) for p in _polygon_parts(closed)])
        voids = _extract_polygonal(filled.difference(profile))
        if any(void.area > _SEMI_HOLLOW_RATIO * gap**2 for void in _polygon_parts(voids)):
            return "Semi-Hollow"
    return "Solid"


def _die_wall_ratio(profile: Polygon | MultiPolygon) -> float:
    """Thickest-to-thinnest ratio of a die profile, measured with inscribed circles."""
    parts = _polygon_parts(profile)
    thickest = max(2.0 * float(shapely.maximum_inscribed_circle(p).length) for p in parts)

    def has_thinner_than(width: float) -> bool:
        # Mitred opening keeps corners intact, so it only removes walls thinner than `width`
        opened = profile.buffer(-width / 2.0, join_style="mitre").buffer(
            width / 2.0, join_style="mitre"
        )
        lost = _extract_polygonal(profile.difference(opened))
        return any(p.area > max(width**2, 0.25) for p in _polygon_parts(lost))

    low = 0.1
    for width in np.geomspace(0.1, max(thickest, 0.2), 40):
        if has_thinner_than(float(width)):
            high = float(width)
            for _ in range(8):
                middle = (low + high) / 2.0
                if has_thinner_than(middle):
                    high = middle
                else:
                    low = middle
            return max(1.0, round(thickest / high, 2))
        low = float(width)
    return 1.0


def _die_tongues(
    profile: Polygon | MultiPolygon, max_ratio: float
) -> tuple[float, float, float, list[Polygon]]:
    """Find the slender steel tongues a die needs to form the profile's open channels.

    Returns (worst depth-to-gap ratio, its depth, its gap, channels exceeding `max_ratio`).
    Enclosed voids are formed by a mandrel rather than a tongue, so they are ignored.
    """
    worst = (0.0, 0.0, 0.0)
    exceeding: list[Polygon] = []
    for part in _polygon_parts(profile):
        solid = Polygon(part.exterior)
        x0, y0, x1, y1 = solid.bounds
        # A channel deeper than it is wide always has a mouth narrower than the profile itself
        widest = max(min(x1 - x0, y1 - y0), 0.5)
        n_widths = max(2, math.ceil(math.log(widest / 0.25, 1.12)))
        for width in np.geomspace(widest, 0.25, n_widths):
            # Closing by `width` seals every mouth narrower than it, at the mouth's own corners
            closed = _extract_polygonal(
                solid.buffer(width / 2.0, join_style="round").buffer(-width / 2.0)
            )
            sealed = shapely.union_all([Polygon(p.exterior) for p in _polygon_parts(closed)])
            # Opening by a hair drops the zero-width slivers rounding leaves along straight walls
            voids = sealed.difference(solid).buffer(-0.005, join_style="mitre")
            voids = _extract_polygonal(voids.buffer(0.005, join_style="mitre"))
            for channel in _polygon_parts(voids):
                if channel.area < 0.1:
                    continue
                mouth = channel.boundary.difference(solid.buffer(5e-3))
                # The opening can come back in several pieces, so span it by its two farthest points
                points = shapely.get_coordinates(mouth)
                if len(points) < 2:
                    continue
                spans = np.linalg.norm(points[:, None] - points[None, :], axis=2)
                i, j = np.unravel_index(int(np.argmax(spans)), spans.shape)
                start, end = points[i], points[j]
                gap = float(np.linalg.norm(end - start))
                if gap < 0.05:
                    continue
                along = (end - start) / gap
                gap += 0.01  # restore what the 0.005 mm wall clearance took off each side
                offsets = np.asarray(channel.exterior.coords) - start
                depth = float(np.max(np.abs(offsets[:, 0] * along[1] - offsets[:, 1] * along[0])))
                if depth < 0.5:
                    continue
                ratio = depth / gap
                # Widest first: on a near tie, report the whole channel and not its narrow end
                if ratio > worst[0] * 1.02:
                    worst = (ratio, depth, gap)
                if round(ratio, 2) > max_ratio:
                    exceeding.append(channel)
    return worst[0], worst[1], worst[2], exceeding


def _machined_faces(mesh: trimesh.Trimesh, profile: Polygon | MultiPolygon) -> np.ndarray:
    """Faces that are neither on the extruded outline nor on the two sawn ends."""
    centers = np.asarray(mesh.triangles_center, dtype=np.float64)
    normal_z = np.abs(np.asarray(mesh.face_normals, dtype=np.float64)[:, 2])
    outline = profile.boundary
    shapely.prepare(outline)
    on_outline = (normal_z < 0.05) & shapely.dwithin(outline, shapely.points(centers[:, :2]), 0.05)
    end_distance = np.minimum(
        np.abs(centers[:, 2] - mesh.bounds[0][2]), np.abs(centers[:, 2] - mesh.bounds[1][2])
    )
    on_end = (normal_z > 0.99) & (end_distance < 0.05)
    return np.flatnonzero(~(on_outline | on_end))


def check_extrusion(
    mesh: trimesh.Trimesh,
    max_ccd_mm: float = 250.0,
    max_wall_ratio: float = 4.0,
    max_tongue_ratio: float = 3.0,
) -> tuple[ExtrusionAssessment, list[DefectRegion]]:
    """Evaluate extrusion along Z: machining left over, CCD, profile type, wall and tongue ratios.

    Everything except the leftover machining is judged on the die profile, not the finished part.
    """
    consistency_pct, _, _ = compute_axis_profile_consistency(mesh, axis_idx=2, n_slices=7)
    # More slices can only raise the machined share, so a clear failure needs no detailed pass
    profile, machined_pct, needs_machining = compute_die_profile(mesh, max_slices=18)
    if machined_pct <= MAX_EXTRUSION_MACHINING_PCT + 5.0:
        profile, machined_pct, needs_machining = compute_die_profile(mesh)

    if profile is not None:
        outline = _extract_polygonal(profile.simplify(0.02)) or profile
        profile_type = _classify_die_profile(outline)
        closed_chambers = sum(len(part.interiors) for part in _polygon_parts(outline))
        ccd_mm = float(shapely.minimum_bounding_radius(profile) * 2.0)
        wall_ratio = _die_wall_ratio(outline)
        tongue_ratio, tongue_depth, tongue_gap, channels = _die_tongues(
            outline, float(max_tongue_ratio)
        )
        machined_indices = _machined_faces(mesh, profile)
    else:
        profile_type = "Solid"
        closed_chambers = 0
        ccd_mm = float(math.hypot(float(mesh.extents[0]), float(mesh.extents[1])))
        wall_ratio = 1.0
        tongue_ratio, tongue_depth, tongue_gap, channels = 0.0, 0.0, 0.0, []
        machined_indices = np.empty(0, dtype=np.int64)

    is_extrudable = machined_pct <= MAX_EXTRUSION_MACHINING_PCT
    secondary_ops_needed = is_extrudable and needs_machining

    defects: list[DefectRegion] = []
    part_center = [round(float(v), 2) for v in mesh.centroid]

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
                centroid_mm=part_center,
            )
        )

    if not is_extrudable or secondary_ops_needed:
        if is_extrudable:
            summary = (
                f"The profile can be extruded, but {machined_pct:.1f}% of the metal must then be "
                "removed by secondary CNC machining."
            )
        else:
            summary = (
                f"{machined_pct:.1f}% of the extruded metal would have to be machined away "
                f"(limit {MAX_EXTRUSION_MACHINING_PCT:.0f}%); the shape varies too much along the "
                "extrusion axis."
            )
        defects.append(
            DefectRegion(
                id="extrusion_secondary_ops" if is_extrudable else "non_extrudable_profile",
                defect_type="non_extrudable",
                severity="warning" if is_extrudable else "critical",
                summary=summary,
                measured_value=round(machined_pct, 1),
                threshold_value=MAX_EXTRUSION_MACHINING_PCT,
                unit="%",
                face_indices=machined_indices.tolist(),
                centroid_mm=_weighted_centroid(mesh, machined_indices)
                if machined_indices.size > 0
                else part_center,
            )
        )

    if is_extrudable and wall_ratio > float(max_wall_ratio):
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
                centroid_mm=part_center,
            )
        )

    if is_extrudable and round(tongue_ratio, 2) > float(max_tongue_ratio):
        channel_area = shapely.union_all(channels)
        shapely.prepare(channel_area)
        centers = np.asarray(mesh.triangles_center, dtype=np.float64)
        is_wall = np.abs(np.asarray(mesh.face_normals, dtype=np.float64)[:, 2]) < 0.05
        channel_faces = np.flatnonzero(
            is_wall & shapely.dwithin(channel_area, shapely.points(centers[:, :2]), 0.05)
        )
        channel_faces = np.setdiff1d(channel_faces, machined_indices)
        defects.append(
            DefectRegion(
                id="extrusion_tongue_ratio",
                defect_type="deep_channel",
                severity="warning",
                summary=(
                    f"A channel {tongue_depth:.1f} mm deep with a {tongue_gap:.1f} mm gap "
                    f"({tongue_ratio:.2f}:1) exceeds the {float(max_tongue_ratio):.1f}:1 limit; the "
                    "slender die tongue that forms it may bend or break."
                ),
                measured_value=round(tongue_ratio, 2),
                threshold_value=round(float(max_tongue_ratio), 2),
                unit=":1",
                face_indices=channel_faces.tolist(),
                centroid_mm=_weighted_centroid(mesh, channel_faces)
                if channel_faces.size > 0
                else part_center,
            )
        )

    assessment = ExtrusionAssessment(
        is_constant_cross_section=is_extrudable,
        profile_consistency_pct=round(consistency_pct, 1),
        machined_away_pct=round(machined_pct, 1),
        profile_type=profile_type,  # type: ignore[arg-type]
        closed_chambers=closed_chambers,
        circumscribing_circle_mm=round(ccd_mm, 2),
        max_ccd_mm=round(float(max_ccd_mm), 2),
        wall_thickness_ratio=wall_ratio,
        tongue_ratio=round(tongue_ratio, 2),
        max_tongue_ratio=round(float(max_tongue_ratio), 2),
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
