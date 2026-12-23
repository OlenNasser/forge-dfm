"""Can an endmill reach into the part's pockets and slots?"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import trimesh

from backend.app.kernel.checks import (
    _get_connected_clusters,
    _map_sampled_flags_to_full,
    _triangle_sample_points,
    _weighted_centroid,
    batched_ray_first,
    sample_faces,
)
from backend.app.kernel.fillets import InternalFillet
from backend.app.schemas import DefectRegion

_MAX_FACES: int = 2500
_MAX_LARGE_FACES: int = 500
_LARGE_FACE_MM2: float = 4.0
_WALL_DOT: float = 0.1
_OPPOSING_DOT: float = -0.9
_MIN_GAP_MM: float = 0.05
_MIN_DEPTH_MM: float = 0.5
_MIN_AREA_MM2: float = 10.0
_FIT_TOL: float = 0.02
_LIMIT_TOL: float = 0.01
# Offsets that keep rays from starting on, or running along, the surface being measured
_SKIN_MM: float = 0.02
_NUDGE_MM: float = 1e-3


def _sample_wall_points(mesh: trimesh.Trimesh) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (points, owning face, sampled faces) for faces that can be a wall of some tool axis."""
    areas = np.asarray(mesh.area_faces, dtype=np.float64)
    normals = np.asarray(mesh.face_normals, dtype=np.float64)
    largest = np.argsort(-areas, kind="stable")[: _MAX_FACES // 2]
    faces = np.union1d(sample_faces(mesh, _MAX_FACES), largest)
    faces = faces[(np.abs(normals[faces]) < _WALL_DOT).any(axis=1) & (areas[faces] > 1e-6)]

    big = faces[areas[faces] >= _LARGE_FACE_MM2]
    big = big[np.argsort(-areas[big], kind="stable")][:_MAX_LARGE_FACES]
    small = np.setdiff1d(faces, big)
    points = np.asarray(mesh.triangles_center, dtype=np.float64)[small]
    owners = small
    if big.size:
        # One centroid cannot speak for a large wall triangle
        big_points, big_owners = _triangle_sample_points(mesh, big, subdivisions=4)
        points = np.vstack([points, big_points])
        owners = np.concatenate([owners, big_owners])
    return points, owners, faces


def _opposing_gap(mesh: trimesh.Trimesh, points: np.ndarray, normals: np.ndarray) -> np.ndarray:
    """Width of the void in front of each wall point, inf when no wall faces it."""
    hit, dist, tri = batched_ray_first(mesh, points + normals * _NUDGE_MM, normals)
    gap = np.full(len(points), np.inf)
    idx = np.flatnonzero(hit)
    facing = np.einsum("ij,ij->i", normals[idx], mesh.face_normals[tri[idx]]) < _OPPOSING_DOT
    idx = idx[facing]
    gap[idx] = dist[idx] + _NUDGE_MM
    return gap


def _exit_distance(mesh: trimesh.Trimesh, origins: np.ndarray, direction: np.ndarray) -> np.ndarray:
    hit, dist, _ = batched_ray_first(mesh, origins, np.tile(direction, (len(origins), 1)))
    return np.where(hit, dist, 0.0)


def _cut_depths(
    mesh: trimesh.Trimesh,
    points: np.ndarray,
    normals: np.ndarray,
    gap: np.ndarray,
    offset: np.ndarray,
    shared_height: np.ndarray,
    direction: np.ndarray,
    can_flip: bool,
) -> np.ndarray:
    """Depth the tool must reach along `direction` at each wall point, inf where it cannot get in.

    `shared_height` marks slot points, where only the lower of the two walls confines the tool.
    """
    n = len(points)
    depth = np.full(n, np.inf)
    if n == 0:
        return depth
    centres = points + normals * offset[:, None]
    blocked, _, _ = batched_ray_first(mesh, centres, np.tile(direction, (n, 1)))
    open_idx = np.flatnonzero(~blocked)
    if open_idx.size == 0:
        return depth

    c = centres[open_idx]
    behind = points[open_idx] - normals[open_idx] * _SKIN_MM
    pair = np.flatnonzero(shared_height[open_idx])
    opposite = (
        points[open_idx[pair]] + normals[open_idx[pair]] * (gap[open_idx[pair]] + _SKIN_MM)[:, None]
    )

    above = _exit_distance(mesh, behind, direction)
    above[pair] = np.minimum(above[pair], _exit_distance(mesh, opposite, direction))

    floor_hit, floor_dist, _ = batched_ray_first(mesh, c, np.tile(-direction, (len(c), 1)))
    below = floor_dist.copy()
    through = np.flatnonzero(~floor_hit)
    if through.size:
        below[through] = _exit_distance(mesh, behind[through], -direction)
        in_pair = np.isin(through, pair)
        if in_pair.any():
            rows = through[in_pair]
            other = opposite[np.searchsorted(pair, rows)]
            below[rows] = np.minimum(below[rows], _exit_distance(mesh, other, -direction))

    total = above + below
    if can_flip:
        total[through] *= 0.5
    depth[open_idx] = total
    return depth


def _in_round_hole(
    mesh: trimesh.Trimesh,
    points: np.ndarray,
    normals: np.ndarray,
    gap: np.ndarray,
    axes: np.ndarray,
) -> np.ndarray:
    """True where every chord through the gap midpoint, across the tool axis, has the gap's length.

    Whole chords rather than radii, because a point near a facet edge puts the midpoint off-centre.
    """
    round_wall = np.zeros(len(points), dtype=bool)
    idx = np.flatnonzero(np.isfinite(gap))
    if idx.size == 0:
        return round_wall
    axis = axes[idx]
    u = normals[idx] - axis * np.einsum("ij,ij->i", normals[idx], axis)[:, None]
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    v = np.cross(axis, u)
    angles = np.arange(8) * (np.pi / 4.0)
    rays = u[:, None, :] * np.cos(angles)[:, None] + v[:, None, :] * np.sin(angles)[:, None]
    mid = points[idx] + normals[idx] * (gap[idx] / 2.0)[:, None]
    hit, dist, _ = batched_ray_first(mesh, np.repeat(mid, 8, axis=0), rays.reshape(-1, 3))
    dist = np.where(hit, dist, np.inf).reshape(-1, 8)
    chords = (dist[:, :4] + dist[:, 4:]) / gap[idx][:, None]
    round_wall[idx] = (np.abs(chords - 1.0) <= 0.07).all(axis=1)
    return round_wall


def _tool_directions(
    allowed_tool_axes: str,
    allow_flips: bool,
    max_setups: Optional[int],
    max_tilt_deg: Optional[float],
) -> list[np.ndarray]:
    axes = np.eye(3)
    directions = [axes[2]]
    if allow_flips and (max_setups is None or max_setups > 1):
        directions.append(-axes[2])
    mode = (allowed_tool_axes or "").lower()
    # Coming in from the side takes a 90 deg tilt on a 5-axis head
    can_tilt = max_tilt_deg is None or max_tilt_deg >= 90.0
    sides_allowed = (mode == "hemisphere" and can_tilt) or (mode == "cardinal_6" and allow_flips)
    if sides_allowed and (max_setups is None or max_setups >= 3):
        directions += [axes[0], -axes[0], axes[1], -axes[1]]
    return directions


def _face_region(
    mesh: trimesh.Trimesh,
    points_owner: np.ndarray,
    flagged: np.ndarray,
    sampled_faces: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Turn flagged points into (faces to highlight, mask of flagged points that survive the floor)."""
    n_faces = len(mesh.faces)
    total = np.bincount(points_owner, minlength=n_faces)
    bad = np.bincount(points_owner[flagged], minlength=n_faces)
    fraction = bad / np.maximum(total, 1)

    areas = np.asarray(mesh.area_faces, dtype=np.float64)
    if sampled_faces.size < n_faces and flagged.any():
        # Unsampled slivers of a dense mesh take the verdict of their sampled neighbours
        mapped = _map_sampled_flags_to_full(
            sampled_faces,
            fraction[sampled_faces] >= 0.5,
            np.asarray(mesh.triangles_center),
            np.asarray(mesh.face_normals),
            max(2.0, float(np.linalg.norm(mesh.extents)) * 0.01),
        )
        mapped[sampled_faces] = False
        fraction[mapped] = 1.0

    kept = [
        cluster
        for cluster in _get_connected_clusters(mesh, np.flatnonzero(fraction > 0.0))
        if float(np.sum(areas[cluster] * fraction[cluster])) >= _MIN_AREA_MM2
    ]
    faces = np.sort(np.concatenate(kept)) if kept else np.empty(0, dtype=np.int64)
    return faces, flagged & np.isin(points_owner, faces)


def _region(
    mesh: trimesh.Trimesh,
    defect_id: str,
    summary: str,
    measured: float,
    threshold: float,
    unit: str,
    faces: np.ndarray,
) -> DefectRegion:
    return DefectRegion(
        id=defect_id,
        defect_type="tool_reach",
        severity="warning",
        summary=summary,
        measured_value=round(float(measured), 2),
        threshold_value=round(float(threshold), 2),
        unit=unit,
        face_indices=faces.tolist(),
        centroid_mm=_weighted_centroid(mesh, faces),
    )


def check_tool_reach(
    mesh: trimesh.Trimesh,
    allowed_tool_axes: str,
    allow_flips: bool,
    max_setups: Optional[int],
    tool_diameter_mm: Optional[float],
    max_reach_ratio: Optional[float],
    max_cut_depth_mm: Optional[float],
    fillets: Sequence[InternalFillet] = (),
    max_tilt_deg: Optional[float] = None,
) -> list[DefectRegion]:
    """Check slot width, tool depth-to-diameter and cut depth for a part oriented to +Z."""
    if tool_diameter_mm is None and max_reach_ratio is None and max_cut_depth_mm is None:
        return []
    if len(mesh.faces) == 0:
        return []

    tool = float(tool_diameter_mm) if tool_diameter_mm is not None else None
    min_fit = tool * (1.0 - _FIT_TOL) if tool is not None else 0.0
    directions = _tool_directions(allowed_tool_axes, allow_flips, max_setups, max_tilt_deg)

    points, owners, sampled_faces = _sample_wall_points(mesh)
    normals = np.asarray(mesh.face_normals, dtype=np.float64)[owners]
    n = len(points)
    gap = _opposing_gap(mesh, points, normals)
    usable = gap >= _MIN_GAP_MM
    points, owners, normals, gap, n = (
        points[usable], owners[usable], normals[usable], gap[usable], int(usable.sum())
    )

    half_tool = tool / 2.0 if tool is not None else np.inf
    offset = np.minimum(gap / 2.0, half_tool)
    offset[~np.isfinite(offset)] = 0.5
    # A slot only barely wider than the tool is confined by both walls
    tight = gap <= (tool * (1.0 + _FIT_TOL) if tool is not None else 0.0)

    # Best (shallowest) depth over the permitted axes: the confined depth and the wall's own depth
    slot_depth = np.full(n, np.inf)
    wall_depth = np.full(n, np.inf)
    slot_axis = np.tile(directions[0], (n, 1))
    wall_axis = slot_axis.copy()
    for d in directions:
        rows = np.flatnonzero(np.abs(normals @ d) < _WALL_DOT)
        if rows.size == 0:
            continue
        flip = any(np.allclose(other, -d) for other in directions)
        confined = _cut_depths(
            mesh, points[rows], normals[rows], gap[rows], offset[rows],
            np.isfinite(gap[rows]), d, flip,
        )
        # Cut depth is about each wall's own height, unless the slot is as narrow as the tool
        own = confined.copy()
        if max_cut_depth_mm is not None:
            wide = np.isfinite(gap[rows]) & ~tight[rows]
            ids = rows[wide]
            own[wide] = _cut_depths(
                mesh, points[ids], normals[ids], gap[ids], offset[ids],
                np.zeros(ids.size, dtype=bool), d, flip,
            )
        for values, best, axis in ((confined, slot_depth, slot_axis), (own, wall_depth, wall_axis)):
            better = values < best[rows]
            best[rows[better]] = values[better]
            axis[rows[better]] = d

    # A face some setup looks straight at is end-milled like a floor, not reached as a wall
    for d in directions:
        rows = np.flatnonzero(normals @ d > 0.99)
        if rows.size:
            hit, _, _ = batched_ray_first(
                mesh, points[rows] + normals[rows] * _SKIN_MM, np.tile(d, (rows.size, 1))
            )
            slot_depth[rows[~hit]] = np.inf
            wall_depth[rows[~hit]] = np.inf

    reachable = np.isfinite(slot_depth) & (slot_depth >= _MIN_DEPTH_MM)
    narrow = reachable & (gap < min_fit)
    ratio = np.zeros(n)
    deep_ratio = np.zeros(n, dtype=bool)
    if max_reach_ratio is not None:
        fits = reachable & np.isfinite(gap) & ~narrow
        ratio[fits] = slot_depth[fits] / gap[fits]
        deep_ratio = ratio > float(max_reach_ratio) * (1.0 + _LIMIT_TOL)
    too_deep = np.zeros(n, dtype=bool)
    if max_cut_depth_mm is not None:
        too_deep = np.isfinite(wall_depth) & (wall_depth > float(max_cut_depth_mm) * (1 + _LIMIT_TOL))

    # Drilled bores are not milled; testing only the failing points keeps the ray count low
    for mask, axis in ((narrow | deep_ratio, slot_axis), (too_deep, wall_axis)):
        rows = np.flatnonzero(mask)
        bore = rows[_in_round_hole(mesh, points[rows], normals[rows], gap[rows], axis[rows])]
        for flags in ((narrow, deep_ratio) if axis is slot_axis else (too_deep,)):
            flags[bore] = False

    defects: list[DefectRegion] = []

    faces, kept = _face_region(mesh, owners, narrow, sampled_faces)
    if faces.size:
        width = float(np.min(gap[kept]))
        defects.append(
            _region(
                mesh, "slot_too_narrow",
                f"Slot or pocket only {width:.2f} mm wide is narrower than the "
                f"{tool:.2f} mm tool diameter.",
                width, tool, "mm", faces,
            )
        )

    # Vertical corner fillets confine the tool to their own diameter
    ratio_owners, ratio_values, ratio_flags = owners, ratio, deep_ratio
    if max_reach_ratio is not None:
        for fillet in fillets:
            diameter = 2.0 * float(fillet.radius_mm)
            if abs(float(fillet.axis[2])) < 0.99 or diameter < max(min_fit, _MIN_GAP_MM):
                continue
            ids = np.asarray(fillet.face_indices, dtype=np.int64)
            ids = ids[np.abs(mesh.face_normals[ids, 2]) < _WALL_DOT]
            if ids.size == 0:
                continue
            f_points = np.asarray(mesh.triangles_center)[ids]
            f_normals = np.asarray(mesh.face_normals)[ids]
            f_offset = np.full(ids.size, diameter / 2.0)
            f_depth = np.full(ids.size, np.inf)
            for d in directions:
                if abs(d[2]) < 0.5:
                    continue
                f_depth = np.minimum(
                    f_depth,
                    _cut_depths(
                        mesh, f_points, f_normals, f_offset * 2.0, f_offset,
                        np.zeros(ids.size, dtype=bool), d,
                        any(np.allclose(other, -d) for other in directions),
                    ),
                )
            f_ratio = np.where(np.isfinite(f_depth) & (f_depth >= _MIN_DEPTH_MM), f_depth, 0.0)
            f_ratio = f_ratio / diameter
            ratio_owners = np.concatenate([ratio_owners, ids])
            ratio_values = np.concatenate([ratio_values, f_ratio])
            ratio_flags = np.concatenate(
                [ratio_flags, f_ratio > float(max_reach_ratio) * (1.0 + _LIMIT_TOL)]
            )
            sampled_faces = np.union1d(sampled_faces, ids)

    faces, kept = _face_region(mesh, ratio_owners, ratio_flags, sampled_faces)
    if faces.size:
        worst = float(np.max(ratio_values[kept]))
        defects.append(
            _region(
                mesh, "tool_reach_exceeded",
                f"Tool depth-to-diameter ratio reaches {worst:.1f}:1, above the "
                f"{max_reach_ratio:.1f}:1 limit.",
                worst, max_reach_ratio, ":1", faces,
            )
        )

    faces, kept = _face_region(mesh, owners, too_deep, sampled_faces)
    if faces.size:
        worst = float(np.max(wall_depth[kept]))
        defects.append(
            _region(
                mesh, "cut_depth_exceeded",
                f"Walls need a {worst:.1f} mm deep cut, beyond the "
                f"{max_cut_depth_mm:.1f} mm maximum flute / cut depth.",
                worst, max_cut_depth_mm, "mm", faces,
            )
        )

    return defects
