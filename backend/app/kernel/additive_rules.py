"""How printer settings change what an additive process can make."""

from __future__ import annotations

import math
from typing import Any, Optional

import numpy as np
import trimesh
from scipy import ndimage
from scipy.spatial import cKDTree

from backend.app.schemas import DefectRegion

# --- Print settings -----------------------------------------------------------------------------

DEFAULT_NOZZLE_MM = 0.4
LINES_PER_WALL = 2
REFERENCE_SHORE_A = 95.0
MAX_BEAD_STEP_RATIO = 0.5  # a layer may overhang the one below by half a line width
OVERHANG_FACTOR_RANGE = (0.5, 2.0)


def _youngs_modulus(shore_a: float) -> float:
    """Gent's relation between Shore A hardness and stiffness, up to a constant factor."""
    return (56.0 + 7.66 * shore_a) / (254.0 - 2.54 * shore_a)


def apply_print_settings(effective: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of `effective` with limits adjusted for the chosen printer settings."""
    out = dict(effective)
    nozzle = out.get("nozzle_diameter_mm")
    wall = out.get("min_wall_mm")

    shore = out.get("shore_hardness_a")
    if wall is not None and shore is not None:
        # Buckling load goes with E * t^3, so equal resistance needs t proportional to E^(-1/3)
        stiffness_ratio = _youngs_modulus(REFERENCE_SHORE_A) / _youngs_modulus(float(shore))
        wall = round(float(wall) * stiffness_ratio ** (1.0 / 3.0), 2)

    if wall is not None and nozzle is not None:
        line_wall = round(LINES_PER_WALL * float(nozzle), 2)
        sliders = {s.get("key") for s in out.get("customizable_sliders") or []}
        # Without its own wall slider, a preset of exactly two default lines is a nozzle rule
        follows_nozzle = "min_wall_mm" not in sliders and math.isclose(
            float(wall), LINES_PER_WALL * DEFAULT_NOZZLE_MM
        )
        wall = line_wall if follows_nozzle else max(float(wall), line_wall)
    if wall is not None:
        out["min_wall_mm"] = wall

    layer = out.get("layer_height_mm")
    overhang = out.get("max_overhang_deg")
    if nozzle is not None and layer is not None and overhang is not None:
        factor = float(np.clip(MAX_BEAD_STEP_RATIO * float(nozzle) / float(layer), *OVERHANG_FACTOR_RANGE))
        if not math.isclose(factor, 1.0):
            angle = math.degrees(math.atan(math.tan(math.radians(float(overhang))) * factor))
            out["max_overhang_deg"] = round(angle, 2)

    plate = out.get("build_plate_xy_mm")
    envelope = out.get("envelope_mm")
    if plate is not None and envelope is not None:
        out["envelope_mm"] = [plate, plate, envelope[2]]
    return out


# --- Trapped powder -----------------------------------------------------------------------------

MAX_VOXELS = 3_000_000
VOXELS_PER_HOLE = 10  # coarse pitch = hole diameter / this
MAX_PITCH_MM = 0.6
MIN_VOXELS_PER_HOLE_TO_JUDGE = 2.5  # coarser than this, an exit cannot be found reliably
FINE_VOXELS_PER_HOLE = 40
MIN_CAVITY_MM3 = 5.0
HOLE_TOLERANCE_MM = 0.2  # tessellation plus lattice error, so an exactly-at-limit hole passes
MAX_REFINED_NECKS = 6
MAX_CHORD_ANGLE_RAD = math.radians(40.0)
_CROSS = ndimage.generate_binary_structure(3, 1)


def _voxelize(tris: np.ndarray, origin: np.ndarray, shape: tuple[int, int, int], pitch: float) -> np.ndarray:
    """Solid voxels by signed crossing count along Z; overlapping bodies and inner shells work."""
    nx, ny, nz = shape
    # Columns are nudged off the lattice so they never run exactly along an edge or face
    x0 = origin[0] + pitch * (0.5 + 1.3e-4)
    y0 = origin[1] + pitch * (0.5 + 2.7e-4)
    z0 = origin[2] + pitch * (0.5 + 3.1e-4)

    lo = tris[:, :, :2].min(axis=1)
    hi = tris[:, :, :2].max(axis=1)
    i_lo = np.clip(np.ceil((lo[:, 0] - x0) / pitch), 0, nx).astype(np.int64)
    i_hi = np.clip(np.floor((hi[:, 0] - x0) / pitch) + 1, 0, nx).astype(np.int64)
    j_lo = np.clip(np.ceil((lo[:, 1] - y0) / pitch), 0, ny).astype(np.int64)
    j_hi = np.clip(np.floor((hi[:, 1] - y0) / pitch) + 1, 0, ny).astype(np.int64)
    ni = np.maximum(i_hi - i_lo, 0)
    nj = np.maximum(j_hi - j_lo, 0)
    counts = ni * nj
    keep = np.flatnonzero(counts)

    crossings = np.zeros(nx * ny * (nz + 1), dtype=np.int16)
    batch_of = np.cumsum(counts[keep]) // 1_000_000
    for batch in np.unique(batch_of):
        ids = keep[batch_of == batch]
        c = counts[ids]
        t = np.repeat(ids, c)
        local = np.arange(c.sum()) - np.repeat(np.cumsum(c) - c, c)
        i = i_lo[t] + local // nj[t]
        j = j_lo[t] + local % nj[t]
        a, b, d = tris[t, 0], tris[t, 1], tris[t, 2]
        e1, e2 = b - a, d - a
        det = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
        px = x0 + i * pitch - a[:, 0]
        py = y0 + j * pitch - a[:, 1]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = (px * e2[:, 1] - py * e2[:, 0]) / det
            v = (e1[:, 0] * py - e1[:, 1] * px) / det
            inside = (det != 0) & (u >= 0) & (v >= 0) & (u + v <= 1)
        z = a[inside, 2] + u[inside] * e1[inside, 2] + v[inside] * e2[inside, 2]
        k = np.clip(np.ceil((z - z0) / pitch), 0, nz).astype(np.int64)
        flat = (i[inside] * ny + j[inside]) * (nz + 1) + k
        # A face looking down (det < 0) is where the column enters the solid
        np.add.at(crossings, flat, np.where(det[inside] < 0, 1, -1).astype(np.int16))

    winding = crossings.reshape(nx, ny, nz + 1)
    np.cumsum(winding, axis=2, out=winding)
    return winding[:, :, :nz] > 0


def _split_to_size(
    tris: np.ndarray, size: float, lo: Optional[np.ndarray] = None, hi: Optional[np.ndarray] = None
) -> tuple[np.ndarray, np.ndarray]:
    """Halve longest edges until all are <= size, dropping pieces outside the box. Returns (tris, face ids)."""
    ids = np.arange(len(tris))
    done_t, done_i = [], []
    while len(tris):
        if lo is not None:
            near = np.all((tris.max(axis=1) >= lo) & (tris.min(axis=1) <= hi), axis=1)
            tris, ids = tris[near], ids[near]
        edges = np.linalg.norm(np.roll(tris, -1, axis=1) - tris, axis=2)
        longest = edges.argmax(axis=1) if len(tris) else np.zeros(0, dtype=int)
        big = edges.max(axis=1) > size if len(tris) else np.zeros(0, dtype=bool)
        done_t.append(tris[~big])
        done_i.append(ids[~big])
        tris, ids, longest = tris[big], ids[big], longest[big]
        rows = np.arange(len(tris))
        a = tris[rows, longest]
        b = tris[rows, (longest + 1) % 3]
        c = tris[rows, (longest + 2) % 3]
        mid = (a + b) / 2.0
        tris = np.concatenate([np.stack([a, mid, c], axis=1), np.stack([mid, b, c], axis=1)])
        ids = np.concatenate([ids, ids])
    return np.concatenate(done_t), np.concatenate(done_i)


def _chord_sag(mesh: trimesh.Trimesh) -> np.ndarray:
    """Per face, how far a flat facet of a hole wall sits inside the true curved surface."""
    sag = np.zeros(len(mesh.faces))
    angles = mesh.face_adjacency_angles
    curved = (angles > math.radians(0.5)) & (angles < MAX_CHORD_ANGLE_RAD) & ~mesh.face_adjacency_convex
    edges = mesh.vertices[mesh.face_adjacency_edges[curved]]
    length = np.maximum(np.linalg.norm(edges[:, 1] - edges[:, 0], axis=1), 1e-9)
    for side in (0, 1):
        face = mesh.face_adjacency[curved, side]
        chord = 2.0 * mesh.area_faces[face] / length
        np.maximum.at(sag, face, chord * angles[curved] / 8.0)
    return sag


def _connects(mask: np.ndarray, a: np.ndarray, b: np.ndarray) -> bool:
    labels, _ = ndimage.label(mask, structure=_CROSS)
    found = np.intersect1d(labels[a], labels[b])
    return bool(np.any(found > 0))


def _grow_sides(
    side: np.ndarray, wide: np.ndarray, clear: np.ndarray, extra_steps: int
) -> Optional[np.ndarray]:
    """Spread sides 1 and 2 through `wide` in place; returns the voxel where they first meet."""
    _, ny, nz = side.shape
    offsets = np.array([ny * nz, -ny * nz, nz, -nz, 1, -1])
    flat, open_, depth = side.reshape(-1), wide.reshape(-1), clear.reshape(-1)
    free = wide & (side == 0)
    fronts = {o: np.flatnonzero((side == o) & ndimage.binary_dilation(free, _CROSS)) for o in (1, 2)}
    meet: Optional[int] = None
    remaining = extra_steps
    while (len(fronts[1]) or len(fronts[2])) and remaining > 0:
        for owner in (1, 2):
            # The array is padded with assigned outside voxels, so neighbours never wrap round
            near = (fronts[owner][:, None] + offsets).ravel()
            near = near[(near >= 0) & (near < flat.size)]
            touching = near[flat[near] == 3 - owner]
            if meet is None and len(touching):
                meet = int(touching[np.argmax(depth[touching])])
            grown = np.unique(near[open_[near] & (flat[near] == 0)])
            flat[grown] = owner
            fronts[owner] = grown
        if meet is not None:
            remaining -= 1
    return None if meet is None else np.array(np.unravel_index(meet, side.shape))


def _widest_clearance(
    clearance: np.ndarray, seeds_in: tuple, seeds_out: tuple, top: float, resolution: float
) -> Optional[float]:
    """Largest threshold at which `clearance >= threshold` still joins the two seed sets."""
    lo, hi = 0.0, top
    if not _connects(clearance > 0, seeds_in, seeds_out):
        return None
    while hi - lo > resolution:
        mid = (lo + hi) / 2.0
        if _connects(clearance >= mid, seeds_in, seeds_out):
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def _refine_exit(
    mesh: trimesh.Trimesh,
    sag: np.ndarray,
    side: np.ndarray,
    coarse: np.ndarray,
    origin: np.ndarray,
    pitch: float,
    neck: np.ndarray,
    hole_mm: float,
    coarse_clear: float,
) -> Optional[float]:
    """Exit diameter from exact surface distances in a small box round the narrowest point."""
    fine = hole_mm / FINE_VOXELS_PER_HOLE
    half = max(hole_mm, 3.0 * pitch)
    n = int(round(2.0 * half / fine))
    centre = origin + (neck + 0.5) * pitch
    corner = centre - half
    air = ~_voxelize(mesh.triangles, corner, (n, n, n), fine)

    index = np.nonzero(air)
    points = corner + (np.column_stack(index) + 0.5) * fine
    cell = np.floor((points - origin) / pitch).astype(np.int64)
    cell = np.clip(cell, 0, np.array(side.shape) - 1)
    # Which side of the neck each fine voxel is on, judged away from the neck itself
    far = np.linalg.norm(points - centre, axis=1) > 0.6 * half
    owner = np.where(far, side[tuple(cell.T)], 0)
    seeds_in = tuple(axis[owner == 1] for axis in index)
    seeds_out = tuple(axis[owner == 2] for axis in index)
    if len(seeds_in[0]) == 0 or len(seeds_out[0]) == 0:
        return None

    # A quick voxel estimate locates the bottleneck; exact distances are only needed around it
    rough = ndimage.distance_transform_edt(air).astype(np.float32) * np.float32(fine) - np.float32(fine / 2)
    top = coarse_clear + 1.5 * pitch
    guess = _widest_clearance(rough, seeds_in, seeds_out, top, fine)
    if guess is None:
        return None
    values = rough[index]
    band = np.abs(values - guess) <= 4.0 * fine
    limit = guess + 6.0 * fine
    dist = np.where(values > guess, limit, 0.0)

    size = max(2.0 * fine, guess / 8.0)
    pieces, face_ids = _split_to_size(mesh.triangles, size, centre - half - limit, centre + half + limit)
    if len(pieces) == 0:
        return None
    found_dist, nearest = cKDTree(pieces.mean(axis=1)).query(points[band], distance_upper_bound=limit)
    found = nearest < len(pieces)
    found_dist[found] += sag[face_ids[nearest[found]]]
    found_dist[~found] = limit
    dist[band] = found_dist
    clearance = np.zeros(air.shape, dtype=np.float32)
    clearance[index] = dist

    exact = _widest_clearance(clearance, seeds_in, seeds_out, limit, fine / 8.0)
    # Voxel centres miss the true axis of a hole by about a quarter of a voxel on average
    return None if exact is None else 2.0 * exact + fine / 2.0


def _faces_touching(mesh: trimesh.Trimesh, region: np.ndarray, origin: np.ndarray, pitch: float) -> np.ndarray:
    """Faces whose air side lies in `region`, sampling large triangles all over."""
    pieces, face_ids = _split_to_size(mesh.triangles, 3.0 * pitch)
    points = pieces.mean(axis=1) + mesh.face_normals[face_ids] * pitch
    cell = np.floor((points - origin) / pitch).astype(np.int64)
    cell = np.clip(cell, 0, np.array(region.shape) - 1)
    inside = region[tuple(cell.T)]
    total = np.bincount(face_ids, minlength=len(mesh.faces))
    hit = np.bincount(face_ids, weights=inside, minlength=len(mesh.faces))
    return np.flatnonzero(hit > 0.3 * np.maximum(total, 1))


def _defect(
    mesh: trimesh.Trimesh,
    region: np.ndarray,
    origin: np.ndarray,
    pitch: float,
    centre_mask: np.ndarray,
    **fields: Any,
) -> DefectRegion:
    centre = origin + (np.array(ndimage.center_of_mass(centre_mask)) + 0.5) * pitch
    return DefectRegion(
        defect_type="trapped_powder",
        unit="mm",
        face_indices=_faces_touching(mesh, region, origin, pitch).tolist(),
        centroid_mm=[round(float(v), 3) for v in centre],
        **fields,
    )


def check_trapped_powder(mesh: trimesh.Trimesh, min_escape_hole_mm: float) -> list[DefectRegion]:
    """Find cavities whose powder cannot leave through a hole of the required diameter."""
    if not mesh.is_watertight or mesh.is_convex and mesh.body_count == 1:
        return []

    hole = float(min_escape_hole_mm)
    radius = hole / 2.0
    pitch = min(hole / VOXELS_PER_HOLE, MAX_PITCH_MM)
    while True:
        pad = radius + 3.0 * pitch
        shape = tuple(int(v) for v in np.ceil((mesh.extents + 2.0 * pad) / pitch))
        if math.prod(shape) <= MAX_VOXELS:
            break
        pitch *= max(1.02, (math.prod(shape) / MAX_VOXELS) ** (1.0 / 3.0))
    origin = mesh.bounds[0] - pad
    air = ~_voxelize(mesh.triangles, origin, shape, pitch)

    defects: list[DefectRegion] = []
    labels, count = ndimage.label(air, structure=_CROSS)
    outside = labels[0, 0, 0]
    sizes = np.bincount(labels.ravel())
    sealed_ids = [
        i for i in range(1, count + 1) if i != outside and sizes[i] * pitch**3 >= MIN_CAVITY_MM3
    ]

    sealed = np.zeros(shape, dtype=bool)
    if sealed_ids:
        shells = trimesh.graph.connected_component_labels(mesh.face_adjacency, node_count=len(mesh.faces))
        tri = mesh.triangles
        volumes = np.bincount(shells, weights=np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])))
        for i in sealed_ids:
            cavity = labels == i
            faces = _faces_touching(mesh, ndimage.binary_dilation(cavity, _CROSS), origin, pitch)
            # A cavity walled only by one outer shell has an opening finer than the voxels
            owners = shells[faces]
            if (volumes[owners] < 0).any() or len(np.unique(owners)) > 1:
                sealed |= cavity
    if sealed.any():
        defects.append(
            _defect(
                mesh,
                ndimage.binary_dilation(sealed, _CROSS, iterations=2),
                origin,
                pitch,
                sealed,
                id="sealed_cavity",
                severity="critical",
                summary="Sealed internal cavity: unsintered powder has no way out.",
                measured_value=0.0,
                threshold_value=round(hole, 2),
            )
        )

    if hole / pitch < MIN_VOXELS_PER_HOLE_TO_JUDGE:
        return defects

    clear = ndimage.distance_transform_edt(air).astype(np.float32) * np.float32(pitch)
    top = radius + pitch
    chambers, n_chambers = ndimage.label((clear >= top) & ~sealed, structure=_CROSS)
    if n_chambers == 0:
        return defects
    boxes = ndimage.find_objects(chambers)

    cache: dict[float, np.ndarray] = {}

    def regions_at(threshold: float) -> np.ndarray:
        if threshold not in cache:
            cache[threshold] = ndimage.label(clear >= threshold, structure=_CROSS)[0]
        return cache[threshold]

    at_top = regions_at(top)
    step = pitch / 4.0
    trapped: list[tuple[int, int, tuple[int, ...], int]] = []  # (size, chamber, seed, widest level)
    for number, box in enumerate(boxes, start=1):
        local = np.argwhere(chambers[box] == number)
        seed = tuple(int(v) for v in local[0] + [s.start for s in box])
        if at_top[seed] == at_top[0, 0, 0]:
            continue
        lo, hi = 0, int(math.ceil(top / step))
        while hi - lo > 1:
            mid = (lo + hi) // 2
            grid = regions_at(mid * step)
            if grid[seed] == grid[0, 0, 0]:
                lo = mid
            else:
                hi = mid
        # Level 0 means not even bare air connects: an opening finer than the voxels
        if 2.0 * (lo * step - pitch / 2.0) < hole + pitch:
            trapped.append((len(local), number, seed, lo))
    if not trapped:
        return defects

    sag = _chord_sag(mesh)
    bad_chambers: list[int] = []
    measured: list[float] = []
    refined: dict[int, Optional[float]] = {}
    for _, number, seed, level in sorted(trapped, reverse=True):
        if level == 0:
            bad_chambers.append(number)
            measured.append(pitch)
            continue
        narrow = regions_at((level + 1) * step)
        wide = clear >= level * step
        # Grow the chamber side (1) and the outside (2) through the neck until they meet
        side = np.zeros(shape, dtype=np.int8)
        side[narrow == narrow[seed]] = 1
        side[narrow == narrow[0, 0, 0]] = 2
        key = level  # equally wide exits need measuring only once
        if key not in refined:
            if len(refined) >= MAX_REFINED_NECKS:
                continue
            meet = _grow_sides(side, wide, clear, int(math.ceil(hole / pitch)))
            if meet is None:
                continue
            coarse_clear = level * step - pitch / 2.0
            exit_mm = _refine_exit(mesh, sag, side, clear, origin, pitch, meet, hole, coarse_clear)
            if exit_mm is None and 2.0 * coarse_clear < hole - pitch:
                exit_mm = max(2.0 * coarse_clear, 0.0)
            refined[key] = exit_mm
        exit_mm = refined[key]
        if exit_mm is not None and exit_mm < hole - HOLE_TOLERANCE_MM:
            bad_chambers.append(number)
            measured.append(exit_mm)

    if bad_chambers:
        core = np.isin(chambers, bad_chambers)
        swept = (ndimage.distance_transform_edt(~core) * pitch <= top + pitch) & air
        worst = round(min(measured), 2)
        defects.append(
            _defect(
                mesh,
                swept,
                origin,
                pitch,
                core,
                id="escape_hole_too_small",
                severity="warning",
                summary=(
                    f"Internal chamber drains only through about {worst:.1f} mm; "
                    f"powder removal needs at least {hole:.1f} mm."
                ),
                measured_value=worst,
                threshold_value=round(hole, 2),
            )
        )
    return defects
