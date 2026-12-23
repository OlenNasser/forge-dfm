"""Internal fillet and corner checks for CNC tools and casting moulds.

A tessellated cylinder is a run of flat strips whose shared edges are parallel. For a strip of
width w whose normal turns by angle a, the radius is w / (2 sin(a/2)). Only cylindrical fillets
are recognised: rounds that sweep along a curve (tori) and corner spheres are ignored.

A 90-degree corner drawn with one flat is indistinguishable from a 45-degree chamfer, so a lone
strip only counts as a fillet when its edges bend by no more than MAX_LONE_BEND_DEG each.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import trimesh
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from backend.app.kernel.checks import _weighted_centroid, check_sharp_internal_corners
from backend.app.schemas import DefectRegion

_CACHE_KEY = "_forge_internal_fillets"

COPLANAR_DEG = 0.2
MAX_LINK_DEG = 60.0
MAX_LONE_BEND_DEG = 32.5
MAX_ARC_DEG = 125.0  # beyond this it is a slot end or a hole, not a corner fillet
RADIUS_TOLERANCE = 0.03
MIN_TOTAL_LENGTH_MM = 6.0
# Smaller than this is tessellation debris, not a modelled round
MIN_RADIUS_MM = 0.1
MIN_STRIP_LENGTH_MM = 0.25


@dataclass(frozen=True)
class InternalFillet:
    """One concave rounded edge: its radius, unit axis direction and mesh faces."""

    radius_mm: float
    axis: np.ndarray
    face_indices: np.ndarray


def _labels(n: int, pairs: np.ndarray) -> np.ndarray:
    """Connected-component label for each of `n` nodes joined by `pairs`."""
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    # int64 because labels are multiplied together to key pairs
    return connected_components(graph, directed=False)[1].astype(np.int64)


class _Topology:
    """Per-adjacency quantities shared by the fillet and sharp-edge detectors."""

    def __init__(self, mesh: trimesh.Trimesh):
        self.vertices = np.asarray(mesh.vertices, dtype=np.float64)
        self.faces = np.asarray(mesh.faces, dtype=np.int64)
        self.normals = np.asarray(mesh.face_normals, dtype=np.float64)
        self.areas = np.asarray(mesh.area_faces, dtype=np.float64)
        self.adj = np.asarray(mesh.face_adjacency, dtype=np.int64).reshape(-1, 2)
        self.edges = np.asarray(mesh.face_adjacency_edges, dtype=np.int64).reshape(-1, 2)
        self.angles = np.degrees(np.asarray(mesh.face_adjacency_angles, dtype=np.float64))
        f1, f2 = self.adj[:, 0], self.adj[:, 1]
        origin = self.vertices[self.edges[:, 0]]
        opp1 = self.faces[f1].sum(axis=1) - self.edges.sum(axis=1)
        opp2 = self.faces[f2].sum(axis=1) - self.edges.sum(axis=1)
        # Positive when the neighbour rises above a face's plane, i.e. the edge is concave
        self.rise1 = np.einsum("ij,ij->i", self.vertices[opp2] - origin, self.normals[f1])
        self.rise2 = np.einsum("ij,ij->i", self.vertices[opp1] - origin, self.normals[f2])
        self.concave = (self.rise1 > 1e-6) & (self.rise2 > 1e-6)
        self.vectors = self.vertices[self.edges[:, 1]] - origin
        self.lengths = np.linalg.norm(self.vectors, axis=1)


# (radius, vertex pair giving the axis, face indices, length along the axis)
_Record = tuple[float, tuple[int, int], np.ndarray, float]


def _detect_fillets(mesh: trimesh.Trimesh) -> list[_Record]:
    if len(mesh.faces) == 0:
        return []
    t = _Topology(mesh)
    if len(t.adj) == 0:
        return []
    n_faces = len(t.faces)
    strip = _labels(n_faces, t.adj[t.angles < COPLANAR_DEG])
    n_strips = int(strip.max()) + 1
    s1, s2 = strip[t.adj[:, 0]], strip[t.adj[:, 1]]

    # Links: all concave edge segments shared by one pair of strips
    rows = np.flatnonzero(
        t.concave & (s1 != s2) & (t.angles >= 1.0) & (t.angles <= MAX_LINK_DEG) & (t.lengths > 1e-6)
    )
    if rows.size == 0:
        return []
    keys = np.minimum(s1[rows], s2[rows]) * n_strips + np.maximum(s1[rows], s2[rows])
    # Longest segment first within each link, so it defines the direction
    order = np.lexsort((-t.lengths[rows], keys))
    rows, keys = rows[order], keys[order]
    first = np.flatnonzero(np.r_[True, keys[1:] != keys[:-1]])
    n_links = first.size
    link_of_row = np.repeat(np.arange(n_links), np.diff(np.r_[first, rows.size]))
    link_strips = np.column_stack([keys[first] // n_strips, keys[first] % n_strips])
    direction = t.vectors[rows[first]] / t.lengths[rows[first], None]
    point = t.vertices[t.edges[rows[first], 0]]
    bend = np.maximum.reduceat(t.angles[rows], first)
    ends = t.vertices[t.edges[rows]]
    along = np.einsum("ijk,ik->ij", ends, direction[link_of_row])
    low = np.minimum.reduceat(along.min(axis=1), first)
    high = np.maximum.reduceat(along.max(axis=1), first)

    # Every pair of links on the same strip. A lone triangle cannot hold two disjoint edges.
    strip_faces = np.bincount(strip, minlength=n_strips)
    strip_area = np.bincount(strip, weights=t.areas, minlength=n_strips)
    inc_strip = link_strips.T.ravel()
    inc_link = np.tile(np.arange(n_links), 2)
    keep = strip_faces[inc_strip] >= 2
    inc_strip, inc_link = inc_strip[keep], inc_link[keep]
    order = np.lexsort((low[inc_link] - high[inc_link], inc_strip))
    inc_strip, inc_link = inc_strip[order], inc_link[order]
    pairs = []
    for k in range(1, 8):
        same = np.flatnonzero(inc_strip[k:] == inc_strip[:-k])
        pairs.append(np.column_stack([inc_strip[same], inc_link[same], inc_link[same + k]]))
    pairs = np.concatenate(pairs)
    if len(pairs) == 0:
        return []
    ps, pa, pb = pairs.T

    dots = np.einsum("ij,ij->i", direction[pa], direction[pb])
    offset = point[pb] - point[pa]
    offset -= np.einsum("ij,ij->i", offset, direction[pa])[:, None] * direction[pa]
    width = np.linalg.norm(offset, axis=1)
    b_low = np.where(dots >= 0, low[pb], -high[pb])
    b_high = np.where(dots >= 0, high[pb], -low[pb])
    overlap = np.minimum(high[pa], b_high) - np.maximum(low[pa], b_low)
    shortest = np.minimum(high[pa] - low[pa], high[pb] - low[pb])
    # The end points of the two longest segments must differ: edges meeting at a vertex are
    # two sides of a sliver, not opposite sides of a strip
    ea, eb = t.edges[rows[first[pa]]], t.edges[rows[first[pb]]]
    disjoint = ~(ea[:, :, None] == eb[:, None, :]).any(axis=(1, 2))
    good = (
        (np.abs(dots) > 0.98)
        & disjoint
        & (width > 1e-3)
        & (overlap >= 0.5 * shortest)
        & (strip_area[ps] >= 0.6 * overlap * width)
    )
    if not good.any():
        return []
    ps, pa, pb, width, overlap = ps[good], pa[good], pb[good], width[good], overlap[good]
    order = np.lexsort((-overlap, ps))
    best = order[np.r_[True, ps[order][1:] != ps[order][:-1]]]
    cs, ca, cb, w = ps[best], pa[best], pb[best], width[best]

    n = cs.size
    index = np.full(n_strips, -1)
    index[cs] = np.arange(n)
    sides = np.column_stack([ca, cb])
    angle = bend[sides]
    other = link_strips[sides].sum(axis=2) - cs[:, None]
    nb = index[other]  # candidate index of the strip across each side, -1 if none
    linked = (nb >= 0) & ((sides == ca[nb]) | (sides == cb[nb]))
    equal = angle.max(axis=1) < 1.5 * angle.min(axis=1)

    # A wall between two fillets also has two parallel concave edges. It gives itself away by
    # bending half as much as the arc next to it, or by being far wider than a like neighbour.
    far = np.where(ca[nb] == sides, angle[nb, 1], angle[nb, 0])
    wall = equal & np.any(
        linked & ((far >= 1.6 * angle) | (equal[nb] & (w[nb] < 0.5 * w[:, None]))), axis=1
    )

    # A cylinder is straight along its axis. Bends across both ends of a short strip mean the
    # surface curves both ways (sphere, torus, freeform).
    axis = direction[ca]
    crossing_rows = np.flatnonzero((t.angles >= 1.0) & (t.angles <= 45.0) & (s1 != s2))
    who = np.concatenate([index[s1[crossing_rows]], index[s2[crossing_rows]]])
    seg = np.tile(crossing_rows, 2)[who >= 0]
    who = who[who >= 0]
    across = np.abs(np.einsum("ij,ij->i", t.vectors[seg], axis[who])) < 0.7 * t.lengths[seg]
    who, seg = who[across], seg[across]
    mid = t.vertices[t.edges[seg]].mean(axis=1)
    pos = np.einsum("ij,ij->i", mid, axis[who])
    length = high[ca] - low[ca]
    at_low = np.zeros(n, dtype=bool)
    at_high = np.zeros(n, dtype=bool)
    at_low[who[pos < low[ca][who] + 0.25 * length[who]]] = True
    at_high[who[pos > high[ca][who] - 0.25 * length[who]]] = True
    arc = ~wall & ~(at_low & at_high & (length < 4.0 * w))

    joined = linked & arc[:, None] & arc[nb]
    # Lone strip between tangent walls: w = 2R sin((a1 + a2) / 2)
    radius = w / (2.0 * np.sin(np.radians(angle.sum(axis=1)) / 2.0))
    # Otherwise the circle through three consecutive profile points, which stays exact when
    # the tessellator spaces them unevenly (trimmed and mitred fillets)
    w2 = w[nb]
    chord = np.sqrt(w[:, None] ** 2 + w2**2 + 2.0 * w[:, None] * w2 * np.cos(np.radians(angle)))
    local = np.where(joined, chord / (2.0 * np.sin(np.radians(angle))), np.nan)
    chained = joined.any(axis=1)
    radius[chained] = np.nanmean(local[chained], axis=1)
    i, side = np.nonzero(joined)
    j = nb[i, side]
    similar = np.abs(radius[i] - radius[j]) <= 0.2 * np.minimum(radius[i], radius[j])
    group = _labels(n, np.column_stack([i[similar], j[similar]]))

    size = np.bincount(group)
    inside = linked & arc[nb] & (group[nb] == group[:, None])
    step = np.zeros(size.size)
    np.maximum.at(step, group, np.where(inside, angle, 0.0).max(axis=1))
    # Each inner link is seen from both of its strips
    total_turn = np.bincount(group, weights=np.where(inside, angle / 2.0, angle).sum(axis=1))
    # Where the arc meets a tangent wall the chord bends by only half a step
    tangent = (~inside) & (angle <= 0.75 * step[group][:, None])
    abrupt = (~inside) & ~tangent
    n_tangent = np.bincount(group, weights=tangent.sum(axis=1), minlength=size.size)
    n_abrupt = np.bincount(group, weights=abrupt.sum(axis=1), minlength=size.size)
    lone_ok = np.bincount(
        group, weights=equal & (angle.max(axis=1) <= MAX_LONE_BEND_DEG), minlength=size.size
    )
    valid = (total_turn <= MAX_ARC_DEG) & np.where(
        size == 1,
        lone_ok == 1,
        (n_abrupt == 0) | ((size >= 3) & (n_tangent >= 1)),
    )

    face_order = np.argsort(strip, kind="stable")
    face_start = np.r_[0, np.cumsum(strip_faces)]
    member_order = np.argsort(group, kind="stable")
    member_start = np.r_[0, np.cumsum(size)]
    records: list[_Record] = []
    for g in np.flatnonzero(valid):
        members = member_order[member_start[g] : member_start[g + 1]]
        members = members[arc[members]]
        if members.size == 0:
            continue
        faces = np.concatenate(
            [face_order[face_start[s] : face_start[s + 1]] for s in cs[members]]
        )
        longest = members[np.argmax(length[members])]
        a, b = t.edges[rows[first[ca[longest]]]]
        fillet_radius = float(np.median(radius[members]))
        if fillet_radius < MIN_RADIUS_MM or length[longest] < MIN_STRIP_LENGTH_MM:
            continue
        records.append(
            (
                fillet_radius,
                (int(a), int(b)),
                np.sort(faces),
                float(length[longest]),
            )
        )
    return records


def _fingerprint(mesh: trimesh.Trimesh) -> np.ndarray:
    """Rigid-motion invariant summary that changes if the geometry is edited or scaled."""
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    pick = np.linspace(0, len(vertices) - 1, 64).astype(np.int64)
    spans = np.linalg.norm(vertices[pick] - vertices[pick[::-1]], axis=1)
    return np.r_[len(vertices), len(mesh.faces), float(mesh.area), spans]


def _cached_records(mesh: trimesh.Trimesh) -> list[_Record]:
    if len(mesh.vertices) == 0:
        return []
    fingerprint = _fingerprint(mesh)
    cached = mesh.metadata.get(_CACHE_KEY)
    if cached is not None and np.allclose(cached[0], fingerprint, rtol=1e-6, atol=1e-5):
        return cached[1]
    records = _detect_fillets(mesh)
    mesh.metadata[_CACHE_KEY] = (fingerprint, records)
    return records


def _axis_of(mesh: trimesh.Trimesh, pair: tuple[int, int]) -> np.ndarray:
    vector = np.asarray(mesh.vertices[pair[1]] - mesh.vertices[pair[0]], dtype=np.float64)
    return vector / np.linalg.norm(vector)


def find_internal_fillets(mesh: trimesh.Trimesh) -> list[InternalFillet]:
    """Find concave cylindrical fillets, leaving out holes and slot ends."""
    return [
        InternalFillet(radius, _axis_of(mesh, pair), faces)
        for radius, pair, faces, _ in _cached_records(mesh)
    ]


def _sharp_edges(mesh: trimesh.Trimesh, records: list[_Record]) -> Optional[tuple]:
    """Sharp concave edges in any direction: (chain count, total length, face indices)."""
    t = _Topology(mesh)
    if len(t.adj) == 0:
        return None
    f1, f2 = t.adj[:, 0], t.adj[:, 1]
    cand = t.concave & (t.angles >= 44.5) & (t.angles <= 135.0)
    # A coarsely drawn fillet bends by up to 45 degrees between its own flats
    rounded = np.zeros(len(t.faces), dtype=bool)
    for record in records:
        rounded[record[2]] = True
    cand &= ~((rounded[f1] | rounded[f2]) & (t.angles < 50.0))
    rows = np.flatnonzero(cand)
    if rows.size == 0:
        return None

    # Judge size and depth on whole smooth surfaces so slivers and fine facets do not hide an edge
    patch = _labels(len(t.faces), t.adj[t.angles < 30.0])
    area = np.bincount(patch, weights=t.areas)
    rows = rows[(area[patch[f1[rows]]] >= 1.0) & (area[patch[f2[rows]]] >= 1.0)]
    # An edge is deep enough when either face rises 0.35 mm on its own. Only the leftovers need
    # the slower look across the whole neighbouring surface.
    face_order = np.argsort(patch, kind="stable")
    face_start = np.r_[0, np.cumsum(np.bincount(patch))]
    origin = t.vertices[t.edges[rows, 0]]
    deep = []
    for own, other, rise in ((f1, f2, t.rise1), (f2, f1, t.rise2)):
        ok = rise[rows] >= 0.35
        rest = np.flatnonzero(~ok)
        for patch_id in np.unique(patch[other[rows[rest]]]):
            here = rest[patch[other[rows[rest]]] == patch_id]
            ids = face_order[face_start[patch_id] : face_start[patch_id + 1]]
            points = t.vertices[np.unique(t.faces[ids])]
            normals, which = np.unique(
                np.round(t.normals[own[rows[here]]], 2), axis=0, return_inverse=True
            )
            reach = np.concatenate(
                [(points @ normals[i : i + 64].T).max(axis=0) for i in range(0, len(normals), 64)]
            )
            level = np.einsum("ij,ij->i", origin[here], t.normals[own[rows[here]]])
            ok[here] = reach[which.ravel()] - level >= 0.35
        deep.append(ok)
    rows = rows[deep[0] & deep[1]]
    if rows.size == 0:
        return None

    # Curved edges arrive as many short segments, so the length floor applies to whole chains
    chain = _labels(len(t.vertices), t.edges[rows])[t.edges[rows, 0]]
    chain_length = np.bincount(chain, weights=t.lengths[rows])
    rows = rows[chain_length[chain] >= 1.5]
    total = float(t.lengths[rows].sum())
    if total < MIN_TOTAL_LENGTH_MM:
        return None
    chains = np.unique(_labels(len(t.vertices), t.edges[rows])[t.edges[rows, 0]]).size
    return chains, total, np.unique(t.adj[rows])


def _region_count(mesh: trimesh.Trimesh, records: list[_Record]) -> int:
    """Number of separate surfaces, so a round sweeping along a curve counts once."""
    mask = np.zeros(len(mesh.faces), dtype=bool)
    for record in records:
        mask[record[2]] = True
    adj = np.asarray(mesh.face_adjacency).reshape(-1, 2)
    labels = _labels(len(mesh.faces), adj[mask[adj[:, 0]] & mask[adj[:, 1]]])
    return int(np.unique(labels[mask]).size)


def check_internal_corners(
    mesh: trimesh.Trimesh, min_radius_mm: float, vertical_only: bool
) -> Optional[DefectRegion]:
    """Flag internal corners that are sharp or rounded with less than `min_radius_mm`."""
    records = _cached_records(mesh)
    small = [
        r
        for r in records
        if r[0] < min_radius_mm * (1.0 - RADIUS_TOLERANCE)
        and (not vertical_only or abs(_axis_of(mesh, r[1])[2]) >= 0.85)
    ]
    if sum(r[3] for r in small) < MIN_TOTAL_LENGTH_MM:
        small = []
    required = round(float(min_radius_mm), 2)

    if vertical_only:
        existing = check_sharp_internal_corners(mesh, min_radius_mm)
        if not small:
            return existing
        sharp_faces = [] if existing is None else existing.face_indices
        sharp_text = "" if existing is None else existing.summary.split(" — ")[0] + "; also "
    else:
        sharp = _sharp_edges(mesh, records)
        if sharp is None and not small:
            return None
        sharp_faces = [] if sharp is None else sharp[2]
        sharp_text = (
            ""
            if sharp is None
            else f"{sharp[0]} sharp internal edge(s) (0 mm radius, {sharp[1]:.1f} mm total length)"
            + ("; also " if small else "")
        )
        existing = sharp

    faces = np.unique(
        np.concatenate([np.asarray(sharp_faces, dtype=np.int64), *[r[2] for r in small]])
    )
    smallest = round(min(r[0] for r in small), 2) if small else 0.0
    fillet_text = (
        f"{_region_count(mesh, small)} internal fillet(s) below the required radius (smallest R{smallest} mm)"
        if small
        else ""
    )
    remedy = (
        f"use >= R{required} mm fillets or a smaller endmill."
        if vertical_only
        else f"add >= R{required} mm fillets so metal flows freely and to avoid hot tears and "
        "stress concentration."
    )
    return DefectRegion(
        id="sharp_internal_corners",
        defect_type="sharp_internal_corner",
        severity="warning",
        summary=f"{sharp_text}{fillet_text} — {remedy}",
        measured_value=0.0 if existing is not None else smallest,
        threshold_value=required,
        unit="mm",
        face_indices=faces.tolist(),
        centroid_mm=_weighted_centroid(mesh, faces),
    )
