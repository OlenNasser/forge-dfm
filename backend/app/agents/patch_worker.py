"""Applies validated patch operations to a STEP file in an isolated subprocess.

Run by patch_runner as `python -I patch_worker.py job.json`. Operations are plain data looked up in
OPS; nothing from the model is ever evaluated as code. Standalone on purpose: no app imports.
"""

import json
import math
import sys

import cadquery as cq
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
from OCP.BRepLProp import BRepLProp_SLProps
from OCP.GeomAbs import GeomAbs_Line
from OCP.gp import gp_Pnt, gp_Trsf, gp_Vec
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_REVERSED
from OCP.TopExp import TopExp
from OCP.TopoDS import TopoDS
from OCP.TopTools import TopTools_IndexedDataMapOfShapeListOfShape

MAX_EDGES = 40


def _face_normal_at_point(face_shape, pnt):
    surf = BRepAdaptor_Surface(TopoDS.Face_s(face_shape))
    u_mid = 0.5 * (surf.FirstUParameter() + surf.LastUParameter())
    v_mid = 0.5 * (surf.FirstVParameter() + surf.LastVParameter())
    props = BRepLProp_SLProps(surf, u_mid, v_mid, 1, 1e-6)
    if not props.IsNormalDefined():
        return None
    n = props.Normal()
    vx, vy, vz = float(n.X()), float(n.Y()), float(n.Z())
    if face_shape.Orientation() == TopAbs_REVERSED:
        vx, vy, vz = -vx, -vy, -vz
    mag = math.sqrt(vx * vx + vy * vy + vz * vz)
    if mag < 1e-9:
        return None
    return (vx / mag, vy / mag, vz / mag)


def _edge_midpoint(edge_shape):
    curve = BRepAdaptor_Curve(TopoDS.Edge_s(edge_shape))
    t_mid = 0.5 * (curve.FirstParameter() + curve.LastParameter())
    p = curve.Value(t_mid)
    return (float(p.X()), float(p.Y()), float(p.Z()))


def _fillet_single_solid(solid, rad, max_edges=40):
    edge_face_map = TopTools_IndexedDataMapOfShapeListOfShape()
    TopExp.MapShapesAndAncestors_s(solid.wrapped, TopAbs_EDGE, TopAbs_FACE, edge_face_map)

    candidate_edges = []
    candidate_midpoints = []

    for idx in range(1, edge_face_map.Extent() + 1):
        edge_shape = TopoDS.Edge_s(edge_face_map.FindKey(idx))
        if BRep_Tool.Degenerated_s(edge_shape):
            continue
        adj_list = edge_face_map.FindFromIndex(idx)
        unique_faces = []
        for f_item in adj_list:
            if not any(f_item.IsSame(existing) for existing in unique_faces):
                unique_faces.append(f_item)
        # Skip seam edges and non-manifold edges
        if len(unique_faces) != 2:
            continue

        curve = BRepAdaptor_Curve(edge_shape)
        if curve.GetType() != GeomAbs_Line:
            continue
        t_mid = 0.5 * (curve.FirstParameter() + curve.LastParameter())
        pnt = gp_Pnt()
        tan = gp_Vec()
        curve.D1(t_mid, pnt, tan)
        tan_mag = float(tan.Magnitude())
        if tan_mag < 1e-9:
            continue
        tz = abs(float(tan.Z()) / tan_mag)
        if tz <= 0.85:
            continue

        f1, f2 = unique_faces[0], unique_faces[1]
        n1 = _face_normal_at_point(f1, pnt)
        n2 = _face_normal_at_point(f2, pnt)
        if n1 is None or n2 is None:
            continue

        # Check sharp corner angle (exclude smooth tangent edges)
        dot_n = n1[0] * n2[0] + n1[1] * n2[1] + n1[2] * n2[2]
        if dot_n > 0.55 or dot_n < -0.95:
            continue

        # Concavity test: vector from f1 center to f2 center points along n1
        c1 = cq.Face(TopoDS.Face_s(f1)).Center()
        c2 = cq.Face(TopoDS.Face_s(f2)).Center()
        dx, dy, dz = float(c2.x - c1.x), float(c2.y - c1.y), float(c2.z - c1.z)
        if (dx * n1[0] + dy * n1[1] + dz * n1[2]) <= 1e-4:
            continue

        candidate_edges.append(cq.Edge(edge_shape))
        candidate_midpoints.append((float(pnt.X()), float(pnt.Y()), float(pnt.Z())))
        if len(candidate_edges) >= int(max_edges):
            break

    if not candidate_edges:
        return solid, 0

    # 1. Try fast batch fillet first
    try:
        patched = solid.fillet(rad, candidate_edges)
        if patched.Volume() > 0:
            return patched, len(candidate_edges)
    except Exception:
        pass

    # 2. Fallback: iterative edge-by-edge fillet matched by stored midpoint (< 0.1 mm)
    cur_solid = solid
    filleted_count = 0
    for mp in candidate_midpoints:
        matched = None
        best_d = 0.1
        for e in cur_solid.Edges():
            try:
                emp = _edge_midpoint(e.wrapped)
                d = math.sqrt((emp[0] - mp[0]) ** 2 + (emp[1] - mp[1]) ** 2 + (emp[2] - mp[2]) ** 2)
                if d < best_d:
                    best_d = d
                    matched = e
            except Exception:
                continue
        if matched is None:
            continue
        for attempt_r in (rad, rad * 0.65):
            try:
                cand = cur_solid.fillet(attempt_r, [matched])
                if cand.Volume() > 0:
                    cur_solid = cand
                    filleted_count += 1
                    break
            except Exception:
                continue

    return cur_solid, filleted_count


def fillet_internal_corners(solids, radius_mm):
    """Fillet concave vertical edges across every solid; returns (solids, edges_filleted)."""
    patched = []
    total = 0
    for solid in solids:
        if total >= MAX_EDGES:
            patched.append(solid)
            continue
        try:
            new_solid, count = _fillet_single_solid(solid, radius_mm, max_edges=MAX_EDGES - total)
        except Exception:
            new_solid, count = solid, 0
        patched.extend(new_solid.Solids())
        total += count
    return patched, total


OPS = {"fillet_internal_corners": fillet_internal_corners}


def _transform(solids, matrix):
    trsf = gp_Trsf()
    trsf.SetValues(*(float(v) for row in matrix[:3] for v in row))
    return [
        cq.Shape.cast(BRepBuilderAPI_Transform(s.wrapped, trsf, True).Shape()) for s in solids
    ]


def _bbox_dims(solids):
    bb = cq.Compound.makeCompound(solids).BoundingBox()
    return float(bb.xlen), float(bb.ylen), float(bb.zlen)


def _volume(solids):
    return float(sum(abs(s.Volume()) for s in solids))


def _check_geometry(before, after):
    """Reject patches that change the body count, volume or envelope too much."""
    if len(after) != len(before):
        raise RuntimeError(f"Solid count mismatch: expected {len(before)}, got {len(after)}.")
    if not all(s.isValid() for s in after):
        raise RuntimeError("Patched geometry is not a valid solid.")

    old_vol, new_vol = _volume(before), _volume(after)
    if old_vol <= 1e-6 or new_vol <= 0.0:
        raise RuntimeError("Invalid solid volume.")
    ratio = new_vol / old_vol
    if not (0.90 <= ratio <= 1.10):
        raise RuntimeError(f"Patched volume ratio {ratio:.4f} outside [0.90, 1.10].")

    for axis_name, o_dim, n_dim in zip("XYZ", _bbox_dims(before), _bbox_dims(after)):
        tol = max(2.0, o_dim * 0.05)
        if abs(n_dim - o_dim) > tol:
            raise RuntimeError(
                f"Bounding-box {axis_name} mismatch: {o_dim:.2f} -> {n_dim:.2f} mm "
                f"(tol {tol:.2f} mm)."
            )
    return ratio


def main(job_path):
    with open(job_path, "r", encoding="utf-8") as f:
        job = json.load(f)

    solids = cq.importers.importStep(job["in_path"]).solids().vals()
    if not solids:
        raise RuntimeError("STEP file contains no solids.")

    # Operations work in the +Z analysis frame; the result is mapped back to the user's CAD frame
    if job["orient"] is not None:
        solids = _transform(solids, job["orient"])

    patched = solids
    edges = 0
    for op in job["ops"]:
        params = dict(op)
        patched, count = OPS[params.pop("op")](patched, **params)
        edges += count
    if edges == 0:
        raise RuntimeError("Patch did not change any geometry.")

    ratio = _check_geometry(solids, patched)

    if job["orient_inverse"] is not None:
        patched = _transform(patched, job["orient_inverse"])

    result = patched[0] if len(patched) == 1 else cq.Compound.makeCompound(patched)
    cq.exporters.export(cq.Workplane(obj=result), job["out_path"], exportType="STEP")
    print(json.dumps({"edges_filleted": edges, "solids_count": len(patched), "ratio": ratio}))


if __name__ == "__main__":
    main(sys.argv[1])
