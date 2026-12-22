from __future__ import annotations

import ast
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Optional

import numpy as np

from backend.app.kernel.engine import analyze_trimesh
from backend.app.kernel.loader import load_cad_mesh
from backend.app.schemas import CustomOverrides, GeometryReport

_BLOCKED_NAMES = {
    "__import__",
    "eval",
    "exec",
    "compile",
    "open",
    "input",
    "globals",
    "locals",
    "vars",
    "getattr",
    "setattr",
    "delattr",
    "os",
    "sys",
    "subprocess",
    "pathlib",
    "shutil",
}

_RUNNER_TEMPLATE = """import json
import math
import sys
import cadquery as cq
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
from OCP.BRepLProp import BRepLProp_SLProps
from OCP.GeomAbs import GeomAbs_Line
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_REVERSED
from OCP.TopExp import TopExp
from OCP.TopTools import TopTools_IndexedDataMapOfShapeListOfShape
from OCP.TopoDS import TopoDS
from OCP.gp import gp_Pnt, gp_Trsf, gp_Vec

in_path = sys.argv[1]
out_path = sys.argv[2]
patch_path = sys.argv[3]
orient_path = sys.argv[4]

with open(patch_path, "r", encoding="utf-8") as f:
    user_code = f.read()

with open(orient_path, "r", encoding="utf-8") as f:
    orient_mat = json.load(f)

part = cq.importers.importStep(in_path)

# Pre-orient imported solid into the exact +Z frame used by ForgeDFM analysis
if orient_mat and len(orient_mat) == 4:
    trsf = gp_Trsf()
    trsf.SetValues(
        float(orient_mat[0][0]), float(orient_mat[0][1]), float(orient_mat[0][2]), float(orient_mat[0][3]),
        float(orient_mat[1][0]), float(orient_mat[1][1]), float(orient_mat[1][2]), float(orient_mat[1][3]),
        float(orient_mat[2][0]), float(orient_mat[2][1]), float(orient_mat[2][2]), float(orient_mat[2][3]),
    )
    transformed = BRepBuilderAPI_Transform(part.val().wrapped, trsf, True).Shape()
    part = cq.Workplane(obj=cq.Shape(transformed))

orig_vol = float(part.val().Volume())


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


def fillet_internal_corners(target_part, radius_mm, max_edges=40):
    solids = target_part.solids().vals()
    if not solids:
        return target_part
    solid = solids[0]
    rad = float(radius_mm)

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
        return cq.Workplane(obj=solid)

    # 1. Try fast batch fillet first
    try:
        patched = solid.fillet(rad, candidate_edges)
        if patched.Volume() > 0:
            return cq.Workplane(obj=patched)
    except Exception:
        pass

    # 2. Fallback: iterative edge-by-edge fillet matched by stored midpoint (< 0.1 mm)
    cur_solid = solid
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
                    break
            except Exception:
                continue

    return cq.Workplane(obj=cur_solid)


safe_builtins = {
    "range": range,
    "len": len,
    "min": min,
    "max": max,
    "abs": abs,
    "round": round,
    "float": float,
    "int": int,
    "bool": bool,
    "str": str,
    "list": list,
    "tuple": tuple,
    "dict": dict,
    "set": set,
    "sum": sum,
    "any": any,
    "all": all,
    "enumerate": enumerate,
    "zip": zip,
    "sorted": sorted,
    "isinstance": isinstance,
    "Exception": Exception,
    "ValueError": ValueError,
    "TypeError": TypeError,
    "RuntimeError": RuntimeError,
    "IndexError": IndexError,
    "KeyError": KeyError,
    "True": True,
    "False": False,
    "None": None,
}
ns = {
    "__builtins__": safe_builtins,
    "cq": cq,
    "part": part,
    "result": None,
    "fillet_internal_corners": fillet_internal_corners,
}
exec(compile(user_code, "<cadquery_patch>", "exec"), ns, ns)

candidate = ns.get("result")
if candidate is None:
    candidate = ns.get("part")

if not isinstance(candidate, cq.Workplane):
    raise RuntimeError("Patch did not produce a cq.Workplane result.")

if candidate.solids().size() < 1:
    raise RuntimeError("Patched geometry contains no solids.")

new_vol = float(candidate.val().Volume())
if orig_vol <= 1e-6 or new_vol <= 0.0:
    raise RuntimeError("Invalid solid volume.")

ratio = new_vol / orig_vol
if not (0.25 <= ratio <= 3.0):
    raise RuntimeError(f"Patched volume ratio {ratio:.2f} outside [0.25, 3.0].")

cq.exporters.export(candidate, out_path)
print(json.dumps({"ok": True, "orig_vol": orig_vol, "new_vol": new_vol}))
"""


def _is_code_ast_safe(code: str) -> bool:
    """Reject any import, dunder/private attribute access, or forbidden builtin/module name."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False

    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            return False
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            return False
        if isinstance(node, ast.Name) and node.id in _BLOCKED_NAMES:
            return False
    return True


def try_apply_cadquery_patch(
    step_bytes: bytes,
    code: str,
    filename: str,
    profile: dict[str, Any],
    overrides: Optional[CustomOverrides],
    baseline_report: GeometryReport,
    orient_mat: Optional[np.ndarray] = None,
) -> Optional[dict[str, Any]]:
    """Silently AST-check, pre-orient, execute in a timed subprocess, and DFM-verify a STEP patch."""
    if not step_bytes or not code or len(code.strip()) < 10:
        print("[PATCH] skipped: no step_bytes or empty code", flush=True)
        return None

    if not _is_code_ast_safe(code):
        print("[PATCH] rejected: AST security check failed", flush=True)
        return None

    orient_list = orient_mat.tolist() if orient_mat is not None else None

    try:
        with tempfile.TemporaryDirectory(prefix="forgedfm_patch_") as tmp_dir:
            tmp_root = Path(tmp_dir)
            in_path = tmp_root / "in.step"
            out_path = tmp_root / "out.step"
            patch_path = tmp_root / "patch.py"
            orient_path = tmp_root / "orient.json"
            runner_path = tmp_root / "runner.py"

            in_path.write_bytes(step_bytes)
            patch_path.write_text(code, encoding="utf-8")
            orient_path.write_text(json.dumps(orient_list), encoding="utf-8")
            runner_path.write_text(_RUNNER_TEMPLATE, encoding="utf-8")

            proc = subprocess.run(
                [
                    sys.executable,
                    str(runner_path),
                    str(in_path),
                    str(out_path),
                    str(patch_path),
                    str(orient_path),
                ],
                timeout=12,
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0 or not out_path.is_file():
                err_lines = (proc.stderr or proc.stdout or "").strip().splitlines()
                note = err_lines[-1][:180] if err_lines else f"rc={proc.returncode}"
                print(f"[PATCH] failed subprocess: {note}", flush=True)
                return None

            patched_step_bytes = out_path.read_bytes()
    except subprocess.TimeoutExpired:
        print("[PATCH] failed subprocess: timeout (>12s)", flush=True)
        return None
    except Exception as exc:
        print(f"[PATCH] failed subprocess: {exc}", flush=True)
        return None

    if not patched_step_bytes:
        print("[PATCH] failed subprocess: empty output STEP", flush=True)
        return None

    try:
        patched_mesh = load_cad_mesh(file_bytes=patched_step_bytes, filename=filename)
        patched_res = analyze_trimesh(
            mesh=patched_mesh,
            filename=filename,
            profile=profile,
            overrides=overrides,
            include_mesh=False,
        )
        patched_report = patched_res.report
    except Exception as exc:
        print(f"[PATCH] failed subprocess: re-verify error ({exc})", flush=True)
        return None

    base_score = baseline_report.manufacturability_score
    new_score = patched_report.manufacturability_score
    base_d = len(baseline_report.defects)
    new_d = len(patched_report.defects)

    improved_score = new_score > base_score
    same_score_fewer_defects = new_score >= base_score and new_d < base_d
    if not (improved_score or same_score_fewer_defects):
        print(
            f"[PATCH] rejected: no score/defect improvement "
            f"({base_score}->{new_score}, defects {base_d}->{new_d})",
            flush=True,
        )
        return None

    print(
        f"[PATCH] VERIFIED SUCCESS: score {base_score}->{new_score}, defects {base_d}->{new_d}",
        flush=True,
    )
    return {
        "patched_mesh": patched_mesh,
        "patched_step_bytes": patched_step_bytes,
        "patched_report": patched_report,
    }
