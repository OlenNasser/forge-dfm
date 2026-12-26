"""Applies declarative CAD patches to STEP files and verifies them with the DFM kernel.

This file is also the entry point of the isolated subprocess that edits the geometry (see _run_worker).
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

import numpy as np
from pydantic import TypeAdapter, ValidationError

if __name__ == "__main__":
    # `python -I` leaves the repository off sys.path
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from backend.app.kernel.engine import analyze_trimesh
from backend.app.kernel.loader import load_cad_mesh
from backend.app.schemas import AddDraftOp, CustomOverrides, GeometryReport, PatchOp

if TYPE_CHECKING:
    import cadquery as cq

MAX_PATCH_OPS = 4
_MAX_DRAFT_RETRIES = 6
_MAX_DRAFT_BUILDS = 40
# A small server can need over ten seconds just to start the CAD library, so this limit is generous
WORKER_TIMEOUT_S = 90
TOO_SLOW = "Building the fix took too long."
# Stop refining after this much processor time and keep the best draft so far. Processor time, not
# clock time, so that a busy or throttled server refines as far as a fast computer does.
_DRAFT_BUDGET_S = 8.0
_VERTICAL_NZ = 0.05

_PATCH_OPS_ADAPTER = TypeAdapter(list[PatchOp])

# Only what Python and the CAD libraries need to start; API keys and other secrets never pass through
_ENV_ALLOWLIST = ("SYSTEMROOT", "WINDIR", "SYSTEMDRIVE", "PATH", "LD_LIBRARY_PATH", "LANG")


def parse_patch_ops(raw: Any) -> list[PatchOp]:
    """Validate model output into known operations. Anything unexpected rejects the whole patch."""
    if not isinstance(raw, list) or not raw or len(raw) > MAX_PATCH_OPS:
        return []
    try:
        return _PATCH_OPS_ADAPTER.validate_python(raw)
    except ValidationError as exc:
        print(f"[PATCH] rejected: {exc.error_count()} invalid operation field(s)", flush=True)
        return []


def describe_patch_ops(ops: list[PatchOp]) -> str:
    """Readable CadQuery-style summary of a patch. For display only: it is never executed."""
    lines = []
    source = "part"
    for op in ops:
        if isinstance(op, AddDraftOp):
            lines.append(f"result = apply_mold_draft({source}, {op.angle_deg:g})")
        else:
            lines.append(f"result = fillet_internal_corners({source}, {op.radius_mm:g})")
        source = "result"
    return "\n".join(lines)


def _draft_candidates(solid: "cq.Solid", min_nz: float) -> list[tuple[Any, float, bool]]:
    """Find vertical walls that need draft: (face, release direction +1/-1 along Z, is_boss)."""
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepLProp import BRepLProp_SLProps
    from OCP.GeomAbs import GeomAbs_Cylinder, GeomAbs_Plane
    from OCP.gp import gp_Dir, gp_Lin, gp_Pnt
    from OCP.IntCurvesFace import IntCurvesFace_ShapeIntersector
    from OCP.TopAbs import TopAbs_REVERSED

    caster = IntCurvesFace_ShapeIntersector()
    caster.Load(solid.wrapped, 1e-6)

    def hits_material(origin: tuple[float, ...], direction: tuple[float, ...]) -> bool:
        caster.Perform(gp_Lin(gp_Pnt(*origin), gp_Dir(*direction)), 1e-4, 1e6)
        return caster.IsDone() and caster.NbPnt() > 0

    def material_depth(origin: tuple[float, ...], direction: tuple[float, ...]) -> float:
        caster.Perform(gp_Lin(gp_Pnt(*origin), gp_Dir(*direction)), 1e-3, 1e6)
        depths = [caster.WParameter(i) for i in range(1, caster.NbPnt() + 1)]
        return min(depths, default=0.0)

    candidates = []
    for face in solid.Faces():
        surface = BRepAdaptor_Surface(face.wrapped)
        kind = surface.GetType()
        if kind == GeomAbs_Cylinder:
            if abs(surface.Cylinder().Axis().Direction().Z()) < 0.999:
                continue
        elif kind != GeomAbs_Plane:
            continue

        u = 0.5 * (surface.FirstUParameter() + surface.LastUParameter())
        v = 0.5 * (surface.FirstVParameter() + surface.LastVParameter())
        props = BRepLProp_SLProps(surface, u, v, 1, 1e-6)
        if not props.IsNormalDefined():
            continue
        sign = -1.0 if face.wrapped.Orientation() == TopAbs_REVERSED else 1.0
        normal = tuple(sign * n for n in (props.Normal().X(), props.Normal().Y(), props.Normal().Z()))
        if abs(normal[2]) >= _VERTICAL_NZ:
            continue

        point = (props.Value().X(), props.Value().Y(), props.Value().Z())
        inward = tuple(-n for n in normal)
        outside = tuple(p + n * 0.02 for p, n in zip(point, normal))
        up_open = not hits_material(outside, (0.0, 0.0, 1.0))
        down_open = not hits_material(outside, (0.0, 0.0, -1.0))
        if not (up_open or down_open):
            continue  # e.g. the side of a window: draft cannot release it

        # Outer perimeter walls see no other wall and release to -Z; inner walls and bosses to +Z.
        # A face that only one mold half can reach always releases towards that half.
        is_inner = hits_material(outside, normal)
        if up_open and down_open:
            release = 1.0 if is_inner else -1.0
        else:
            release = 1.0 if up_open else -1.0

        if normal[2] * release >= min_nz:
            continue  # already has enough draft

        # A boss or rib has open space and then another wall behind it as well
        behind = material_depth(point, inward) + 0.02
        is_boss = is_inner and hits_material(
            tuple(p + d * behind for p, d in zip(point, inward)), inward
        )
        candidates.append((face, release, is_boss))
    return candidates


def _start_draft(
    solid: "cq.Solid",
    candidates: list[tuple[Any, float, bool]],
    angle_rad: float,
    wall_z: float,
    boss_z: float,
) -> tuple[Any, list[tuple[Any, float, bool]]]:
    """Queue faces on a draft builder; returns (builder, the candidates OCC accepted)."""
    from OCP.BRepOffsetAPI import BRepOffsetAPI_DraftAngle
    from OCP.gp import gp_Dir, gp_Pln, gp_Pnt

    up = gp_Dir(0, 0, 1)

    def add(builder: Any, candidate: tuple[Any, float, bool]) -> bool:
        face, release, is_boss = candidate
        neutral = gp_Pln(gp_Pnt(0, 0, boss_z if is_boss else wall_z), up)
        try:
            builder.Add(face.wrapped, up, release * angle_rad, neutral)
            return bool(builder.AddDone())
        except Exception:
            return False

    draft = BRepOffsetAPI_DraftAngle(solid.wrapped)
    accepted: list[tuple[Any, float, bool]] = []
    for candidate in candidates:
        if add(draft, candidate):
            accepted.append(candidate)
            continue
        # A rejected face leaves the builder unusable, even after Remove(): start a fresh one so one
        # difficult wall does not block the others.
        draft = BRepOffsetAPI_DraftAngle(solid.wrapped)
        for previous in accepted:
            add(draft, previous)
    return draft, accepted


def _build_draft(
    solid: "cq.Solid",
    candidates: list[tuple[Any, float, bool]],
    angle_rad: float,
    wall_z: float,
    boss_z: float,
) -> tuple[Optional["cq.Solid"], int]:
    """Draft these faces together, dropping ones OCC reports as problematic.

    Returns (valid solid or None, faces drafted).
    """
    import cadquery as cq
    from OCP.BRepCheck import BRepCheck_Analyzer

    try:
        draft, active = _start_draft(solid, candidates, angle_rad, wall_z, boss_z)
        for _ in range(_MAX_DRAFT_RETRIES + 1):
            if not active:
                return None, 0
            draft.Build()
            if draft.IsDone():
                shape = cq.Shape.cast(draft.Shape())
                solids = shape.Solids()
                if len(solids) == 1 and BRepCheck_Analyzer(shape.wrapped).IsValid():
                    return solids[0], len(active)
                return None, 0
            # The problem can be reported as an edge or vertex, so map it back to the drafted faces
            problem = draft.ProblematicShape()
            bad = [
                cand
                for cand in active
                if cand[0].wrapped.IsSame(problem)
                or any(
                    sub.wrapped.IsSame(problem)
                    for sub in (*cand[0].Edges(), *cand[0].Vertices())
                )
            ]
            if not bad:
                return None, 0
            for cand in bad:
                draft.Remove(cand[0].wrapped)
            active = [cand for cand in active if cand not in bad]
    except Exception:
        pass  # OCC raises for geometry it cannot draft; the caller tries a smaller set of faces
    return None, 0


def _build_best_draft(
    solid: "cq.Solid",
    candidates: list[tuple[Any, float, bool]],
    angle_rad: float,
    wall_z: float,
    boss_z: float,
    deadline: float,
) -> tuple[Optional["cq.Solid"], int]:
    """Draft all faces, or bisect to the largest workable set when the full set fails."""
    accepted: list[tuple[Any, float, bool]] = []
    best: tuple[Optional["cq.Solid"], int] = (None, 0)
    queue = [candidates]
    for _ in range(_MAX_DRAFT_BUILDS):
        if not queue or time.process_time() > deadline:
            break
        group = queue.pop(0)
        drafted, count = _build_draft(solid, accepted + group, angle_rad, wall_z, boss_z)
        if drafted is not None and count > best[1]:
            best = (drafted, count)
            accepted = accepted + group
        elif len(group) > 1:
            middle = len(group) // 2
            queue += [group[:middle], group[middle:]]
    return best


def _draft_solid(
    solid: "cq.Solid", angle_deg: float, deadline: float
) -> tuple["cq.Solid", int]:
    """Draft one solid, trying the neutral planes in order of preference and keeping the best."""
    angle_rad = math.radians(angle_deg)
    min_nz = math.sin(angle_rad) * 0.98
    candidates = _draft_candidates(solid, min_nz)
    if not candidates:
        return solid, 0

    bb = solid.BoundingBox()
    volume = abs(solid.Volume())
    best: tuple[float, "cq.Solid", int] = (0.0, solid, 0)
    todo_area = sum(f.Area() for f, _, _ in candidates)
    # Preferred: walls pivot at the open rim and bosses at the floor
    for wall_z, boss_z in (
        (bb.zmax, bb.zmin),
        (bb.zmax, bb.zmax),
        (bb.zmin, bb.zmin),
        (bb.zmin, bb.zmax),
    ):
        drafted, count = _build_best_draft(
            solid, candidates, angle_rad, wall_z, boss_z, deadline
        )
        if drafted is None or not 0.90 <= abs(drafted.Volume()) / max(volume, 1e-9) <= 1.10:
            if time.process_time() > deadline:
                break
            continue
        remaining = sum(f.Area() for f, _, _ in _draft_candidates(drafted, min_nz))
        compliance = 1.0 - remaining / max(todo_area, 1e-9)
        if compliance > best[0] + 1e-3:
            best = (compliance, drafted, count)
        if compliance >= 0.99 or time.process_time() > deadline:
            break
    return best[1], best[2]


def apply_mold_draft(part: "cq.Workplane", angle_deg: float) -> "cq.Workplane":
    """Add mold draft to vertical planar and cylindrical walls of every solid (pull axis = +Z).

    Solids that cannot be drafted into valid geometry are returned unchanged.
    """
    import cadquery as cq

    solids, _ = _add_draft_handler(part.solids().vals(), angle_deg)
    if not solids:
        return part
    return cq.Workplane(obj=solids[0] if len(solids) == 1 else cq.Compound.makeCompound(solids))


def _add_draft_handler(solids: list["cq.Solid"], angle_deg: float) -> tuple[list["cq.Solid"], int]:
    """patch_worker.OPS adapter: returns the solids and how many faces were changed."""
    deadline = time.process_time() + _DRAFT_BUDGET_S
    results = [_draft_solid(s, angle_deg, deadline) for s in solids]
    return [r[0] for r in results], sum(r[1] for r in results)


def _worker_env(tmp_dir: str) -> dict[str, str]:
    env = {k: os.environ[k] for k in _ENV_ALLOWLIST if k in os.environ}
    env.update({k: tmp_dir for k in ("TEMP", "TMP", "TMPDIR", "HOME", "USERPROFILE")})
    return env


def try_apply_cadquery_patch(
    step_bytes: bytes,
    patch_action: Any,
    filename: str,
    profile: dict[str, Any],
    overrides: Optional[CustomOverrides],
    baseline_report: GeometryReport,
    orient_mat: Optional[np.ndarray] = None,
) -> Optional[dict[str, Any]]:
    """Validate one raw action such as {"op": "add_draft", "angle_deg": 1.5}, then apply and verify it."""
    ops = parse_patch_ops([patch_action])
    return try_apply_patch(
        step_bytes, ops, filename, profile, overrides, baseline_report, orient_mat
    )


def try_apply_patch(
    step_bytes: bytes,
    ops: list[PatchOp],
    filename: str,
    profile: dict[str, Any],
    overrides: Optional[CustomOverrides],
    baseline_report: GeometryReport,
    orient_mat: Optional[np.ndarray] = None,
) -> Optional[dict[str, Any]]:
    """Apply ops and return the patched part, or None unless its DFM result improves."""
    outcome = evaluate_patch(
        step_bytes, ops, filename, profile, overrides, baseline_report, orient_mat
    )
    return outcome if outcome["status"] == "verified" else None


def _failed(reason: str) -> dict[str, Any]:
    return {"status": "failed", "reason": reason}


def _plain_reason(note: str) -> str:
    """Keep the worker's own explanation, but never internal paths or library errors."""
    kind, _, message = note.partition(": ")
    if kind == "RuntimeError" and message and "\\" not in message and "/" not in message:
        return message
    return "The CAD library could not build this fix."


def evaluate_patch(
    step_bytes: bytes,
    ops: list[PatchOp],
    filename: str,
    profile: dict[str, Any],
    overrides: Optional[CustomOverrides],
    baseline_report: GeometryReport,
    orient_mat: Optional[np.ndarray] = None,
) -> dict[str, Any]:
    """Apply declarative ops to a STEP file in a subprocess and judge the result by its DFM checks.

    Returns `status` ("verified", "rejected" for no improvement, or "failed") and a `reason`, plus
    the patched mesh, STEP bytes and report whenever the geometry could be built.

    The patched STEP comes back in the original CAD frame, so re-analysis (and the preview) applies
    the user's build axis exactly once, the same way it was applied to the baseline.
    """
    if not step_bytes or not ops:
        print("[PATCH] skipped: no STEP bytes or no operations", flush=True)
        return _failed("There was no STEP file or no operation to apply.")

    try:
        with tempfile.TemporaryDirectory(prefix="forgedfm_patch_") as tmp_dir:
            tmp_root = Path(tmp_dir)
            in_path = tmp_root / "in.step"
            out_path = tmp_root / "out.step"
            job_path = tmp_root / "job.json"

            in_path.write_bytes(step_bytes)
            job = {
                "in_path": str(in_path),
                "out_path": str(out_path),
                "ops": [op.model_dump() for op in ops],
                "orient": None if orient_mat is None else orient_mat.tolist(),
                "orient_inverse": (
                    None if orient_mat is None else np.linalg.inv(orient_mat).tolist()
                ),
            }
            job_path.write_text(json.dumps(job), encoding="utf-8")

            started = time.monotonic()
            proc = subprocess.run(
                [sys.executable, "-I", str(Path(__file__).resolve()), str(job_path)],
                timeout=WORKER_TIMEOUT_S,
                capture_output=True,
                text=True,
                check=False,
                cwd=tmp_dir,
                env=_worker_env(tmp_dir),
            )
            if proc.returncode != 0 or not out_path.is_file():
                err_lines = (proc.stderr or proc.stdout or "").strip().splitlines()
                note = err_lines[-1][:180] if err_lines else f"rc={proc.returncode}"
                print(f"[PATCH] failed subprocess: {note}", flush=True)
                return _failed(_plain_reason(note))

            took = time.monotonic() - started
            print(f"[PATCH] applied in {took:.1f}s: {(proc.stdout or '').strip()[-200:]}", flush=True)
            patched_step_bytes = out_path.read_bytes()
    except subprocess.TimeoutExpired:
        print(f"[PATCH] failed subprocess: timeout (>{WORKER_TIMEOUT_S}s)", flush=True)
        return _failed(TOO_SLOW)
    except Exception as exc:
        print(f"[PATCH] failed subprocess: {exc}", flush=True)
        return _failed("The fix could not be applied.")

    if not patched_step_bytes:
        print("[PATCH] failed subprocess: empty output STEP", flush=True)
        return _failed("The fix produced an empty part.")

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
        return _failed("The fixed part could not be checked.")

    base_score = baseline_report.manufacturability_score
    new_score = patched_report.manufacturability_score
    base_d = len(baseline_report.defects)
    new_d = len(patched_report.defects)

    built = {
        "patched_mesh": patched_mesh,
        "patched_step_bytes": patched_step_bytes,
        "patched_report": patched_report,
    }
    improved_score = new_score > base_score
    same_score_fewer_defects = new_score >= base_score and new_d < base_d
    if not (improved_score or same_score_fewer_defects):
        print(
            f"[PATCH] rejected: no score/defect improvement "
            f"({base_score}->{new_score}, defects {base_d}->{new_d})",
            flush=True,
        )
        reason = f"No improvement: score {base_score} to {new_score}, issues {base_d} to {new_d}."
        return {"status": "rejected", "reason": reason, **built}

    print(
        f"[PATCH] VERIFIED SUCCESS: score {base_score}->{new_score}, defects {base_d}->{new_d}",
        flush=True,
    )
    reason = f"Score {base_score} to {new_score}, issues {base_d} to {new_d}."
    return {"status": "verified", "reason": reason, **built}


def _run_worker(job_path: str) -> None:
    """Subprocess entry point: register the draft operation and run the shared worker."""
    # Imported by file location so the agents package (which loads .env) is never touched here
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import patch_worker

    patch_worker.OPS["add_draft"] = _add_draft_handler
    patch_worker.main(job_path)


if __name__ == "__main__":
    _run_worker(sys.argv[1])
