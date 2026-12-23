from __future__ import annotations

import io
import math
import os
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import trimesh

# Above this, re-tessellate more coarsely (faster, but can misread walls by a millimetre or more)
MAX_STEP_TRIANGLES = 150_000
MIN_DEFLECTION_MM = 0.30
DEFLECTION_PER_DIAGONAL = 0.001
# The STEP reader keeps global settings, so only one file may be read at a time
_STEP_LOCK = threading.Lock()
SUPPORTED_STEP_EXTS = {".step", ".stp"}
SUPPORTED_STL_EXTS = {".stl"}


def _normalize_mesh(mesh: trimesh.Trimesh, is_step: bool = False) -> trimesh.Trimesh:
    """Clean, orient outward normals cheaply, center X/Y at 0, and rest min Z on Z=0."""
    if mesh is None or len(mesh.vertices) == 0 or len(mesh.faces) == 0:
        raise ValueError("Loaded CAD geometry is empty (no vertices or triangles).")

    mesh.remove_unreferenced_vertices()
    mesh.process(validate=False)

    if len(mesh.vertices) == 0 or len(mesh.faces) == 0:
        raise ValueError("Loaded CAD geometry is empty after cleanup.")

    if is_step:
        # OCCT solids already have consistent outward normals; skip slow fix_normals()
        if mesh.is_watertight and mesh.volume < 0:
            mesh.invert()
    else:
        if mesh.is_watertight:
            if mesh.volume < 0:
                mesh.invert()
        elif len(mesh.faces) < 25000:
            if not mesh.is_winding_consistent:
                trimesh.repair.fix_winding(mesh)
            trimesh.repair.fix_normals(mesh)

    bounds = mesh.bounds
    center_xy = (bounds[0][:2] + bounds[1][:2]) / 2.0
    min_z = bounds[0][2]
    translation = np.array([-center_xy[0], -center_xy[1], -min_z], dtype=np.float64)
    mesh.apply_translation(translation)

    return mesh


def _parse_stl(source: Any) -> trimesh.Trimesh:
    """Read an STL without cleaning it: _normalize_mesh merges the vertices, once."""
    mesh = trimesh.load(source, file_type="stl", force="mesh", process=False)
    if isinstance(mesh, trimesh.Scene):
        if not mesh.geometry:
            raise ValueError("File contains no geometry.")
        mesh = trimesh.util.concatenate(tuple(mesh.geometry.values()))
    if not isinstance(mesh, trimesh.Trimesh):
        raise ValueError("Failed to read the file as a triangle mesh.")
    return mesh


def _load_step_bytes(file_bytes: bytes, filename: str) -> trimesh.Trimesh:
    """Tessellate a STEP file using multi-threaded C++ OCCT + binary STL handoff."""
    import cadquery as cq
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.BRepTools import BRepTools
    from OCP.StlAPI import StlAPI_Writer

    t_total_start = time.perf_counter()
    shape = None
    occ_shape = None
    with _STEP_LOCK, tempfile.TemporaryDirectory(
        prefix="forgedfm_", ignore_cleanup_errors=True
    ) as tmp_dir:
        step_path = os.path.join(tmp_dir, "part.step")
        stl_path = os.path.join(tmp_dir, "part.stl")
        Path(step_path).write_bytes(file_bytes)

        def tessellate(linear: float, angular: float) -> trimesh.Trimesh:
            BRepTools.Clean_s(occ_shape)
            BRepMesh_IncrementalMesh(occ_shape, linear, False, angular, True)
            writer = StlAPI_Writer()
            writer.ASCIIMode = False
            writer.Write(occ_shape, stl_path)
            return _parse_stl(stl_path)

        try:
            t_read = time.perf_counter()
            shape = cq.importers.importStep(step_path)
            # A STEP file can hold several top-level bodies; val() alone would drop all but the first
            roots = shape.vals()
            cq_val = roots[0] if len(roots) == 1 else cq.Compound.makeCompound(roots)
            occ_shape = cq_val.wrapped
            # Never smaller than the part, and instant, unlike CadQuery's exact BoundingBox(),
            # which takes seconds on freeform surfaces
            box = Bnd_Box()
            BRepBndLib.Add_s(occ_shape, box, False)
            diag = 0.0 if box.IsVoid() else math.sqrt(box.SquareExtent())
            step_read_ms = (time.perf_counter() - t_read) * 1000.0

            # Wall and draft checks read this mesh, so it must stay well inside typical wall limits
            t_mesh = time.perf_counter()
            lin_defl = max(MIN_DEFLECTION_MM, diag * DEFLECTION_PER_DIAGONAL)
            mesh = tessellate(lin_defl, 0.50)
            if lin_defl > MIN_DEFLECTION_MM and len(mesh.vertices) > 0:
                # The quick box may be too big, which would coarsen the mesh: redo it to true size
                diag = float(np.linalg.norm(np.ptp(mesh.vertices, axis=0)))
                exact_defl = max(MIN_DEFLECTION_MM, diag * DEFLECTION_PER_DIAGONAL)
                if exact_defl < lin_defl * 0.9999:
                    lin_defl = exact_defl
                    # Already over the limit here means even more triangles at the finer setting
                    if len(mesh.faces) <= MAX_STEP_TRIANGLES:
                        mesh = tessellate(lin_defl, 0.50)

            if len(mesh.faces) > MAX_STEP_TRIANGLES:
                mesh = tessellate(lin_defl * 2.5, 0.75)
            mesh_ms = (time.perf_counter() - t_mesh) * 1000.0
        finally:
            del shape, occ_shape

    if len(mesh.faces) == 0:
        raise ValueError("STEP file tessellated to an empty mesh.")

    total_ms = (time.perf_counter() - t_total_start) * 1000.0
    print(
        f"[ForgeDFM Loader] {filename!a} | step_read_ms={step_read_ms:.0f} "
        f"mesh_ms={mesh_ms:.0f} total_ms={total_ms:.0f} triangles={len(mesh.faces)}",
        flush=True,
    )
    return mesh


def _load_stl_bytes(file_bytes: bytes, filename: str) -> trimesh.Trimesh:
    """Load an STL file from raw bytes into a Trimesh."""
    t_start = time.perf_counter()
    loaded = _parse_stl(io.BytesIO(file_bytes))
    load_ms = (time.perf_counter() - t_start) * 1000.0
    print(
        f"[ForgeDFM Loader] {filename!a} | step_read_ms=0 occ_mesh_ms=0 "
        f"trimesh_load_ms={load_ms:.0f} total_ms={load_ms:.0f} triangles={len(loaded.faces)}",
        flush=True,
    )
    return loaded


def load_cad_mesh(file_bytes: bytes, filename: str) -> trimesh.Trimesh:
    """Load, tessellate (if STEP), validate, and normalize a STEP or STL CAD file."""
    if not file_bytes:
        raise ValueError(f"Uploaded file '{filename}' is empty.")

    ext = Path(filename).suffix.lower()
    if ext in SUPPORTED_STEP_EXTS:
        mesh = _load_step_bytes(file_bytes, filename)
        mesh = _normalize_mesh(mesh, is_step=True)
    elif ext in SUPPORTED_STL_EXTS:
        mesh = _load_stl_bytes(file_bytes, filename)
        mesh = _normalize_mesh(mesh, is_step=False)
    else:
        allowed = ", ".join(sorted(SUPPORTED_STEP_EXTS | SUPPORTED_STL_EXTS))
        raise ValueError(
            f"Unsupported file extension '{ext or '(none)'}'. Supported formats: {allowed}."
        )

    mesh.update_faces(mesh.nondegenerate_faces(height=1e-4))
    mesh.remove_unreferenced_vertices()
    return mesh
