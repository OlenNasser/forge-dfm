from __future__ import annotations

import io
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import trimesh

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


def _load_step_bytes(file_bytes: bytes, filename: str) -> trimesh.Trimesh:
    """Tessellate a STEP file using multi-threaded C++ OCCT + binary STL handoff."""
    import cadquery as cq
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.BRepTools import BRepTools
    from OCP.StlAPI import StlAPI_Writer

    t_total_start = time.perf_counter()
    tmp_step_path: str | None = None
    tmp_stl_path: str | None = None
    shape = None
    occ_shape = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".step", delete=False) as tmp_step:
            tmp_step.write(file_bytes)
            tmp_step_path = tmp_step.name

        with tempfile.NamedTemporaryFile(suffix=".stl", delete=False) as tmp_stl:
            tmp_stl_path = tmp_stl.name

        t_read = time.perf_counter()
        shape = cq.importers.importStep(tmp_step_path)
        cq_val = shape.val()
        occ_shape = cq_val.wrapped
        bb = cq_val.BoundingBox()
        diag = float(bb.DiagonalLength) if bb is not None else 0.0
        step_read_ms = (time.perf_counter() - t_read) * 1000.0

        lin_defl = max(0.30, diag * 0.003)
        ang_defl = 0.50

        t_mesh = time.perf_counter()
        BRepMesh_IncrementalMesh(occ_shape, lin_defl, False, ang_defl, True)
        writer = StlAPI_Writer()
        writer.ASCIIMode = False
        writer.Write(occ_shape, tmp_stl_path)
        occ_mesh_ms = (time.perf_counter() - t_mesh) * 1000.0

        t_load = time.perf_counter()
        mesh = trimesh.load(tmp_stl_path, file_type="stl", force="mesh")
        if isinstance(mesh, trimesh.Scene):
            if not mesh.geometry:
                raise ValueError("STEP file tessellated to an empty scene.")
            mesh = trimesh.util.concatenate(tuple(mesh.geometry.values()))
        trimesh_load_ms = (time.perf_counter() - t_load) * 1000.0

        if len(mesh.faces) > 45000:
            t_remesh = time.perf_counter()
            BRepTools.Clean_s(occ_shape)
            BRepMesh_IncrementalMesh(occ_shape, lin_defl * 2.5, False, 0.75, True)
            writer = StlAPI_Writer()
            writer.ASCIIMode = False
            writer.Write(occ_shape, tmp_stl_path)
            occ_mesh_ms += (time.perf_counter() - t_remesh) * 1000.0

            t_reload = time.perf_counter()
            mesh = trimesh.load(tmp_stl_path, file_type="stl", force="mesh")
            if isinstance(mesh, trimesh.Scene):
                if not mesh.geometry:
                    raise ValueError("STEP file re-tessellated to an empty scene.")
                mesh = trimesh.util.concatenate(tuple(mesh.geometry.values()))
            trimesh_load_ms += (time.perf_counter() - t_reload) * 1000.0

        if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
            raise ValueError("STEP file tessellated to an empty mesh.")

        total_ms = (time.perf_counter() - t_total_start) * 1000.0
        print(
            f"[ForgeDFM Loader] {filename} | step_read_ms={step_read_ms:.0f} "
            f"occ_mesh_ms={occ_mesh_ms:.0f} trimesh_load_ms={trimesh_load_ms:.0f} "
            f"total_ms={total_ms:.0f} triangles={len(mesh.faces)}",
            flush=True,
        )
        return mesh
    finally:
        del shape, occ_shape
        for path in (tmp_step_path, tmp_stl_path):
            if path and os.path.exists(path):
                try:
                    os.remove(path)
                except OSError:
                    pass


def _load_stl_bytes(file_bytes: bytes, filename: str) -> trimesh.Trimesh:
    """Load an STL file from raw bytes into a Trimesh."""
    t_start = time.perf_counter()
    loaded = trimesh.load(io.BytesIO(file_bytes), file_type="stl", force="mesh")
    if isinstance(loaded, trimesh.Scene):
        if not loaded.geometry:
            raise ValueError("STL file contains no geometry.")
        loaded = trimesh.util.concatenate(tuple(loaded.geometry.values()))
    if not isinstance(loaded, trimesh.Trimesh):
        raise ValueError("Failed to parse STL file as a triangle mesh.")
    load_ms = (time.perf_counter() - t_start) * 1000.0
    print(
        f"[ForgeDFM Loader] {filename} | step_read_ms=0 occ_mesh_ms=0 "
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
