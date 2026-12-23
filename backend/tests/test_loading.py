"""Loading must stay fast without changing the mesh every check reads."""

from __future__ import annotations

import cadquery as cq
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.app import main
from backend.app.kernel import loader
from backend.app.kernel.loader import load_cad_mesh


def test_loading_never_uses_the_slow_exact_bounding_box(monkeypatch, step_bytes):
    data = step_bytes(cq.Workplane().box(400, 300, 20).edges("|Z").fillet(30))

    def fail(*_args, **_kwargs):
        raise AssertionError("BoundingBox() takes seconds on freeform parts")

    monkeypatch.setattr(cq.Shape, "BoundingBox", fail)
    assert load_cad_mesh(data, "plate.step").is_watertight


def test_loose_quick_box_does_not_coarsen_the_mesh(monkeypatch, step_bytes):
    # The control points of this spline reach far outside the part, and so does the quick box
    points = [(0, 0), (150, 900), (300, -900), (450, 0)]
    part = cq.Workplane().add(cq.Edge.makeBezier([cq.Vector(*p) for p in points]))
    part = part.toPending().lineTo(450, -400).lineTo(0, -400).close().extrude(40)
    data = step_bytes(part)
    exact = part.val().BoundingBox().DiagonalLength

    from OCP import BRepMesh

    used = []
    real = BRepMesh.BRepMesh_IncrementalMesh

    def record(shape, linear, *args):
        used.append(linear)
        return real(shape, linear, *args)

    monkeypatch.setattr(BRepMesh, "BRepMesh_IncrementalMesh", record)
    load_cad_mesh(data, "spline.step")
    assert used[-1] < used[0]
    assert used[-1] == pytest.approx(exact * loader.DEFLECTION_PER_DIAGONAL, rel=0.005)


def test_reloading_the_same_file_reuses_its_mesh(monkeypatch, step_bytes):
    main.MESH_CACHE.clear()
    loads = []

    def counting(file_bytes, filename):
        loads.append(filename)
        return load_cad_mesh(file_bytes=file_bytes, filename=filename)

    monkeypatch.setattr(main, "load_cad_mesh", counting)
    client = TestClient(main.app)

    def upload(part, name):
        response = client.post("/api/upload", files={"file": (name, part)})
        assert response.status_code == 200
        return response.json()

    small, big = step_bytes(cq.Workplane().box(10, 10, 10)), step_bytes(cq.Workplane().box(20, 10, 10))
    first, again, other = upload(small, "a.step"), upload(small, "b.step"), upload(big, "a.step")
    assert loads == ["a.step", "a.step"]
    assert first["mesh"] == again["mesh"] and first["mesh_id"] != again["mesh_id"]
    assert again["filename"] == "b.step"
    assert np.prod(other["bounding_box_mm"]) == pytest.approx(2000)
    main.MESH_CACHE.clear()
