from __future__ import annotations

import gc
import json
import time
import uuid
from collections import OrderedDict, defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Optional

import trimesh
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError

from backend.app.agents.llm_client import LLMClientError
from backend.app.agents.orchestrator import run_ai_review_board
from backend.app.kernel.engine import (
    analyze_mesh,
    analyze_trimesh,
    prepare_mesh_payload,
    run_process_shootout,
)
from backend.app.kernel.loader import load_cad_mesh
from backend.app.schemas import (
    AIReviewRequest,
    AIReviewResponse,
    AnalyzeByIdRequest,
    AnalyzeResponse,
    CustomOverrides,
    ShootoutRequest,
    ShootoutResponse,
    UploadResponse,
)

APP_DIR = Path(__file__).resolve().parent
REPO_ROOT = APP_DIR.parent.parent
PROFILES_PATH = APP_DIR / "data" / "process_profiles.json"
SAMPLES_DIR = REPO_ROOT / "sample_parts"
STATIC_DIR = REPO_ROOT / "static"

PROFILES_LIST: list[dict[str, Any]] = []
PROFILES_BY_ID: dict[str, dict[str, Any]] = {}

MAX_CACHE = 8
MESH_CACHE: OrderedDict[str, dict[str, Any]] = OrderedDict()

AI_RATE_LIMIT_MAX = 20
AI_RATE_LIMIT_WINDOW_S = 3600.0
_AI_RATE_LIMIT_BUCKETS: dict[str, deque[float]] = defaultdict(deque)


def _load_profiles() -> None:
    """Load process profiles JSON into memory."""
    if not PROFILES_PATH.exists():
        raise FileNotFoundError(f"Process profiles file not found: {PROFILES_PATH}")

    raw = json.loads(PROFILES_PATH.read_text(encoding="utf-8"))
    profiles = raw.get("profiles", raw) if isinstance(raw, dict) else raw
    if not isinstance(profiles, list):
        raise ValueError("Invalid process_profiles.json structure: expected a list of profiles.")

    PROFILES_LIST.clear()
    PROFILES_BY_ID.clear()
    for profile in profiles:
        profile_id = profile.get("id")
        if profile_id:
            PROFILES_LIST.append(profile)
            PROFILES_BY_ID[profile_id] = profile


@asynccontextmanager
async def lifespan(_app: FastAPI):
    _load_profiles()
    yield


app = FastAPI(title="Forge DFM API", version="0.1.0", lifespan=lifespan)

app.add_middleware(GZipMiddleware, minimum_size=1000)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/profiles")
async def get_profiles() -> dict[str, list[dict[str, Any]]]:
    return {"profiles": PROFILES_LIST}


@app.get("/api/samples")
async def list_samples() -> dict[str, list[str]]:
    if not SAMPLES_DIR.exists():
        return {"samples": []}

    allowed_exts = {".stl", ".step"}
    files = sorted(
        entry.name
        for entry in SAMPLES_DIR.iterdir()
        if entry.is_file() and entry.suffix.lower() in allowed_exts
    )
    return {"samples": files}


@app.get("/api/samples/{filename}")
async def get_sample(filename: str) -> FileResponse:
    if not SAMPLES_DIR.exists():
        raise HTTPException(status_code=404, detail="sample_parts directory not found.")

    samples_root = SAMPLES_DIR.resolve()
    candidate = (samples_root / filename).resolve()

    if candidate.parent != samples_root or not candidate.is_file():
        raise HTTPException(status_code=404, detail=f"Sample file '{filename}' not found.")

    if candidate.suffix.lower() not in {".stl", ".step"}:
        raise HTTPException(status_code=400, detail="Only .stl and .step sample files are allowed.")

    return FileResponse(path=candidate, filename=candidate.name)


@app.post("/api/upload", response_model=UploadResponse)
async def upload_part(file: UploadFile = File(...)) -> UploadResponse:
    file_bytes = await file.read()
    filename = file.filename or "uploaded_part.stl"

    try:
        mesh = load_cad_mesh(file_bytes=file_bytes, filename=filename)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    step_bytes = file_bytes if Path(filename).suffix.lower() in {".step", ".stp"} else None

    while len(MESH_CACHE) >= MAX_CACHE:
        MESH_CACHE.popitem(last=False)
        gc.collect()

    mesh_id = uuid.uuid4().hex
    MESH_CACHE[mesh_id] = {
        "filename": filename,
        "mesh": mesh,
        "step_bytes": step_bytes,
    }

    return UploadResponse(
        mesh_id=mesh_id,
        filename=filename,
        bounding_box_mm=[round(float(v), 2) for v in mesh.extents],
        volume_cm3=round(float(abs(mesh.volume)) / 1000.0, 3),
        surface_area_cm2=round(float(mesh.area) / 100.0, 3),
        triangle_count=int(len(mesh.faces)),
        mesh=prepare_mesh_payload(mesh),
    )


@app.get("/api/download-step/{mesh_id}")
async def download_step(mesh_id: str) -> Response:
    cached = MESH_CACHE.get(mesh_id)
    if cached is None:
        raise HTTPException(
            status_code=404,
            detail="Cached mesh not found or evicted.",
        )
    step_bytes = cached.get("step_bytes")
    if not step_bytes:
        raise HTTPException(
            status_code=404,
            detail="No STEP bytes available for this mesh.",
        )
    MESH_CACHE.move_to_end(mesh_id)
    filename = cached["filename"]
    download_name = filename if filename.startswith("patched_") else f"patched_{filename}"
    return Response(
        content=step_bytes,
        media_type="application/step",
        headers={"Content-Disposition": f'attachment; filename="{download_name}"'},
    )


@app.post("/api/analyze", response_model=AnalyzeResponse)
async def analyze(req: AnalyzeByIdRequest) -> AnalyzeResponse:
    profile = PROFILES_BY_ID.get(req.process_id)
    if profile is None:
        raise HTTPException(status_code=404, detail=f"Unknown process_id: '{req.process_id}'.")

    cached = MESH_CACHE.get(req.mesh_id)
    if cached is None:
        raise HTTPException(
            status_code=404,
            detail="Cached mesh not found or evicted. Please re-upload the CAD file.",
        )
    MESH_CACHE.move_to_end(req.mesh_id)
    filename = cached["filename"]
    cached_mesh = cached["mesh"]

    try:
        return analyze_trimesh(
            mesh=cached_mesh,
            filename=filename,
            profile=profile,
            overrides=req.overrides,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/analyze-file", response_model=AnalyzeResponse)
async def analyze_file(
    file: UploadFile = File(...),
    process_id: str = Form(...),
    overrides_json: Optional[str] = Form(None),
) -> AnalyzeResponse:
    profile = PROFILES_BY_ID.get(process_id)
    if profile is None:
        raise HTTPException(status_code=404, detail=f"Unknown process_id: '{process_id}'.")

    overrides = CustomOverrides()
    if overrides_json:
        try:
            overrides = CustomOverrides.model_validate_json(overrides_json)
        except ValidationError as exc:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid overrides_json: {exc.errors()}",
            ) from exc

    file_bytes = await file.read()
    filename = file.filename or "uploaded_part.stl"

    try:
        return analyze_mesh(
            file_bytes=file_bytes,
            filename=filename,
            profile=profile,
            overrides=overrides,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/shootout", response_model=ShootoutResponse)
async def shootout(req: ShootoutRequest) -> ShootoutResponse:
    cached = MESH_CACHE.get(req.mesh_id)
    if cached is None:
        raise HTTPException(
            status_code=404,
            detail="Cached mesh not found or evicted. Please re-upload the CAD file.",
        )
    MESH_CACHE.move_to_end(req.mesh_id)
    filename = cached["filename"]
    cached_mesh = cached["mesh"]

    try:
        return run_process_shootout(
            mesh=cached_mesh,
            filename=filename,
            profiles=PROFILES_LIST,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _check_ai_rate_limit(request: Request) -> None:
    """Enforce max 20 AI reviews/hour per client IP in memory."""
    client_ip = (request.client.host if request.client else None) or "unknown"
    now = time.monotonic()
    bucket = _AI_RATE_LIMIT_BUCKETS[client_ip]
    while bucket and (now - bucket[0]) >= AI_RATE_LIMIT_WINDOW_S:
        bucket.popleft()
    if len(bucket) >= AI_RATE_LIMIT_MAX:
        raise HTTPException(
            status_code=429,
            detail=(
                f"Rate limit exceeded: max {AI_RATE_LIMIT_MAX} AI reviews per hour per IP. "
                "Please wait before running another review."
            ),
        )
    bucket.append(now)


def _register_patched_mesh(
    patched_mesh: trimesh.Trimesh,
    patched_step_bytes: bytes,
    filename: str,
) -> str:
    """Store a verified patched STEP mesh inside the bounded LRU cache and return its mesh_id."""
    while len(MESH_CACHE) >= MAX_CACHE:
        MESH_CACHE.popitem(last=False)
        gc.collect()
    patched_id = uuid.uuid4().hex
    MESH_CACHE[patched_id] = {
        "filename": filename,
        "mesh": patched_mesh,
        "step_bytes": patched_step_bytes,
    }
    return patched_id


@app.post("/api/ai-review", response_model=AIReviewResponse)
async def ai_review(req: AIReviewRequest, request: Request) -> AIReviewResponse:
    _check_ai_rate_limit(request)

    if req.process_id not in PROFILES_BY_ID:
        raise HTTPException(status_code=404, detail=f"Unknown process_id: '{req.process_id}'.")

    cached = MESH_CACHE.get(req.mesh_id)
    if cached is None:
        raise HTTPException(
            status_code=404,
            detail="Cached mesh not found or evicted. Please re-upload the CAD file.",
        )
    MESH_CACHE.move_to_end(req.mesh_id)
    filename = cached["filename"]
    cached_mesh = cached["mesh"]
    step_bytes = cached.get("step_bytes")

    try:
        return run_ai_review_board(
            mesh=cached_mesh,
            filename=filename,
            process_id=req.process_id,
            profiles_by_id=PROFILES_BY_ID,
            overrides=req.overrides,
            mode=req.mode,
            user_notes=req.user_notes,
            step_bytes=step_bytes,
            register_patched_mesh=_register_patched_mesh,
        )
    except LLMClientError as exc:
        status_code = 503 if req.mode == "local" else 502
        raise HTTPException(status_code=status_code, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


if STATIC_DIR.exists():
    app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")
