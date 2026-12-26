from __future__ import annotations

import gc
import hashlib
import json
import os
import queue
import threading
import time
import uuid
from collections import OrderedDict, defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Callable, Iterator, Optional
from urllib.parse import quote

import trimesh
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError

from backend.app.agents.llm_client import LLMClientError, get_model_name, local_model_available
from backend.app.agents.orchestrator import run_ai_review_board
from backend.app.agents.patch_runner import TOO_SLOW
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

# The UI is served by this app, so same-origin requests need no CORS entry. Set this (comma-separated)
# only if a frontend is hosted on another origin.
ALLOWED_ORIGINS = [
    o.strip() for o in os.getenv("FORGEDFM_ALLOWED_ORIGINS", "").split(",") if o.strip()
]

MAX_CACHE = 8
MESH_CACHE: OrderedDict[str, dict[str, Any]] = OrderedDict()
# Endpoints doing heavy work are plain functions, which FastAPI runs in worker threads, so a slow
# AI review or a big part never freezes the rest of the site. These locks keep that safe.
_CACHE_LOCK = threading.Lock()
_KERNEL_LOCK = threading.Lock()

AI_RATE_LIMIT_MAX = int(os.getenv("FORGEDFM_AI_REVIEWS_PER_HOUR", "20"))
# Behind a proxy such as Azure every visitor seems to share its address; it adds the real one last
TRUST_PROXY = os.getenv("FORGEDFM_TRUST_PROXY", "") == "1"
MAX_UPLOAD_MB = int(os.getenv("FORGEDFM_MAX_UPLOAD_MB", "250"))

# Finished cloud reviews, so asking the same question about the same part again costs nothing
MAX_REVIEWS = 32
STREAM_PING_SECONDS = 15.0
_REVIEW_CACHE: OrderedDict[str, tuple[AIReviewResponse, Optional[dict[str, Any]]]] = OrderedDict()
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


def _import_cad_library() -> None:
    import cadquery  # noqa: F401


@asynccontextmanager
async def lifespan(_app: FastAPI):
    _load_profiles()
    # The CAD library takes seconds to import; do it now rather than during the first upload
    threading.Thread(target=_import_cad_library, daemon=True).start()
    yield


app = FastAPI(title="Forge DFM API", version="0.1.0", lifespan=lifespan)

app.add_middleware(GZipMiddleware, minimum_size=1000, compresslevel=1)
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


@app.get("/api/health")
async def health() -> dict[str, str]:
    # The deployment checks the version to know that the new image is the one answering
    return {"status": "ok", "version": os.getenv("FORGEDFM_VERSION", "") or "local"}


@app.get("/api/local-model")
def get_local_model() -> dict[str, bool]:
    """Lets the page explain air-gapped mode instead of failing where no local model runs."""
    return {"available": local_model_available()}


@app.get("/api/profiles")
async def get_profiles() -> dict[str, list[dict[str, Any]]]:
    return {"profiles": PROFILES_LIST}


_SAMPLE_METADATA: dict[str, dict[str, str]] = {
    "01_cnc_pocket_bracket.step": {
        "label": "01 · CNC Pocket Bracket (1-Flip + Sharp Corners)",
        "recommended_process": "cnc_metal_3axis",
        "description": "Pre-selected: Metal 3-Axis CNC Mill — sharp internal pocket corners & underside slot (auto-patch ready). Click Analyze Part.",
    },
    "02_molded_housing_undercuts.step": {
        "label": "02 · Molded Housing (Undercuts + Thick Boss)",
        "recommended_process": "injection_molding",
        "description": "Pre-selected: Injection Molding — side snap-fit undercuts & un-cored Ø10 mm boss. Click Analyze Part.",
    },
    "03_molded_clean_cover.step": {
        "label": "03 · Molded Clean Cover (Drafted, 0 Undercuts)",
        "recommended_process": "injection_molding",
        "description": "Pre-selected: Injection Molding — clean 1.5° drafted circular cover with cored bosses. Click Analyze Part.",
    },
    "04_fdm_angled_shroud.step": {
        "label": "04 · FDM Sensor Shroud (Rotated, Overhang + Thin Fin)",
        "recommended_process": "fdm_pla",
        "description": "Pre-selected: FDM PLA — exported rotated 90° on X; Auto snaps it flat to flag overhang & 0.6 mm fin. Click Analyze Part.",
    },
    "05_extrusion_heatsink_rail.step": {
        "label": "05 · Extrusion Heatsink Rail (Cross-Drilled)",
        "recommended_process": "aluminum_extrusion",
        "description": "Pre-selected: Aluminum Extrusion — constant 6-fin profile along X with 2 cross-drilled holes. Click Analyze Part.",
    },
}

# These parts come as both STEP and STL, so they are listed by name without the extension
_SAMPLE_METADATA_BY_STEM: dict[str, dict[str, str]] = {
    "01_cnc_flip_bracket": {
        "label": "01 · CNC Flip Bracket",
        "recommended_process": "cnc_metal_3axis",
        "description": "Pre-selected: Metal 3-Axis CNC Mill. Click Analyze Part.",
    },
    "02_mold_enclosure_bad_draft": {
        "label": "02 · Molded Enclosure (Bad Draft)",
        "recommended_process": "injection_molding",
        "description": "Pre-selected: Injection Molding. Click Analyze Part.",
    },
    "03_extrusion_rail_with_holes": {
        "label": "03 · Extrusion Rail (With Holes)",
        "recommended_process": "aluminum_extrusion",
        "description": "Pre-selected: Aluminum Extrusion. Click Analyze Part.",
    },
    "04_tpu_overhang_duct": {
        "label": "04 · TPU Duct (Overhang)",
        "recommended_process": "fdm_tpu",
        "description": "Pre-selected: FDM TPU. Click Analyze Part.",
    },
    "05_5axis_impeller_housing": {
        "label": "05 · 5-Axis Impeller Housing",
        "recommended_process": "cnc_metal_5axis",
        "description": "Pre-selected: Metal 5-Axis CNC Mill. Click Analyze Part.",
    },
}


def _infer_sample_metadata(filename: str) -> dict[str, str]:
    stem = Path(filename).stem
    lower = filename.lower()
    if any(k in lower for k in ("5axis", "5-axis", "5_axis")):
        proc = "cnc_metal_5axis"
    elif any(k in lower for k in ("woodshop", "router")):
        proc = "cnc_woodshop_3axis"
    elif any(k in lower for k in ("mold", "housing", "cover")):
        proc = "injection_molding"
    elif "cast" in lower:
        proc = "die_casting"
    elif any(k in lower for k in ("extru", "rail", "heatsink")):
        proc = "aluminum_extrusion"
    elif "tpu" in lower:
        proc = "fdm_tpu"
    elif any(k in lower for k in ("fdm", "print")):
        proc = "fdm_pla"
    else:
        proc = "cnc_metal_3axis"

    label = stem.replace("_", " ").replace("-", " ").title()
    return {
        "label": label,
        "recommended_process": proc,
        "description": (
            f"Pre-selected: {PROFILES_BY_ID.get(proc, {}).get('name', proc)}. Click Analyze Part."
        ),
    }


@app.get("/api/samples")
async def list_samples() -> dict[str, list[dict[str, str]]]:
    if not SAMPLES_DIR.exists():
        return {"samples": []}

    allowed_exts = {".stl", ".step", ".stp"}
    items: list[dict[str, str]] = []
    for entry in sorted(SAMPLES_DIR.iterdir(), key=lambda p: p.name.lower()):
        if not entry.is_file() or entry.suffix.lower() not in allowed_exts:
            continue
        meta = (
            _SAMPLE_METADATA.get(entry.name)
            or _SAMPLE_METADATA_BY_STEM.get(entry.stem)
            or _infer_sample_metadata(entry.name)
        )
        kind = "STL" if entry.suffix.lower() == ".stl" else "STEP"
        # The type comes first: narrow menus cut off the end, and only STEP parts can be repaired
        items.append({"filename": entry.name, **meta, "label": f"{kind} · {meta['label']}"})
    items.sort(key=lambda item: item["label"].startswith("STL"))
    return {"samples": items}


@app.get("/api/samples/{filename}")
async def get_sample(filename: str) -> FileResponse:
    if not SAMPLES_DIR.exists():
        raise HTTPException(status_code=404, detail="sample_parts directory not found.")

    samples_root = SAMPLES_DIR.resolve()
    candidate = (samples_root / filename).resolve()

    if candidate.parent != samples_root or not candidate.is_file():
        raise HTTPException(status_code=404, detail=f"Sample file '{filename}' not found.")

    if candidate.suffix.lower() not in {".stl", ".step", ".stp"}:
        raise HTTPException(status_code=400, detail="Only .stl, .step, and .stp sample files are allowed.")

    return FileResponse(path=candidate, filename=candidate.name)


def _get_cached(mesh_id: str) -> dict[str, Any]:
    """Return a loaded part and mark it as recently used."""
    with _CACHE_LOCK:
        cached = MESH_CACHE.get(mesh_id)
        if cached is None:
            raise HTTPException(
                status_code=404,
                detail="Cached mesh not found or evicted. Please re-upload the CAD file.",
            )
        MESH_CACHE.move_to_end(mesh_id)
        return cached


def _add_to_cache(entry: dict[str, Any]) -> str:
    """Store a part, dropping the least recently used ones, and return its new id."""
    with _CACHE_LOCK:
        while len(MESH_CACHE) >= MAX_CACHE:
            MESH_CACHE.popitem(last=False)
            gc.collect()
        mesh_id = uuid.uuid4().hex
        MESH_CACHE[mesh_id] = entry
        return mesh_id


def _read_upload(file: UploadFile) -> bytes:
    if file.size is not None and file.size > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(
            status_code=413, detail=f"This file is too large. The limit is {MAX_UPLOAD_MB} MB."
        )
    return file.file.read()


@app.post("/api/upload", response_model=UploadResponse)
def upload_part(file: UploadFile = File(...)) -> UploadResponse:
    file_bytes = _read_upload(file)
    filename = file.filename or "uploaded_part.stl"

    # Same bytes give the same mesh, so a part that is still cached need not be loaded again
    content_key = (Path(filename).suffix.lower(), hashlib.sha256(file_bytes).digest())
    with _CACHE_LOCK:
        mesh = next(
            (c["mesh"] for c in MESH_CACHE.values() if c.get("content_key") == content_key), None
        )
    with _KERNEL_LOCK:
        if mesh is None:
            try:
                mesh = load_cad_mesh(file_bytes=file_bytes, filename=filename)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        summary = {
            "bounding_box_mm": [round(float(v), 2) for v in mesh.extents],
            "volume_cm3": round(float(abs(mesh.volume)) / 1000.0, 6),
            "surface_area_cm2": round(float(mesh.area) / 100.0, 3),
            "triangle_count": int(len(mesh.faces)),
            "mesh": prepare_mesh_payload(mesh),
        }

    step_bytes = file_bytes if Path(filename).suffix.lower() in {".step", ".stp"} else None

    mesh_id = _add_to_cache(
        {
            "content_key": content_key,
            "filename": filename,
            "mesh": mesh,
            "step_bytes": step_bytes,
        }
    )
    return UploadResponse(mesh_id=mesh_id, filename=filename, **summary)


@app.get("/api/download-step/{mesh_id}")
async def download_step(mesh_id: str) -> Response:
    cached = _get_cached(mesh_id)
    step_bytes = cached.get("step_bytes")
    if not step_bytes:
        raise HTTPException(
            status_code=404,
            detail="No STEP bytes available for this mesh.",
        )
    filename = cached["filename"]
    download_name = filename if filename.startswith("patched_") else f"patched_{filename}"
    return Response(
        content=step_bytes,
        media_type="application/step",
        # Percent-encoded, since a header cannot carry most non-English characters
        headers={"Content-Disposition": f"attachment; filename*=utf-8''{quote(download_name)}"},
    )


@app.post("/api/analyze", response_model=AnalyzeResponse)
def analyze(req: AnalyzeByIdRequest) -> AnalyzeResponse:
    profile = PROFILES_BY_ID.get(req.process_id)
    if profile is None:
        raise HTTPException(status_code=404, detail=f"Unknown process_id: '{req.process_id}'.")

    cached = _get_cached(req.mesh_id)
    filename = cached["filename"]
    cached_mesh = cached["mesh"]

    try:
        with _KERNEL_LOCK:
            return analyze_trimesh(
                mesh=cached_mesh,
                filename=filename,
                profile=profile,
                overrides=req.overrides,
            )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/analyze-file", response_model=AnalyzeResponse)
def analyze_file(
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

    file_bytes = _read_upload(file)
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
def shootout(req: ShootoutRequest) -> ShootoutResponse:
    cached = _get_cached(req.mesh_id)
    filename = cached["filename"]
    cached_mesh = cached["mesh"]

    try:
        with _KERNEL_LOCK:
            return run_process_shootout(
                mesh=cached_mesh,
                filename=filename,
                profiles=PROFILES_LIST,
            )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _client_ip(request: Request) -> str:
    if TRUST_PROXY:
        # Only the last entry is the proxy's own; visitors can put anything in the ones before it
        address = request.headers.get("x-forwarded-for", "").split(",")[-1].strip()
        if address.count(":") == 1:  # IPv4 with a port
            address = address.split(":")[0]
        if address:
            return address
    return (request.client.host if request.client else None) or "unknown"


def _check_ai_rate_limit(request: Request) -> None:
    """Limit AI reviews per hour for each visitor, in memory."""
    client_ip = _client_ip(request)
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
    return _add_to_cache(
        {"filename": filename, "mesh": patched_mesh, "step_bytes": patched_step_bytes}
    )


def _review_key(req: AIReviewRequest, mesh: trimesh.Trimesh, step_bytes: Optional[bytes]) -> str:
    """Identify everything that decides a review's content."""
    question = [
        req.process_id,
        req.overrides.model_dump() if req.overrides else None,
        (req.user_notes or "").strip(),
        get_model_name(req.mode),
    ]
    digest = hashlib.sha256(json.dumps(question).encode())
    digest.update(step_bytes or b"no step")
    digest.update(mesh.vertices.tobytes())
    return digest.hexdigest()


def _save_review(key: str, review: AIReviewResponse) -> None:
    with _CACHE_LOCK:
        patch = review.verified_patch
        entry = dict(MESH_CACHE[patch.patched_mesh_id]) if patch else None
        _REVIEW_CACHE[key] = (review, entry)
        while len(_REVIEW_CACHE) > MAX_REVIEWS:
            _REVIEW_CACHE.popitem(last=False)


def _reuse_review(review: AIReviewResponse, patch_entry: Optional[dict[str, Any]]) -> AIReviewResponse:
    """Return a saved review, loading its patched part again in case it was dropped meanwhile."""
    if review.verified_patch is None or patch_entry is None:
        return review
    patch = review.verified_patch.model_copy(update={"patched_mesh_id": _add_to_cache(patch_entry)})
    return review.model_copy(update={"verified_patch": patch})


ReportProgress = Callable[[dict[str, Any]], None]


def _prepare_review(
    req: AIReviewRequest, request: Request
) -> Callable[[ReportProgress], AIReviewResponse]:
    """Check the request and the visitor's limit now; the returned function does the slow part."""
    if req.process_id not in PROFILES_BY_ID:
        raise HTTPException(status_code=404, detail=f"Unknown process_id: '{req.process_id}'.")

    cached = _get_cached(req.mesh_id)
    filename = cached["filename"]
    # A review takes a while: it gets its own copy so other requests can use the part meanwhile
    with _KERNEL_LOCK:
        cached_mesh = cached["mesh"].copy()
    step_bytes = cached.get("step_bytes")
    review_key = _review_key(req, cached_mesh, step_bytes)
    if req.mode == "cloud":
        with _CACHE_LOCK:
            saved = _REVIEW_CACHE.get(review_key)
        if saved is not None:
            return lambda _report_progress: _reuse_review(*saved)

    # Counted only once the request is valid, so a reloaded part does not use up a review
    _check_ai_rate_limit(request)

    def run(report_progress: ReportProgress) -> AIReviewResponse:
        review = run_ai_review_board(
            mesh=cached_mesh,
            filename=filename,
            process_id=req.process_id,
            profiles_by_id=PROFILES_BY_ID,
            overrides=req.overrides,
            mode=req.mode,
            user_notes=req.user_notes,
            step_bytes=step_bytes,
            register_patched_mesh=_register_patched_mesh,
            report_progress=report_progress,
        )
        # A fix that only ran out of time can work on the next try, so that review is not reused
        timed_out = any(attempt.reason == TOO_SLOW for attempt in review.fix_attempts)
        if req.mode == "cloud" and not timed_out:
            _save_review(review_key, review)
        return review

    return run


@app.post("/api/ai-review", response_model=AIReviewResponse)
def ai_review(req: AIReviewRequest, request: Request) -> AIReviewResponse:
    run = _prepare_review(req, request)
    try:
        return run(lambda _event: None)
    except LLMClientError as exc:
        status_code = 503 if req.mode == "local" else 502
        raise HTTPException(status_code=status_code, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/ai-review/stream")
def ai_review_stream(req: AIReviewRequest, request: Request) -> StreamingResponse:
    """Same review, reporting each step as it happens (server-sent events)."""
    run = _prepare_review(req, request)
    events: queue.SimpleQueue[dict[str, Any]] = queue.SimpleQueue()

    def work() -> None:
        try:
            review = run(lambda event: events.put({"type": "progress", **event}))
            events.put({"type": "result", "review": review.model_dump(mode="json")})
        except (LLMClientError, ValueError) as exc:
            events.put({"type": "error", "detail": str(exc)})
        except Exception as exc:
            print(f"[AI REVIEW] failed: {exc!r}", flush=True)
            events.put({"type": "error", "detail": "The AI review stopped unexpectedly."})

    def stream() -> Iterator[str]:
        threading.Thread(target=work, daemon=True).start()
        while True:
            try:
                event = events.get(timeout=STREAM_PING_SECONDS)
            except queue.Empty:
                # Keeps proxies from closing a connection that looks idle
                yield ": still working\n\n"
                continue
            yield f"data: {json.dumps(event)}\n\n"
            if event["type"] != "progress":
                return

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


if STATIC_DIR.exists():
    app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")
