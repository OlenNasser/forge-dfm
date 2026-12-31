#!/usr/bin/env python3
"""Rebuild the server-free demo from a ForgeDFM checkout.

    <repo>/.venv/bin/python build_demo.py <repo> [--work DIR] [--fresh]

Needs Ollama with the forge-dfm-local model, plus Node/npm. Finished AI reviews are kept in the
work directory, so an interrupted run resumes where it stopped. demo.js and README.md are written
by hand and are left alone.
"""
import argparse, hashlib, json, pickle, re, shutil, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("repo", type=Path)
ap.add_argument("--work", type=Path, default=Path(tempfile.gettempdir()) / "forgedfm-demo-build")
ap.add_argument("--fresh", action="store_true", help="run every AI review again")
args = ap.parse_args()
REPO, WORK = args.repo.resolve(), args.work.resolve()
OUT = Path(__file__).resolve().parent
DATA = OUT / "data"
sys.dont_write_bytecode = True
sys.path.insert(0, str(REPO))

from fastapi.testclient import TestClient
from backend.app import main
from backend.app.agents.orchestrator import run_ai_review_board
from backend.app.schemas import CustomOverrides

client = TestClient(main.app)
client.__enter__()  # runs the app's startup, which loads the process profiles
# The sliders whose value the UI sends under another name (buildOverridesPayload in app.js)
RENAMED = {"endmill_diameter_mm": "tool_diameter_mm", "max_side_actions": "allowed_slides",
           "circumscribing_circle_mm": "max_ccd_mm", "max_wall_thickness_ratio": "max_wall_ratio"}
DIRECT = """min_wall_mm max_wall_mm max_overhang_deg min_draft_deg tool_diameter_mm max_cut_depth_mm
    max_setups max_tilt_angle_deg nozzle_diameter_mm layer_height_mm build_plate_xy_mm
    shore_hardness_a min_escape_hole_mm min_internal_corner_radius_mm""".split()


def get(url):
    r = client.get(url)
    r.raise_for_status()
    return r.json()


def post(url, **kw):
    r = client.post(url, **kw)
    r.raise_for_status()
    return r.json()


def default_overrides(profile):
    """What the UI sends for a process when nothing has been touched."""
    out = {"build_axis": "AUTO", "flip_part": False}
    if profile.get("supports_flips"):
        out["allow_flips"] = True
    for slider in profile.get("customizable_sliders") or []:
        key, value = slider["key"], slider["default"]
        if key == "max_pocket_depth_to_width_ratio":
            out["max_tongue_ratio" if profile["id"] == "aluminum_extrusion" else "max_tool_reach_ratio"] = value
        elif key in RENAMED:
            out[RENAMED[key]] = value
        elif key in DIRECT:
            out[key] = value
    return out


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, separators=(",", ":")))


def keep_mesh(mesh):
    """Save each distinct mesh once; return its name."""
    name = hashlib.sha1((mesh["vertices_b64"] + mesh["faces_b64"]).encode()).hexdigest()[:12]
    write(DATA / "mesh" / f"{name}.json", mesh)
    return name


def checks(mesh_id):
    """Analysis for every process at default settings, and the shootout."""
    analyze = {}
    for pid, overrides in defaults.items():
        res = post("/api/analyze", json={"mesh_id": mesh_id, "process_id": pid, "overrides": overrides})
        analyze[pid] = {"report": res["report"], "mesh": keep_mesh(res["mesh"])}
    return {"analyze": analyze, "shootout": post("/api/shootout", json={"mesh_id": mesh_id})}


def review(job):
    stem, pid, mesh, step = job
    saved = WORK / "reviews" / f"{stem}__{pid}.pkl"
    if saved.exists() and not args.fresh:
        return
    for attempt in range(1, 4):
        events, patch = [], {}

        def register(patched_mesh, step_bytes, filename):
            patch.update(mesh=patched_mesh, step=step_bytes)
            return "patched"

        try:
            started = time.time()
            result = run_ai_review_board(
                mesh=mesh.copy(), filename=f"{stem}.step", process_id=pid,
                profiles_by_id=main.PROFILES_BY_ID, overrides=CustomOverrides(**defaults[pid]),
                mode="local", step_bytes=step, register_patched_mesh=register,
                report_progress=lambda e: events.append({"type": "progress", **e}))
            saved.write_bytes(pickle.dumps((events, result.model_dump(mode="json"), patch or None)))
            print(f"review {stem} {pid}: {time.time() - started:.0f}s", flush=True)
            return
        except Exception as exc:
            print(f"review {stem} {pid} attempt {attempt} failed: {exc!r}", flush=True)
    failures.append(f"{stem} {pid}")


# --- data ---------------------------------------------------------------------
shutil.rmtree(DATA, ignore_errors=True)
(WORK / "reviews").mkdir(parents=True, exist_ok=True)
profiles = get("/api/profiles")
samples = get("/api/samples")
write(DATA / "profiles.json", profiles)
write(DATA / "samples.json", samples)
defaults = {p["id"]: default_overrides(p) for p in profiles["profiles"]}
assert len(defaults) == 9, "the app returned no process profiles"
write(DATA / "defaults.json", defaults)

parts, jobs, failures = {}, [], []
for sample in samples["samples"]:
    filename = sample["filename"]
    stem = Path(filename).stem
    step = (REPO / "sample_parts" / filename).read_bytes()
    upload = post("/api/upload", files={"file": (filename, step)})
    mesh_id = upload.pop("mesh_id")
    mesh = main.MESH_CACHE[mesh_id]["mesh"].copy()
    upload["mesh"] = keep_mesh(upload["mesh"])
    parts[stem] = {"upload": upload, **checks(mesh_id), "reviews": {}}
    jobs += [(stem, pid, mesh, step) for pid in defaults]
    print("checked", stem, flush=True)

with ThreadPoolExecutor(2) as pool:
    list(pool.map(review, jobs))

patched = {}  # STEP content (without its dated header) -> key
for stem, pid, *_ in jobs:
    saved = WORK / "reviews" / f"{stem}__{pid}.pkl"
    if not saved.exists():
        continue
    events, result, patch = pickle.loads(saved.read_bytes())
    if result.get("verified_patch"):
        body = patch["step"].split(b"DATA;", 1)[-1]
        digest = hashlib.sha1(stem.encode() + body).hexdigest()[:8]
        key = patched.get(digest)
        if key is None:
            key = patched[digest] = f"patched_{stem}-{digest}"
            (DATA / "patched").mkdir(parents=True, exist_ok=True)
            (DATA / "patched" / f"{key}.step").write_bytes(patch["step"])
            mesh_id = main._register_patched_mesh(patch["mesh"], patch["step"], f"{stem}.step")
            write(DATA / "parts" / f"{key}.json", checks(mesh_id))
        result["verified_patch"]["patched_mesh_id"] = key
    parts[stem]["reviews"][pid] = {"events": events, "review": result}
for stem, part in parts.items():
    write(DATA / "parts" / f"{stem}.json", part)
print("patched parts:", len(patched), "failed reviews:", failures, flush=True)


# --- site files ---------------------------------------------------------------
def edit(text, old, new, count=1):
    found = text.count(old)
    if found != count:
        sys.exit(f"build_demo: expected {count} of {old!r}, found {found}")
    return text.replace(old, new)


html = (REPO / "static" / "index.html").read_text()
js = (REPO / "static" / "app.js").read_text()
shutil.copy(REPO / "static" / "cad-controls.js", OUT / "cad-controls.js")

js = edit(js, 'from "/cad-controls.js?v=17"', 'from "./cad-controls.js"')
js = edit(js, 'inferenceMode: "cloud", // "cloud" | "local"', 'inferenceMode: "local", // the demo\'s saved reviews are local')
js = edit(js, 'el.uploadBtn.addEventListener("click", () => el.cadFileInput.click());',
          'el.uploadBtn.addEventListener("click", () => window.demo.onlySamples());')
js, n = re.subn(r'(setDropHint\(false\);\n)    const file = e\.dataTransfer\?\.files\?\.\[0\];.*?uploadCadFile\(file\);\n',
                r'\1    window.demo.onlySamples();\n', js, flags=re.S)
assert n == 1
js = edit(js, 'window.location.href = `/api/download-step/${encodeURIComponent(vp.patched_mesh_id)}`;',
          'window.demo.download(vp.patched_mesh_id);')
js = edit(js, "Open a .STL or .STEP file, or pick a sample part first.", "Pick a sample part first.")
(OUT / "app.js").write_text(js)

start = html.index('  <script src="https://cdn.tailwindcss.com">')
end = html.index('  <script type="importmap">')
config = html[html.index("    // Every colour is a variable", start):html.index("  </script>", html.index("tailwind.config", start))]
theme_script = html[html.index("  <script>", start):html.index("    // Every colour is a variable", start)] + "  </script>\n"
html = html[:start] + theme_script + html[end:]
html, n = re.subn(r'"three": "https://unpkg\.com[^"]*",\s*"three/addons/": "https://unpkg\.com[^"]*"',
                  '"three": "./vendor/three.module.js"', html)
assert n == 1
# The Tailwind CDN added its styles at the end of <head>, so the built file goes there too
html = edit(html, "</head>", '  <link rel="stylesheet" href="vendor/tailwind.css" />\n</head>')
html = edit(html, '<script type="module" src="/app.js?v=19"></script>',
            '<script src="demo.js"></script>\n  <script type="module" src="app.js"></script>')
html = edit(html, 'aria-label="Inference Mode"', 'aria-label="Inference Mode"\n        style="display: none"')
html, n = re.subn(r'(<span id="inferenceModeBadge" class="[^"]*)text-sky-400([^"]*">)Cloud Mode<', r'\1text-emerald-400\2Air-Gapped Local<', html)
assert n == 1
html = edit(html, "Drop a .STL or .STEP part here", "Try a sample part")
html = edit(html, "Or choose a benchmark part from", "Choose a benchmark part from")
html = edit(html, "Drop to open part", "This demo opens the sample parts only")
html = edit(html, '<!-- Cloud vs Air-Gapped Local Mode Pill Toggle -->\n    <div class="flex items-center gap-2 shrink-0">',
            '<!-- Demo label and theme -->\n    <div class="flex items-center gap-2 shrink-0">\n'
            '      <span class="px-2 py-0.5 rounded-full text-[11px] font-semibold uppercase tracking-wider bg-amber-500/15 text-amber-300 border border-amber-500/40">Demo</span>')
html, n = re.subn(r'placeholder="e\.g\., 500 units, aluminum or plastic"', 'disabled\n            placeholder="Custom notes need the full app"', html)
assert n == 1
html, n = re.subn(r'(<span id="runAiReviewBtnLabel">Run 3-Agent AI Review</span>\s*</button>\n)',
                  r'\1          <p class="text-[11px] text-slate-400 leading-relaxed">This is a saved review from the real app, made by our trained offline model. It replays here; nothing runs live.</p>\n', html)
assert n == 1
(OUT / "index.html").write_text(html)
(OUT / ".nojekyll").write_text("")

# --- vendor -------------------------------------------------------------------
npm = WORK / "npm"
npm.mkdir(parents=True, exist_ok=True)
subprocess.run(["npm", "install", "--prefix", str(npm), "--no-audit", "--no-fund", "--silent",
                "three@0.170.0", "tailwindcss@3.4"], check=True)
vendor = OUT / "vendor"
vendor.mkdir(exist_ok=True)
shutil.copy(npm / "node_modules/three/build/three.module.js", vendor / "three.module.js")
shutil.copy(npm / "node_modules/three/LICENSE", vendor / "three.LICENSE")
content = json.dumps([str(OUT / f) for f in ("index.html", "app.js", "demo.js")])
(npm / "tailwind.config.js").write_text(
    config.replace("tailwind.config =", "module.exports =") + f"\nmodule.exports.content = {content};\n")
(npm / "in.css").write_text("@tailwind base;\n@tailwind components;\n@tailwind utilities;\n")
subprocess.run([str(npm / "node_modules/.bin/tailwindcss"), "-c", str(npm / "tailwind.config.js"),
                "-i", str(npm / "in.css"), "-o", str(vendor / "tailwind.css"), "--minify"], check=True)
print("done")
sys.exit(1 if failures else 0)
