"""Measure how often the AI's automatic fix works on the first try, and how much retrying helps.

Uses the real model, so it costs money: spending stops at --max-cad for the run, and the app's own
daily and monthly caps still apply.

    .venv/Scripts/python.exe scripts/benchmark_ai_fixes.py --max-cad 1

The local model is free. Give each version a label to compare them, such as before and after training:

    .venv/bin/python scripts/benchmark_ai_fixes.py --local before --runs 3
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import multiprocessing
import os
import sys
import tempfile
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from pathlib import Path
from typing import Any, Callable

import cadquery as cq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.app.agents import budget  # noqa: E402
from backend.app.agents.llm_client import LLMClientError, get_model_name  # noqa: E402
from backend.app.agents.orchestrator import _fixable_defects, run_redesign_engineer  # noqa: E402
from backend.app.kernel.engine import analyze_trimesh  # noqa: E402
from backend.app.kernel.loader import load_cad_mesh  # noqa: E402
from backend.app.schemas import CustomOverrides  # noqa: E402

MAX_TRIES = 3  # the website itself uses one unless FORGEDFM_FIX_ATTEMPTS says otherwise
CNC, MOLD, CAST = "cnc_metal_3axis", "injection_molding", "die_casting"
Shape = cq.Workplane


def block(x: float, y: float, z: float) -> Shape:
    return cq.Workplane().box(x, y, z, centered=(True, True, False))


def pocket(part: Shape, w: float, h: float, depth: float, at: tuple[float, float] = (0, 0)) -> Shape:
    return part.faces(">Z").workplane(origin=(0, 0, 0)).center(*at).rect(w, h).cutBlind(-depth)


def tube(x: float, y: float, z: float, wall: float) -> Shape:
    """Open box with straight walls and a floor."""
    return pocket(block(x, y, z), x - 2 * wall, y - 2 * wall, z - wall)


# Chosen before any model was run on them. Some are meant to be hard: a pocket too narrow for the
# usual radius, several pocket sizes in one part, or walls where taper runs into another feature.
PARTS: dict[str, tuple[str, Callable[[], Shape]]] = {
    "wide pocket": (CNC, lambda: pocket(block(80, 60, 25), 50, 30, 12)),
    "square pocket": (CNC, lambda: pocket(block(50, 50, 20), 24, 24, 10)),
    "through window": (CNC, lambda: pocket(block(70, 50, 12), 40, 24, 12)),
    "two equal pockets": (CNC, lambda: pocket(pocket(block(90, 50, 20), 25, 30, 10, (-20, 0)), 25, 30, 10, (20, 0))),
    "wide and narrow pocket": (CNC, lambda: pocket(pocket(block(90, 50, 20), 30, 30, 10, (-22, 0)), 7, 30, 10, (22, 0))),
    "stepped pocket": (CNC, lambda: pocket(pocket(block(80, 60, 30), 50, 40, 8), 25, 20, 18)),
    "L-shaped pocket": (CNC, lambda: pocket(pocket(block(80, 80, 20), 50, 16, 10, (0, -17)), 16, 50, 10, (-17, 0))),
    "cross pocket": (CNC, lambda: pocket(pocket(block(80, 80, 20), 56, 14, 10), 14, 56, 10)),
    "8 mm slot": (CNC, lambda: pocket(block(70, 40, 20), 40, 8, 8)),
    "6 mm slot": (CNC, lambda: pocket(block(70, 40, 20), 40, 6, 6)),
    "pocket with island": (CNC, lambda: pocket(block(80, 60, 20), 56, 36, 10).union(block(16, 12, 20))),
    "triangular pocket": (CNC, lambda: block(70, 70, 20).faces(">Z").workplane().polygon(3, 50).cutBlind(-10)),
    "solid box": (MOLD, lambda: block(40, 30, 4)),
    "open tray": (MOLD, lambda: tube(80, 50, 20, 2.5)),
    "deep tray": (MOLD, lambda: tube(60, 40, 50, 2.0)),
    "round cup": (MOLD, lambda: cq.Workplane().circle(25).extrude(40).faces(">Z").workplane().circle(23).cutBlind(-38)),
    "tray with boss": (MOLD, lambda: tube(80, 50, 20, 2.5).union(cq.Workplane().circle(4).extrude(18))),
    "tray with ribs": (MOLD, lambda: tube(80, 50, 20, 2.5).union(block(2, 45.5, 14)).union(block(75.5, 2, 10))),
    "plate with holes": (MOLD, lambda: block(60, 40, 5).faces(">Z").workplane().rect(40, 20, forConstruction=True).vertices().hole(6)),
    "L bracket": (MOLD, lambda: block(50, 30, 3).union(block(3, 30, 35).translate((-23.5, 0, 0)))),
    "hexagonal cap": (MOLD, lambda: cq.Workplane().polygon(6, 50).extrude(20).faces(">Z").workplane().polygon(6, 44.2).cutBlind(-17.5)),
    "rounded tray": (MOLD, lambda: block(70, 45, 18).edges("|Z").fillet(8).cut(block(65, 40, 18).edges("|Z").fillet(5.5).translate((0, 0, 2.5)))),
    "cast housing": (CAST, lambda: tube(90, 60, 30, 4)),
    "cast stepped hub": (CAST, lambda: cq.Workplane().circle(30).extrude(8).union(cq.Workplane().circle(14).extrude(30)).faces(">Z").workplane().hole(12)),
}


# Stricter shop settings for some parts: a larger endmill, or the extra draft a textured mold needs
SETTINGS: dict[str, dict[str, float]] = {
    "square pocket": {"tool_diameter_mm": 8},
    "wide and narrow pocket": {"tool_diameter_mm": 8},
    "stepped pocket": {"tool_diameter_mm": 10},
    "cross pocket": {"tool_diameter_mm": 10},
    "pocket with island": {"tool_diameter_mm": 8},
    "8 mm slot": {"tool_diameter_mm": 6},
    "open tray": {"min_draft_deg": 3},
    "deep tray": {"min_draft_deg": 2},
    "tray with boss": {"min_draft_deg": 3},
    "L bracket": {"min_draft_deg": 3},
    "rounded tray": {"min_draft_deg": 2},
    "cast stepped hub": {"min_draft_deg": 3},
}


def local_model_digest(model: str) -> str:
    """Ollama's fingerprint of the weights, which shows that two results came from different models."""
    try:
        with urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=5) as resp:
            models = json.load(resp)["models"]
    except OSError:
        return ""
    return next((m["digest"] for m in models if m["name"].removesuffix(":latest") == model), "")


def make_step(name: str) -> bytes:
    """Build one of the test parts as a STEP file."""
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "part.step"
        part = PARTS[name][1]()
        if part.solids().size() != 1 or not part.val().isValid():
            raise ValueError(f"{name} is not one valid solid")
        cq.exporters.export(part, str(path))
        return path.read_bytes()


def run_part(name: str) -> dict[str, Any]:
    process_id = PARTS[name][0]
    profiles = json.loads((ROOT / "backend/app/data/process_profiles.json").read_text(encoding="utf-8"))
    profile = next(p for p in profiles["profiles"] if p["id"] == process_id)
    settings = SETTINGS.get(name, {})
    # Every part is modelled the way it would be machined or molded: no automatic orientation
    overrides = CustomOverrides(build_axis="Z", **settings)
    row: dict[str, Any] = {"part": name, "process": process_id, "settings": settings}
    with contextlib.redirect_stdout(io.StringIO()):
        step_bytes = make_step(name)
        mesh = load_cad_mesh(step_bytes, "part.step")
        baseline = analyze_trimesh(mesh, "part.step", profile, overrides, include_mesh=False).report
        row["targets"] = _fixable_defects(process_id, baseline)
        row["score"] = baseline.manufacturability_score
        if os.environ.get("BENCHMARK_DRY_RUN") or not row["targets"]:
            return row
        try:
            local = bool(os.environ.get("BENCHMARK_LOCAL"))
            loop = run_redesign_engineer(
                mesh, "part.step", profile, overrides, baseline, step_bytes,
                mode="local" if local else "cloud",
                max_attempts=1 if local else MAX_TRIES,  # one try, like the website
            ).loop
        except LLMClientError as exc:
            return {**row, "error": str(exc)}
    row["attempts"] = [a.model_dump() for a in loop.attempts]
    row["best_score"] = loop.best["patched_report"].manufacturability_score if loop.best else None
    return row


def _share_lock(lock: Any) -> None:
    budget._LOCK = lock  # one spending record for all worker processes


def summarize(rows: list[dict[str, Any]]) -> dict[str, int]:
    done = [r for r in rows if r.get("attempts")]

    def better(attempts: list[dict[str, Any]]) -> bool:
        return any(a["status"] == "verified" for a in attempts)

    def cleared(attempts: list[dict[str, Any]]) -> bool:
        return any(a["status"] == "verified" and not a["remaining"] for a in attempts)

    return {
        "parts": len(done),
        "improved_first_try": sum(better(r["attempts"][:1]) for r in done),
        "improved_with_retries": sum(better(r["attempts"]) for r in done),
        "cleared_first_try": sum(cleared(r["attempts"][:1]) for r in done),
        "cleared_with_retries": sum(cleared(r["attempts"]) for r in done),
        "retried": sum(len(r["attempts"]) > 1 for r in done),
    }


def write_report(rows: list[dict[str, Any]], model: str, cost: float, day: str) -> None:
    totals = summarize(rows)
    n = totals["parts"]
    share = lambda key: f"{totals[key]} of {n} ({100 * totals[key] / n:.0f}%)"  # noqa: E731
    lines = [
        "# How often do the AI's automatic fixes work?",
        "",
        f"Run on {day} with `{model}`, up to {MAX_TRIES} tries per part. "
        f"The run cost about CA${cost:.2f}.",
        "",
        "| Result | First try | With retries |",
        "| --- | --- | --- |",
        f"| Verified improvement | {share('improved_first_try')} | {share('improved_with_retries')} |",
        f"| Target issue completely gone | {share('cleared_first_try')} | {share('cleared_with_retries')} |",
        "",
        f"The AI retried {totals['retried']} parts. It turned "
        f"{totals['improved_with_retries'] - totals['improved_first_try']} failures into improvements and cleared the "
        f"issue on {totals['cleared_with_retries'] - totals['cleared_first_try']} more."
        " The website therefore makes a single try by default.",
        "",
        "A fix only counts when the geometry kernel rebuilt the part, checked it again and scored it "
        "better. The model's own opinion is never used.",
        "",
        "These are small generated parts, made for this test, with sharp pocket corners, walls "
        "without draft, or both. This is one run and the model varies between runs, so read the "
        "percentages as rough. They say nothing about issues the automatic fixer does not handle.",
        "",
        "| Part | Process | Stricter setting | Issue | Score | Tries |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        if not r.get("attempts"):
            continue
        tries = "<br>".join(f"{a['number']}. {a['fix']}: {a['status']}. {a['reason']}" for a in r["attempts"])
        setting = {"tool_diameter_mm": "{:g} mm endmill", "min_draft_deg": "{:g}° draft"}
        setting = ", ".join(setting[k].format(v) for k, v in r["settings"].items())
        score = f"{r['score']} to {r['best_score']}" if r["best_score"] is not None else f"{r['score']}, not improved"
        lines.append(f"| {r['part']} | {r['process']} | {setting} | {', '.join(r['targets'])} | {score} | {tries} |")
    skipped = [r["part"] for r in rows if not r.get("attempts")]
    if skipped:
        lines += ["", f"Not tested: {', '.join(skipped)}."]
    lines += ["", "Repeat it with `scripts/benchmark_ai_fixes.py`.", ""]
    (ROOT / "docs" / "BENCHMARK.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")
    data = {"date": day, "model": model, "cost_cad": round(cost, 3), "totals": totals, "parts": rows}
    (ROOT / "docs" / "benchmark.json").write_text(json.dumps(data, indent=1), encoding="utf-8", newline="\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-cad", type=float, default=1.0, help="most this run may spend")
    parser.add_argument("--only", nargs="*", help="run just these parts and write no report")
    parser.add_argument("--dry-run", action="store_true", help="only check the parts; no model, no cost")
    parser.add_argument("--rewrite", action="store_true", help="rebuild the report from saved results")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--local", metavar="LABEL", help="test the local model; saves docs/benchmark_local_LABEL.json")
    parser.add_argument("--runs", type=int, default=1, help="with --local, how often to repeat every part")
    args = parser.parse_args()

    if args.rewrite:
        saved = json.loads((ROOT / "docs" / "benchmark.json").read_text(encoding="utf-8"))
        write_report(saved["parts"], saved["model"], saved["cost_cad"], saved["date"])
        return

    spent_before = budget.spent_cad()[0]
    os.environ["FORGEDFM_AI_DAILY_CAD"] = str(min(budget.daily_cap_cad(), spent_before + args.max_cad))
    if args.dry_run:
        os.environ["BENCHMARK_DRY_RUN"] = "1"

    names = args.only or list(PARTS)
    if args.local:
        os.environ["BENCHMARK_LOCAL"] = "1"
        names = names * args.runs
    rows = []
    lock = multiprocessing.Lock()
    with ProcessPoolExecutor(args.workers, initializer=_share_lock, initargs=(lock,)) as pool:
        for row in pool.map(run_part, names):
            rows.append(row)
            tries = [f"{a['fix']}: {a['status']} ({a['reason']})" for a in row.get("attempts", [])]
            print(row["part"], row["targets"], row["score"], row.get("error") or tries, flush=True)

    if args.local:
        model = get_model_name("local")
        failed = sum("error" in r for r in rows)
        totals = {**summarize(rows), "model_errors": failed, "answers_asked": sum(bool(r["targets"]) for r in rows)}
        print(totals)
        if not args.only and not args.dry_run:
            data = {"date": date.today().isoformat(), "label": args.local, "model": model,
                    "model_digest": local_model_digest(model), "runs": args.runs, "totals": totals, "parts": rows}
            path = ROOT / "docs" / f"benchmark_local_{args.local}.json"
            path.write_text(json.dumps(data, indent=1), encoding="utf-8", newline="\n")
        return

    cost = budget.spent_cad()[0] - spent_before
    print(f"Cost: CA${cost:.3f}")
    if not args.dry_run:
        print(summarize(rows))
        if not args.only and any(r.get("attempts") for r in rows):
            write_report(rows, get_model_name("cloud"), cost, date.today().isoformat())


if __name__ == "__main__":
    main()
