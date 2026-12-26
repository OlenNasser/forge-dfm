"""Make examples for fine-tuning the air-gapped model: the app's own prompts with checked answers.

For each random part, the review board runs as usual. The local model drafts every answer with extra
guidance that the app never sends: what the geometry kernel measured, and which claims are not
allowed. An answer is kept only if it passes checks against facts the app knows, and automatic fixes
must have worked on the real part. The saved prompt is the app's normal one, without the guidance,
so training teaches the model to answer that way by itself.

The parts of the benchmarks are never used, so before/after results stay fair.

    .venv/bin/python scripts/generate_training_data.py --parts 520 --workers 5
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import random
import re
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable

import cadquery as cq

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from benchmark_ai_fixes import PARTS, block, pocket, tube  # noqa: E402
from benchmark_reviews import CLAIMS_A_TEST, DOLLARS, FORBIDDEN, SAYS_NO_TEST, invented_defects, numbers, texts, wrong_per_part  # noqa: E402
from openai import OpenAI, OpenAIError  # noqa: E402

from backend.app.agents import orchestrator  # noqa: E402
from backend.app.agents.llm_client import LLMClientError, _extract_json_dict, get_model_name, local_prompt  # noqa: E402
from backend.app.kernel.engine import analyze_trimesh  # noqa: E402
from backend.app.kernel.loader import load_cad_mesh  # noqa: E402
from backend.app.schemas import CustomOverrides, GeometryReport  # noqa: E402

OUT = ROOT / "training"
TRIES = 3
Shape = cq.Workplane

# ---------------------------------------------------------------- random parts


def _r(rng: random.Random, low: float, high: float, step: float = 0.5) -> float:
    return round(rng.uniform(low, high) / step) * step


def pocketed_block(rng: random.Random) -> Shape:
    x, y, z = _r(rng, 45, 140, 1), _r(rng, 35, 100, 1), _r(rng, 12, 45, 1)
    part = pocket(block(x, y, z), _r(rng, 12, x - 12), _r(rng, 10, y - 10), _r(rng, 4, z - 3))
    return part.edges("|Z").fillet(_r(rng, 2, 4)) if rng.random() < 0.25 else part


def twin_pockets(rng: random.Random) -> Shape:
    x, y, z = _r(rng, 90, 150, 1), _r(rng, 40, 80, 1), _r(rng, 15, 35, 1)
    w = _r(rng, 12, x / 2 - 12)
    part = pocket(block(x, y, z), w, _r(rng, 12, y - 12), _r(rng, 4, z - 4), (-x / 4, 0))
    return pocket(part, w, _r(rng, 12, y - 12), _r(rng, 4, z - 4), (x / 4, 0))


def plate(rng: random.Random) -> Shape:
    x, y, z = _r(rng, 50, 160, 1), _r(rng, 40, 110, 1), _r(rng, 3, 14)
    return (
        block(x, y, z).faces(">Z").workplane()
        .rect(x - 18, y - 18, forConstruction=True).vertices().hole(_r(rng, 3.5, 9))
    )


def tray(rng: random.Random) -> Shape:
    x, y, z = _r(rng, 50, 130, 1), _r(rng, 40, 90, 1), _r(rng, 12, 45, 1)
    wall = _r(rng, 1, 5)
    part = tube(x, y, z, wall)
    if rng.random() < 0.4:
        part = part.union(cq.Workplane().circle(_r(rng, 3, 6)).extrude(z * 0.8))
    return part


def cup(rng: random.Random) -> Shape:
    radius, height, wall = _r(rng, 14, 45), _r(rng, 15, 60, 1), _r(rng, 1.5, 4.5)
    return cq.Workplane().circle(radius).extrude(height).cut(
        cq.Workplane().circle(radius - wall).extrude(height).translate((0, 0, wall))
    )


def l_bracket(rng: random.Random) -> Shape:
    x, y, t, h = _r(rng, 35, 90, 1), _r(rng, 25, 60, 1), _r(rng, 2.5, 10), _r(rng, 25, 70, 1)
    part = block(x, y, t).union(block(t, y, h).translate((-x / 2 + t / 2, 0, 0)))
    return part.cut(cq.Workplane().center(x / 5, 0).circle(_r(rng, 2, 5)).extrude(t))


def stepped_hub(rng: random.Random) -> Shape:
    base, hub = _r(rng, 22, 50), _r(rng, 9, 18)
    part = cq.Workplane().circle(base).extrude(_r(rng, 5, 14)).union(cq.Workplane().circle(hub).extrude(_r(rng, 20, 55)))
    return part.faces(">Z").workplane().hole(_r(rng, 6, hub * 2 - 6))


def rail(rng: random.Random) -> Shape:
    """U or T profile with one cross-section along Z, sometimes with a hole across it."""
    w, h, t, length = _r(rng, 25, 70, 1), _r(rng, 20, 60, 1), _r(rng, 2, 6), _r(rng, 80, 220, 5)
    if rng.random() < 0.5:
        part = block(w, h, length).cut(block(w - 2 * t, h - t, length).translate((0, t / 2, 0)))
    else:
        part = block(w, t, length).union(block(t, h, length).translate((0, h / 2, 0)))
    if rng.random() < 0.5:
        part = part.cut(cq.Workplane("XZ").center(0, length / 2).circle(_r(rng, 2, t + 2)).extrude(300, both=True))
    return part


def mushroom(rng: random.Random) -> Shape:
    """A wide top on a narrow stem: overhangs for printing, an undercut for molds."""
    stem, cap = _r(rng, 6, 14), _r(rng, 20, 45)
    height = _r(rng, 15, 50, 1)
    return cq.Workplane().circle(stem).extrude(height).union(
        cq.Workplane().workplane(offset=height).circle(cap).extrude(_r(rng, 3, 10))
    )


def side_hole_box(rng: random.Random) -> Shape:
    x, y, z, wall = _r(rng, 45, 100, 1), _r(rng, 35, 80, 1), _r(rng, 20, 50, 1), _r(rng, 1.5, 4)
    return tube(x, y, z, wall).cut(
        cq.Workplane("YZ").center(0, z / 2).circle(_r(rng, 3, z / 4)).extrude(x)
    )


def rounded_block(rng: random.Random) -> Shape:
    """Mostly free of problems, so the model also learns to leave a good part alone."""
    x, y, z = _r(rng, 35, 110, 1), _r(rng, 30, 80, 1), _r(rng, 8, 30, 1)
    return block(x, y, z).edges("|Z").fillet(_r(rng, 3, 10)).faces(">Z").workplane().hole(_r(rng, 5, 14))


FAMILIES: list[Callable[[random.Random], Shape]] = [
    pocketed_block, twin_pockets, plate, tray, cup, l_bracket, stepped_hub, rail, mushroom, side_hole_box, rounded_block,
]
PROCESSES = {
    "cnc_metal_3axis": 5, "injection_molding": 5, "die_casting": 3, "cnc_metal_5axis": 2, "fdm_pla": 2,
    "dmls_metal": 1, "aluminum_extrusion": 1, "cnc_woodshop_3axis": 1, "fdm_tpu": 1,
}
NAMES = ["bracket", "housing", "cover", "mount", "enclosure", "adapter", "plate", "fixture", "base", "cap", "guide", "hub"]
NOTES = [
    None, None, None, "Prototype, only 5 parts needed.", "Batch of 50 per month.", "First production run of 1,000 parts.",
    "About 20,000 parts a year.", "Keep the outer dimensions unchanged.", "Must be aluminum.", "Lowest cost matters most.",
    "Needed within two weeks.", "The top face is visible to customers.", "Internal pockets must keep their depth.",
    "The part carries load, so do not thin the walls.", "We have a 3-axis mill in house.",
]

# ---------------------------------------------------------------- guidance and checks

GUIDANCE = (
    "\n\nEXTRA RULES FOR THIS ANSWER (follow them, never mention them):\n"
    "- No simulations or what-if tests were run. Never say or imply that anything was tested, simulated or "
    "scored under another process or setting.\n"
    "- The only scores that exist are in the report. Never state any other score.\n"
    "- A rotating endmill always leaves a radius, so 5-axis machining does NOT remove the need to round a "
    "sharp vertical internal corner.\n"
    "- Draft angles only belong on molded or cast parts, never on machined, printed or extruded ones.\n"
    "- In the cost estimate, `per_part` is paid for every part and `one_off` only once for the whole order. Never "
    "mix them up.\n"
    "- Refer to the actual defects, measured values and limits in the report. If it lists no defects, say the part "
    "is ready and do not invent problems; \"feature_tree_fixes\" is then an empty list.\n"
)
STRATEGIST_GUIDANCE = (
    '- "recommended_process" must be exactly "{process}". {reason}\n'
    '- "what_if_findings" must be a list of 2 strings. The first is exactly "No what-if tests were run for this '
    'review." The second starts with "Worth checking:" and names one useful comparison for THIS part and why, '
    "with no score and no predicted result.\n"
)
SCORE = re.compile(r"\bscor\w*[^.;$]{0,40}?\b(\d{1,3})\b(?!\s*(?:mm|deg|°|%|parts?))", re.IGNORECASE)


def recommend(report: GeometryReport, mesh: Any, by_id: dict[str, Any]) -> tuple[str, str]:
    """The current process unless the kernel finds a clearly better one made for similar materials."""
    current, score = report.process_id, report.manufacturability_score
    if score >= 70:
        return current, "The current process suits this part once the listed defects are fixed."
    groups = [{"cnc_metal_3axis", "cnc_metal_5axis", "die_casting", "dmls_metal", "aluminum_extrusion"},
              {"injection_molding", "fdm_pla"}]
    others = set().union(*(g for g in groups if current in g)) - {current}
    scores = {
        p: analyze_trimesh(mesh, "part.step", by_id[p], CustomOverrides(), include_mesh=False).report.manufacturability_score
        for p in sorted(others)
    }
    best = max(scores, key=lambda p: scores[p], default=current)
    if scores.get(best, 0) < score + 15:
        return current, "No other process for this kind of material suits the geometry clearly better."
    return best, "Its geometry limits suit this part clearly better than the current process does."


def expected_patch(report: GeometryReport) -> dict[str, Any]:
    """The automatic fix that the app's rules ask for."""
    limits = {d.defect_type: d.threshold_value for d in report.defects if d.threshold_value is not None}
    corner = limits.get("sharp_internal_corner")
    draft = limits.get("draft_angle") if report.process_id in orchestrator.MOLDED_PROCESS_IDS else None
    return {
        "patch_ops": [{"op": "fillet_internal_corners", "radius_mm": round(corner, 2)}] if corner else [],
        "patch_action": {"op": "add_draft", "angle_deg": round(min(5.0, draft + 0.5), 2)} if draft is not None else None,
    }


def problems(agent: str, answer: dict[str, Any], report: GeometryReport, scores: set[int]) -> list[str]:
    keys = {
        "strategist": ("recommended_process", "setup_plan", "orientation_advice", "what_if_findings"),
        "engineer": ("feature_tree_fixes",) if report.defects else (),  # a good part needs no fixes
        "critic": ("executive_verdict", "cost_driver_warning", "tradeoff_comparison", "priority_checklist"),
    }[agent]
    found = [f"missing {k}" for k in keys if not answer.get(k)]
    cost = report.cost_estimate.model_dump() if report.cost_estimate else None
    defects = {d.defect_type for d in report.defects}
    known = list(numbers(cost))
    found += [f"defect not in the report: {t}" for t in invented_defects(texts(answer), defects)]
    found += [f"not a per-part cost: {t}" for t in wrong_per_part(texts(answer), cost)]
    for text in texts(answer):
        if FORBIDDEN.search(text):
            found.append(f"forbidden: {text}")
        if re.search(r"\btested\b|\bsimulat|->|→", text, re.IGNORECASE) and not SAYS_NO_TEST.search(text):
            found.append(f"claims a test: {text}")
        found += [f"score {n}: {text}" for n in SCORE.findall(text) if int(n) not in scores]
        found += [
            f"dollars {d}: {text}" for d in DOLLARS.findall(text)
            if not any(abs(float(d.replace(",", "")) - k) <= max(0.51, 0.01 * k) for k in known)
        ]
    if agent == "strategist" and isinstance(answer.get("what_if_findings"), list):
        found += [f"claims a test: {t}" for t in texts(answer["what_if_findings"])
                  if CLAIMS_A_TEST.search(t) and not SAYS_NO_TEST.search(t)]
    if agent == "engineer":
        fixes = answer.get("feature_tree_fixes")
        if not isinstance(fixes, list) or not all(
            isinstance(f, dict) and all(f.get(k) for k in ("operation", "target_feature", "parameters", "rationale")) for f in fixes
        ):
            found.append("badly formed fixes")
        elif report.process_id not in orchestrator.MOLDED_PROCESS_IDS and any("draft" in str(f["operation"]).lower() for f in fixes):
            found.append("draft on a part that is not molded")
        elif any("flange face" in str(f["parameters"]) and "draft" not in str(f["operation"]).lower() for f in fixes):
            found.append("draft angle given for another operation")
    if agent == "critic" and not (isinstance(answer.get("priority_checklist"), list) and len(answer["priority_checklist"]) == 3):
        found.append("checklist is not three actions")
    return found


# ---------------------------------------------------------------- one part


class Rejected(RuntimeError):
    pass


def ask(prompt: str, temperature: float) -> dict[str, Any]:
    client = OpenAI(base_url="http://127.0.0.1:11434/v1", api_key="local", timeout=180, max_retries=0)
    reply = client.chat.completions.create(
        model=get_model_name("local"), messages=[{"role": "user", "content": prompt}], temperature=temperature,
        response_format={"type": "json_object"}, max_tokens=1500, reasoning_effort="none",
    )
    return _extract_json_dict(reply.choices[0].message.content or "")


def make_examples(seed: int, held_out: list[tuple[list[float], float]]) -> dict[str, Any]:
    rng = random.Random(seed)
    process_id = rng.choices(list(PROCESSES), list(PROCESSES.values()))[0]
    family = rng.choice(FAMILIES)
    settings: dict[str, Any] = {"build_axis": rng.choice(["AUTO", "Z", "Z"])}
    if process_id.startswith("cnc") and rng.random() < 0.5:
        settings["tool_diameter_mm"] = rng.choice([4, 5, 6, 8, 10, 12])
    if process_id in orchestrator.MOLDED_PROCESS_IDS and rng.random() < 0.5:
        settings["min_draft_deg"] = rng.choice([0.5, 1.5, 2, 2.5, 3])
    overrides = CustomOverrides(**settings)
    filename = f"{rng.choice(NAMES)}_{rng.choice(['v1', 'v2', 'rev_a', 'rev_b', 'final', str(rng.randint(10, 999))])}.step"
    profiles = json.loads((ROOT / "backend/app/data/process_profiles.json").read_text(encoding="utf-8"))
    by_id = {p["id"]: p for p in profiles["profiles"]}
    result: dict[str, Any] = {"seed": seed, "family": family.__name__, "process": process_id, "examples": [], "rejected": []}

    with contextlib.redirect_stdout(io.StringIO()):
        try:
            part = family(rng)
            if part.solids().size() != 1 or not part.val().isValid():
                raise Rejected("not one valid solid")
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "part.step"
                cq.exporters.export(part, str(path))
                step_bytes = path.read_bytes()
            mesh = load_cad_mesh(step_bytes, filename)
            report = analyze_trimesh(mesh, filename, by_id[process_id], overrides, include_mesh=False).report
            box = sorted(report.bounding_box_mm)
            for other_box, volume in held_out:
                if abs(report.volume_cm3 - volume) <= 0.02 * volume and all(abs(a - b) <= 1 for a, b in zip(box, other_box)):
                    raise Rejected("too close to a benchmark part")
            process, reason = recommend(report, mesh, by_id)
        except Rejected as exc:
            return {**result, "rejected": [str(exc)]}
        except Exception as exc:  # a random part may be impossible to build
            return {**result, "rejected": [f"part: {type(exc).__name__}: {exc}"]}

        patch = expected_patch(report)
        scores = {report.manufacturability_score, 100}
        pending: dict[str, dict[str, str]] = {}

        def answer(mode: str, system_prompt: str, user_prompt: str, **_: Any) -> dict[str, Any]:
            agent = next(a for a, n in (("strategist", "Agent 1"), ("engineer", "Agent 2"), ("critic", "Agent 3"))
                         if f"You are {n}" in system_prompt)
            guidance = GUIDANCE + (STRATEGIST_GUIDANCE.format(process=process, reason=reason) if agent == "strategist" else "")
            found: list[str] = []
            # The verified patch summary may cite the score after the fix
            allowed = scores | ({int(n) for n in re.findall(r"-> (\d+)\)", user_prompt)} if agent == "critic" else set())
            for attempt in range(TRIES):
                try:
                    draft = ask(local_prompt(system_prompt + guidance, user_prompt), 0.3 + 0.25 * attempt)
                except (LLMClientError, OpenAIError) as exc:
                    found = [f"{type(exc).__name__}"]
                    continue
                if agent == "strategist":
                    draft["recommended_process"] = process
                elif agent == "engineer":
                    draft = {"feature_tree_fixes": draft.get("feature_tree_fixes") if report.defects else [], **patch,
                             "patch_summary": str(draft.get("patch_summary") or "") if patch["patch_ops"] or patch["patch_action"] else ""}
                found = problems(agent, draft, report, allowed)
                if not found:
                    pending[agent] = {"prompt": local_prompt(system_prompt, user_prompt),
                                      "completion": json.dumps(draft, ensure_ascii=False)}
                    return draft
            result["rejected"].append(f"{agent}: {found[0][:300]}")
            raise Rejected(agent)

        orchestrator.generate_json = answer
        orchestrator.generate_json_with_tools = answer
        try:
            review = orchestrator.run_ai_review_board(
                mesh, filename, process_id, by_id, overrides, mode="local", user_notes=rng.choice(NOTES),
                step_bytes=step_bytes, register_patched_mesh=lambda *_: "patched",
            )
            if (patch["patch_ops"] or patch["patch_action"]) and review.verified_patch is None:
                pending.pop("engineer", None)  # the fix did not work on the real part, so do not teach it
                result["rejected"].append("engineer: fix not verified by the kernel")
        except Rejected:
            pass
        except Exception as exc:
            result["rejected"].append(f"board: {type(exc).__name__}: {exc}"[:300])
    result["examples"] = [{"agent": a, **e} for a, e in pending.items()]
    result["defects"] = sorted({d.defect_type for d in report.defects})
    result["recommended"] = process
    return result


def measure(name: str) -> tuple[list[float], float]:
    shape = PARTS[name][1]().val()
    box = shape.BoundingBox()
    return sorted([box.xlen, box.ylen, box.zlen]), shape.Volume() / 1000


DRAFT_VALUE = re.compile(
    r"(\d+(?:\.\d+)?)\s*(?:-?\s*deg\w*|°)[^.;,]{0,25}draft|draft[^.;]{0,40}?(\d+(?:\.\d+)?)\s*(?:deg|°)", re.IGNORECASE
)
MAX_EMPTY_SHARE = 0.15  # of the engineer's answers; "no fixes needed" is always the same text


def below_limit(example: dict[str, str]) -> bool:
    """Whether the written advice names a draft angle or corner radius too small to fix the defect."""
    start = example["prompt"].index("{", example["prompt"].index("BASELINE GEOMETRY REPORT:\n"))
    report = json.JSONDecoder().raw_decode(example["prompt"][start:])[0]
    limits = {d["defect_type"]: d["threshold_value"] or 0 for d in report["defects"]}
    answer = json.loads(example["completion"])
    for fix in answer.get("feature_tree_fixes") or []:
        value = re.search(r"\d+(?:\.\d+)?", str(fix["parameters"]))
        for word, defect in (("draft", "draft_angle"), ("fillet", "sharp_internal_corner")):
            if value and word in str(fix["operation"]).lower() and float(value[0]) < limits.get(defect, 0):
                return True
    return any(
        0 < float(a or b) < limits.get("draft_angle", 0) for text in texts(answer) for a, b in DRAFT_VALUE.findall(text)
    )


def build(name: str) -> None:
    """Choose the final examples from everything that was generated."""
    rows = sorted((json.loads(line) for line in (OUT / f"{name}_raw.jsonl").open(encoding="utf-8")), key=lambda r: r["seed"])
    examples = [e for row in rows for e in row["examples"]]
    unique = list({e["prompt"]: e for e in examples}.values())
    good = [e for e in unique if not below_limit(e)]
    empty = [e for e in good if e["agent"] == "engineer" and not json.loads(e["completion"])["feature_tree_fixes"]]
    fixes = sum(e["agent"] == "engineer" for e in good) - len(empty)
    surplus = {e["prompt"] for e in empty[int(fixes * MAX_EMPTY_SHARE / (1 - MAX_EMPTY_SHARE)) :]}
    final = [e for e in good if e["prompt"] not in surplus]
    random.Random(0).shuffle(final)
    with (OUT / f"{name}.jsonl").open("w", encoding="utf-8", newline="\n") as file:
        for e in final:
            file.write(json.dumps({"prompt": e["prompt"], "completion": e["completion"]}, ensure_ascii=False) + "\n")
    print(f"{len(final)} examples from {len(rows)} parts; left out {len(unique) - len(good)} with values below a limit "
          f"and {len(surplus)} repeated 'no fixes needed' answers")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parts", type=int, default=520)
    parser.add_argument("--first-seed", type=int, default=1)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--out", default="examples", help="file name inside training/")
    parser.add_argument("--build-only", action="store_true", help="only choose the final examples again")
    args = parser.parse_args()
    if args.build_only:
        build(args.out)
        return

    OUT.mkdir(exist_ok=True)
    log = OUT / f"{args.out}_raw.jsonl"
    done = {json.loads(line)["seed"] for line in log.open(encoding="utf-8")} if log.exists() else set()
    seeds = [s for s in range(args.first_seed, args.first_seed + args.parts) if s not in done]
    held_out = [measure(name) for name in PARTS]
    # Every part is written as soon as it is ready, so an interrupted run continues where it stopped
    with ProcessPoolExecutor(args.workers) as pool, log.open("a", encoding="utf-8") as file:
        for n, future in enumerate(as_completed([pool.submit(make_examples, s, held_out) for s in seeds]), 1):
            row = future.result()
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
            file.flush()
            if n % 20 == 0 or n == len(seeds):
                print(f"{n} of {len(seeds)} parts", flush=True)

    build(args.out)


if __name__ == "__main__":
    main()
