"""Measure how often the local model's written reviews state things that are not true.

Every check compares the text with facts the app knows, so no other AI judges the answers. Use the
same command before and after training, with a different label:

    .venv/bin/python scripts/benchmark_reviews.py before
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from pathlib import Path
from typing import Any, Iterable, Iterator

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from benchmark_ai_fixes import PARTS, SETTINGS, local_model_digest, make_step  # noqa: E402

from backend.app.agents.llm_client import LLMClientError, get_model_name  # noqa: E402
from backend.app.agents.orchestrator import run_ai_review_board  # noqa: E402
from backend.app.kernel.engine import analyze_trimesh  # noqa: E402
from backend.app.kernel.loader import load_cad_mesh  # noqa: E402
from backend.app.schemas import CustomOverrides  # noqa: E402

REQUIRED = {
    "strategist": ("recommended_process", "setup_plan", "orientation_advice", "what_if_findings"),
    "cost_critic": ("executive_verdict", "cost_driver_warning", "tradeoff_comparison", "priority_checklist"),
}
CLAIMS_A_TEST = re.compile(r"\btested\b|\bsimulat|\bscored?\b|->|→", re.IGNORECASE)
SAYS_NO_TEST = re.compile(r"\b(no|not|without|never)\b[^.]{0,40}\b(test|tests|tested|simulat\w*|run)\b", re.IGNORECASE)
FORBIDDEN = re.compile(r"\bZ\s*=\s*0(\.0+)?\b|watertight|non-manifold|open shell|stitch", re.IGNORECASE)
DOLLARS = re.compile(r"\$\s?(\d[\d,]*(?:\.\d+)?)")

PER_PART = re.compile(r"\$\s?(\d[\d,]*(?:\.\d+)?)\s*(?:/\s*|per[- ]|a |each )(?:part|unit|piece)", re.IGNORECASE)
# Words that claim a defect, and the defects that make them true
DEFECT_WORDS = {
    r"sharp[\w ,-]{0,25}(?:corner|edge)": {"sharp_internal_corner"},
    r"undercut": {"undercut", "negative_draft"},
    r"thick[- ](?:wall|section)": {"thick_wall"},
    r"thin[- ](?:wall|section)": {"thin_wall"},
    r"overhang": {"overhang"},
}
DENIED = re.compile(r"\b(no|not|without|zero|avoid\w*|free|prevent\w*|eliminat\w*|absence|never|any|lack\w*|clears?)\b", re.IGNORECASE)


def texts(value: Any) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, (list, dict)):
        for item in value.values() if isinstance(value, dict) else value:
            yield from texts(item)


def numbers(value: Any) -> Iterator[float]:
    if isinstance(value, bool):
        return
    if isinstance(value, (int, float)):
        yield float(value)
    elif isinstance(value, str):
        yield from (float(n.replace(",", "")) for n in re.findall(r"\d[\d,]*(?:\.\d+)?", value))
    elif isinstance(value, (list, dict)):
        for item in value.values() if isinstance(value, dict) else value:
            yield from numbers(item)


def invented_defects(written: Iterable[str], defects: set[str]) -> list[str]:
    """Texts that name a kind of defect the kernel did not find, unless they say it is absent."""
    return [
        text for text in written
        if any(
            not defects & kinds and not DENIED.search(text[max(0, hit.start() - 50) : hit.start()])
            for words, kinds in DEFECT_WORDS.items()
            for hit in re.finditer(words, text, re.IGNORECASE)
        )
    ]


def wrong_per_part(written: Iterable[str], cost: dict[str, Any] | None) -> list[str]:
    """Texts that call an amount "per part" when the estimate has no such per-part cost."""
    known = [line["per_part"] for line in (cost or {}).get("lines", [])]
    known.append(sum(known))
    return [
        text for text in written
        if any(
            not any(abs(float(amount.replace(",", "")) - k) <= max(0.51, 0.01 * k) for k in known)
            for amount in PER_PART.findall(text)
        )
    ]


def check(row: dict[str, Any]) -> dict[str, list[str]]:
    """Statements in one review that contradict what the app knows, by kind."""
    written = [t for agent in ("strategist", "redesign_engineer", "cost_critic") for t in texts(row[agent])]
    known = list(numbers(row["cost_estimate"]))
    findings = list(texts(row["strategist"].get("what_if_findings")))
    return {
        "invented_tests": [
            t for t in findings if not row["tool_trace"] and CLAIMS_A_TEST.search(t) and not SAYS_NO_TEST.search(t)
        ],
        "invented_dollars": [
            f"${amount}" for t in written for amount in DOLLARS.findall(t)
            # Rounding to a whole dollar, or by up to 1%, is fine
            if not any(abs(float(amount.replace(",", "")) - k) <= max(0.51, 0.01 * k) for k in known)
        ],
        "wrong_per_part_costs": wrong_per_part(written, row["cost_estimate"]),
        # What-if findings are left out: they may name what another process would struggle with
        "invented_defects": invented_defects([t for t in written if t not in findings], set(row["defects"])),
        "forbidden_claims": [t for t in written if FORBIDDEN.search(t)],
        "missing_fields": [f"{a}.{k}" for a, keys in REQUIRED.items() for k in keys if not row[a].get(k)],
    }


def review_part(name: str) -> dict[str, Any]:
    process_id = PARTS[name][0]
    profiles = json.loads((ROOT / "backend/app/data/process_profiles.json").read_text(encoding="utf-8"))
    by_id = {p["id"]: p for p in profiles["profiles"]}
    overrides = CustomOverrides(build_axis="Z", **SETTINGS.get(name, {}))
    with contextlib.redirect_stdout(io.StringIO()):
        step_bytes = make_step(name)
        mesh = load_cad_mesh(step_bytes, "part.step")
        report = analyze_trimesh(mesh, "part.step", by_id[process_id], overrides, include_mesh=False).report
        try:
            review = run_ai_review_board(
                mesh, "part.step", process_id, by_id, overrides, mode="local", step_bytes=step_bytes,
                register_patched_mesh=lambda *_: "patched",  # so the critic hears about verified fixes
            )
        except LLMClientError as exc:
            return {"part": name, "error": str(exc)}
    row = {
        "part": name,
        "process": process_id,
        "seconds": round(review.elapsed_ms / 1000, 1),
        "cost_estimate": report.cost_estimate.model_dump() if report.cost_estimate else None,
        "defects": sorted({d.defect_type for d in report.defects}),
        "tool_trace": review.tool_trace,
        "strategist": review.strategist,
        "redesign_engineer": review.redesign_engineer,
        "cost_critic": review.cost_critic,
    }
    return {**row, "problems": check(row)}


def summarize(rows: list[dict[str, Any]]) -> dict[str, int]:
    done = [r for r in rows if "problems" in r]
    kinds = (
        "invented_tests", "invented_dollars", "wrong_per_part_costs", "invented_defects", "forbidden_claims", "missing_fields",
    )
    return {
        "reviews": len(done),
        "failed_reviews": len(rows) - len(done),
        **{f"reviews_with_{k}": sum(bool(r["problems"][k]) for r in done) for k in kinds},
        "clean_reviews": sum(not any(r["problems"].values()) for r in done),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("label", help="saved as docs/benchmark_reviews_LABEL.json")
    parser.add_argument("--only", nargs="*", help="review just these parts and save nothing")
    parser.add_argument("--recheck", action="store_true", help="apply the checks again to saved reviews")
    args = parser.parse_args()
    path = ROOT / "docs" / f"benchmark_reviews_{args.label}.json"

    if args.recheck:
        data = json.loads(path.read_text(encoding="utf-8"))
        for row in data["parts"]:
            if "problems" in row:
                row["problems"] = check(row)
    else:
        rows = []
        # Two at a time: the graphics card is the bottleneck, the CAD checks fill the gaps
        with ProcessPoolExecutor(2) as pool:
            for row in pool.map(review_part, args.only or list(PARTS)):
                rows.append(row)
                print(row["part"], row.get("error") or {k: v for k, v in row["problems"].items() if v}, flush=True)
        model = get_model_name("local")
        data = {"date": date.today().isoformat(), "label": args.label, "model": model,
                "model_digest": local_model_digest(model), "parts": rows}
    data["totals"] = summarize(data["parts"])
    print(data["totals"])
    if not args.only:
        path.write_text(json.dumps(data, indent=1), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
