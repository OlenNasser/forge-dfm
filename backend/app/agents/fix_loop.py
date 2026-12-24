"""Let the redesign agent learn from the geometry kernel: propose a fix, test it, try again.

Every attempt starts from the original part and is judged by the same deterministic checks as the
baseline, so the model can never talk its way past a bad fix. The best verified attempt wins.

Retries are off by default: in docs/BENCHMARK.md they cost more and fixed nothing extra.
Set FORGEDFM_FIX_ATTEMPTS=3 to allow them.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from backend.app.agents.llm_client import LLMClientError
from backend.app.schemas import AddDraftOp, FixAttempt, GeometryReport, PatchOp

MAX_ATTEMPTS_LIMIT = 5


def max_fix_attempts() -> int:
    raw = os.getenv("FORGEDFM_FIX_ATTEMPTS", "").strip()
    return min(MAX_ATTEMPTS_LIMIT, max(1, int(raw))) if raw else 1


def _describe(ops: list[PatchOp]) -> str:
    return " and ".join(
        f"Add {op.angle_deg:g}° draft"
        if isinstance(op, AddDraftOp)
        else f"Round sharp corners to R{op.radius_mm:g} mm"
        for op in ops
    )


@dataclass
class FixLoopResult:
    attempts: list[FixAttempt] = field(default_factory=list)
    best_ops: list[PatchOp] = field(default_factory=list)
    best: Optional[dict[str, Any]] = None  # patched_mesh, patched_step_bytes, patched_report


def run_fix_loop(
    first_ops: list[PatchOp],
    ask_again: Callable[[list[FixAttempt]], list[PatchOp]],
    evaluate: Callable[[list[PatchOp]], dict[str, Any]],
    fixable: Callable[[GeometryReport], list[str]],
    baseline: GeometryReport,
    max_attempts: int,
    on_attempt: Callable[[FixAttempt], None] = lambda _attempt: None,
) -> FixLoopResult:
    """Try fixes until nothing fixable is left, the model runs out of ideas, or attempts run out."""
    result = FixLoopResult()
    if not fixable(baseline):
        return result

    ops = first_ops
    tried: list[list[dict[str, Any]]] = []
    while True:
        attempt = FixAttempt(number=len(result.attempts) + 1, fix=_describe(ops), status="failed")
        gave_up = not ops and bool(tried)
        plain_ops = [op.model_dump() for op in ops]
        repeated = plain_ops in tried
        tried.append(plain_ops)

        if not ops:
            attempt.fix = "No fix"
            attempt.reason = "The model did not propose a usable fix."
        elif repeated:
            attempt.reason = "The model repeated a fix that was already tried."
        else:
            outcome = evaluate(ops)
            attempt.status, attempt.reason = outcome["status"], outcome["reason"]
            report = outcome.get("patched_report")
            if report is not None:
                attempt.score = report.manufacturability_score
                attempt.defects = len(report.defects)
                attempt.remaining = fixable(report)
            if attempt.status == "verified" and _is_better(report, result.best):
                result.best, result.best_ops = outcome, ops
        result.attempts.append(attempt)
        on_attempt(attempt)

        done = attempt.status == "verified" and not attempt.remaining
        if done or repeated or gave_up or len(result.attempts) >= max_attempts:
            return result
        try:
            ops = ask_again(result.attempts)
        except LLMClientError as exc:
            # A retry is a bonus: losing it must not lose the review or an earlier verified fix
            print(f"[FIX LOOP] stopped: {exc}", flush=True)
            return result


def _is_better(report: GeometryReport, best: Optional[dict[str, Any]]) -> bool:
    if best is None:
        return True
    current = best["patched_report"]
    return (report.manufacturability_score, -len(report.defects)) > (
        current.manufacturability_score,
        -len(current.defects),
    )
