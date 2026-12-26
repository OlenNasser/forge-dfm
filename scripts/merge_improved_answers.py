"""Check the answers that Adaption improved and build the training file from those that pass.

Adaption rewrites the answers with stronger models. Its rewrite is used only if it passes the same
checks as before. Otherwise the original checked answer stays, or with --improved-only the example is
left out, because the original answers are correct but plainer. Input files hold the columns prompt,
completion and enhanced_completion, as downloaded from Adaption.

    .venv/bin/python scripts/merge_improved_answers.py training/examples_v2.jsonl improved1.csv ...
"""

from __future__ import annotations

import csv
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from generate_training_data import MAX_EMPTY_SHARE, below_limit, problems  # noqa: E402

from backend.app.schemas import CostEstimate, DefectRegion  # noqa: E402

AGENTS = {"Agent 1": "strategist", "Agent 2": "engineer", "Agent 3": "critic"}


def report_in(prompt: str) -> Any:
    """The parts of the geometry report that the checks need, read back from the prompt."""
    start = prompt.index("{", prompt.index("BASELINE GEOMETRY REPORT:\n"))
    data = json.JSONDecoder().raw_decode(prompt[start:])[0]
    cost = data.get("rough_cost_estimate_usd")
    return SimpleNamespace(
        process_id=data["process_id"],
        manufacturability_score=data["manufacturability_score"],
        cost_estimate=CostEstimate(**cost) if cost else None,
        defects=[SimpleNamespace(defect_type=d["defect_type"], threshold_value=d["threshold_value"]) for d in data["defects"]],
    )


def plain(value: Any) -> Any:
    """Undo field names that slipped into the text, such as "$3 per_part"."""
    if isinstance(value, str):
        return value.replace("per_part", "per part").replace("one_off", "one-off")
    if isinstance(value, list):
        return [plain(v) for v in value]
    return value


def improve(prompt: str, original: str, improved: str) -> tuple[str, str]:
    """The answer to train on, and why the improved one was refused ("" if it was used)."""
    agent = next(name for key, name in AGENTS.items() if f"You are {key}" in prompt[:20])
    old = json.loads(original)
    try:
        new = json.loads(re.sub(r"^```(?:json)?|```$", "", improved.strip()).strip())
    except json.JSONDecodeError:
        return original, "not JSON"
    if not isinstance(new, dict) or set(new) != set(old):
        return original, "other keys"
    fixed = ("patch_ops", "patch_action", "recommended_process")
    if any(new[k] != old[k] for k in fixed if k in old):
        return original, "changed a checked value"
    new = {k: v if k in fixed else [{a: plain(b) for a, b in f.items()} for f in v] if k == "feature_tree_fixes" and all(
        isinstance(f, dict) for f in v) else plain(v) for k, v in new.items()}
    report = report_in(prompt)
    scores = {report.manufacturability_score, 100, *(int(n) for n in re.findall(r"-> (\d+)\)", prompt))}
    found = problems(agent, new, report, scores)
    if found:
        return original, found[0].split(":")[0]
    completion = json.dumps(new, ensure_ascii=False)
    named = [(f["operation"], f["target_feature"]) for f in new.get("feature_tree_fixes", [])]
    if len(named) != len(set(named)):
        return original, "repeats a fix"
    if below_limit({"prompt": prompt, "completion": completion}):
        return original, "below a limit"
    return completion, ""


def main() -> None:
    csv.field_size_limit(10**9)
    improved_only = "--improved-only" in sys.argv
    target, *sources = (Path(a) for a in sys.argv[1:] if a != "--improved-only")
    rows: dict[str, str] = {}
    refused: Counter[str] = Counter()
    used = 0
    for source in sources:
        with source.open(encoding="utf-8", newline="") as file:
            for row in csv.DictReader(file):
                completion, reason = improve(row["prompt"], row["completion"], row["enhanced_completion"])
                refused[reason] += bool(reason)
                if reason and (improved_only or below_limit(row)):
                    continue
                rows[row["prompt"]] = completion
                used += not reason
    # Parts without problems all have the same engineer answer, so a small share is enough
    empty: dict[str, str] = {}
    for raw in sorted((ROOT / "training").glob("*_raw.jsonl")):
        for line in raw.open(encoding="utf-8"):
            for e in json.loads(line)["examples"]:
                if e["agent"] == "engineer" and not json.loads(e["completion"])["feature_tree_fixes"]:
                    empty[e["prompt"]] = e["completion"]
    engineers = sum("You are Agent 2" in p[:20] for p in rows)
    keep = random.Random(0).sample(sorted(empty), min(len(empty), int(engineers * MAX_EMPTY_SHARE / (1 - MAX_EMPTY_SHARE))))
    rows |= {p: empty[p] for p in keep}
    final = list(rows.items())
    random.Random(0).shuffle(final)
    with target.open("w", encoding="utf-8", newline="\n") as file:
        for prompt, completion in final:
            file.write(json.dumps({"prompt": prompt, "completion": completion}, ensure_ascii=False) + "\n")
    print(f"{len(final)} examples: {used} improved, {len(rows) - used - len(keep)} kept as they were, {len(keep)} without fixes")
    print(refused.most_common())


if __name__ == "__main__":
    main()
