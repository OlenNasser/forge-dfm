"""Write docs/ADAPTION.md: the local model before and after training on Adaption.

    .venv/bin/python scripts/compare_models.py before v1=0.35 v2=0.55 --chosen v2

Each name is a label used with the benchmarks, with the win rate that Adaption reported for it.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
REVIEW_ROWS = {
    "reviews_with_invented_tests": "Reviews citing tests that never ran",
    "reviews_with_invented_defects": "Reviews mentioning defects the part does not have",
    "reviews_with_wrong_per_part_costs": "Reviews calling a wrong amount a per-part cost",
    "reviews_with_invented_dollars": "Reviews with dollar amounts not in the estimate",
    "reviews_with_missing_fields": "Reviews with missing sections",
    "failed_reviews": "Reviews that failed completely",
    "clean_reviews": "**Reviews with none of these problems**",
}


def load(kind: str, label: str) -> dict[str, Any]:
    return json.loads((DOCS / f"benchmark_{kind}_{label}.json").read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("before")
    parser.add_argument("trained", nargs="+", metavar="LABEL=WIN_RATE", help="every training round, in order")
    parser.add_argument("--chosen", required=True, help="label of the model the app uses")
    args = parser.parse_args()
    rounds = [entry.split("=") for entry in args.trained]
    labels = [args.before, *(label for label, _ in rounds)]
    fixes = [load("local", label) for label in labels]
    reviews = [load("reviews", label) for label in labels]
    digests = [f["model_digest"] for f in fixes]
    if len(set(digests)) != len(labels) or digests != [r["model_digest"] for r in reviews]:
        raise SystemExit("Each label must come from its own model.")

    rows = [(name, [f"{r['totals'][key]} of {len(r['parts'])}" for r in reviews]) for key, name in REVIEW_ROWS.items()]
    for key, name in (("improved_first_try", "Automatic fixes that improved the part"),
                      ("cleared_first_try", "Automatic fixes that removed the issue")):
        rows.append((name, [f"{f['totals'][key]} of {f['totals']['answers_asked']}" for f in fixes]))
    rows.append(("Win rate in Adaption's own comparison", ["-", *(f"{float(rate):.0%}" for _, rate in rounds)]))
    lines = [
        "# The air-gapped model before and after training on Adaption",
        "",
        "In air-gapped mode, Qwen 3.5 4B runs on your own computer. It was trained on Adaption with checked examples "
        "from ForgeDFM's own geometry kernel ([how they were made](../training/README.md)).",
        "",
        "| Test on 24 parts not used in training | Before | " + " | ".join(f"Round {n}" for n in range(1, len(labels))) + " |",
        "| --- |" + " --- |" * len(labels),
        *(f"| {name} | " + " | ".join(values) + " |" for name, values in rows),
        "",
        f"The app uses round {labels.index(args.chosen)}: it had the highest win rate, and its accuracy is as good as "
        "that of the later rounds within the variation between runs.",
        "",
        "The checks compare each answer with facts the app knows. No AI judges them. The app's instructions, the "
        "parts and the settings were the same for every model. Every part was reviewed once and fixed twice, and "
        "answers vary between runs, so differences of one or two mean little.",
        "",
        "Adaption's win rate is a separate measure: how often its judge preferred the trained model's answer to the "
        "ordinary model's. Above 50% means the trained model was preferred.",
        "",
        "The checks target what the training was meant to fix. They do not measure the depth of the engineering advice, "
        "and the wording of the app's instructions also affects how often the ordinary model claims tests.",
        "",
        "Model fingerprints: " + ", ".join(f"{label} `{digest[:12]}`" for label, digest in zip(labels, digests)) + ".",
        "",
    ]
    (DOCS / "ADAPTION.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
