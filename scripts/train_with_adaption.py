"""Train the air-gapped model on Adaption with the examples in training/, in separate steps.

Needs ADAPTION_API_KEY in the .env file, which is never committed.

    training/.venv/bin/python scripts/train_with_adaption.py upload    # sends the examples, trains nothing
    training/.venv/bin/python scripts/train_with_adaption.py start     # uses credits
    training/.venv/bin/python scripts/train_with_adaption.py status
    training/.venv/bin/python scripts/train_with_adaption.py download
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from adaption import Adaption
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
MODEL = "Qwen/Qwen3.5-4B"  # the same model that runs in Ollama before training


def show(value: object) -> None:
    print(value.to_json() if hasattr(value, "to_json") else value)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["upload", "start", "status", "download"])
    parser.add_argument("--iterations", type=int, default=1, help="training cycles; each one may use credits")
    parser.add_argument("--epochs", type=int, help="passes over the examples; Adaption chooses if left out")
    parser.add_argument("--round", default="", help="name of a further training round, such as v2")
    args = parser.parse_args()
    suffix = f"_{args.round}" if args.round else ""
    examples = ROOT / "training" / f"examples{suffix}.jsonl"
    state_file = ROOT / "training" / f"adaption_run{suffix}.json"  # ids only, no key
    load_dotenv(ROOT / ".env")
    client = Adaption()
    state = json.loads(state_file.read_text(encoding="utf-8")) if state_file.exists() else {}

    if args.step == "upload":
        rows = sum(1 for _ in examples.open(encoding="utf-8"))
        # "raw": train on these checked rows as they are, without an AI rewriting them
        done = client.datasets.upload_file(
            examples, name=f"forgedfm-reviews{suffix}", processing_mode="raw",
            column_mapping={"prompt": "prompt", "completion": "completion"},
        )
        state = {"dataset_id": done.dataset_id, "rows": rows}
        state_file.write_text(json.dumps(state, indent=1), encoding="utf-8")
        show(client.datasets.wait_for_completion(done.dataset_id))
        print(f"Uploaded {rows} examples. Nothing is being trained yet.")
    elif args.step == "start":
        if state.get("run_id"):
            raise SystemExit("A run was already started; see its status first.")
        run = client.autoscientist.create(
            dataset_id=state["dataset_id"], model=MODEL, training_method="instruction",
            **({"hyperparams": {"n_epochs": args.epochs}} if args.epochs else {}),
            max_iterations=args.iterations, idempotency_key=f"forgedfm-1{suffix}",
        )
        state["run_id"] = run.id
        state_file.write_text(json.dumps(state, indent=1), encoding="utf-8")
        show(run)
    elif args.step == "status":
        show(client.autoscientist.get(state["run_id"]))
    else:
        target = ROOT / "training" / f"best-checkpoint{suffix}.tgz"
        with client.autoscientist.with_streaming_response.download(state["run_id"]) as response:
            response.stream_to_file(target)
        print(f"Saved {target.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
