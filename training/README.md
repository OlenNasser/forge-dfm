# Training the air-gapped model with Adaption

`examples*.jsonl` hold the training examples of each round: a `prompt` column with exactly what the app sends to the
local model, and a `completion` column with a checked answer.

## How the examples were made

`scripts/generate_training_data.py` builds random parts, measures them with the app's geometry kernel, and lets
the ordinary Qwen 3.5 4B draft each review with extra guidance that the app itself never sends. An answer is
kept only if it passes checks against known facts:

- no claims of tests that never ran, and no scores that are not in the report
- no dollar amounts that are not in the cost estimate, and no one-off cost called a per-part cost
- no defects the kernel did not find
- no draft angle or corner radius below the limit it is meant to meet
- automatic fixes must have improved the real part when the kernel applied them

The checks cannot catch every weak piece of engineering advice. The 24 benchmark parts, and parts within 1 mm and
2% volume of them, are left out.

## Making the answers better

The first round used the drafts of the small model itself. They were correct but plain. For later rounds, Adaption's
stronger models rewrote each answer (Adaptive Data, without changing the prompts). Every rewrite then had to pass the
same checks again, with `scripts/merge_improved_answers.py`.

| Round | Examples | Answers |
| --- | --- | --- |
| 1 | 1,187 | checked drafts |
| 2 | 1,227 | improved where the rewrite passed the checks |
| 3 | 1,999 | the same, with 300 more parts |
| 4 | 1,770 | improved answers only, 4 passes instead of 3 |

"No fixes needed" answers for parts without problems are always the same text, so only a few are included.

## Training

`Qwen/Qwen3.5-4B` is trained with supervised fine-tuning on these rows exactly as they are. Put `ADAPTION_API_KEY` in
the `.env` file, which is never committed, then:

```bash
python3 -m venv training/.venv && training/.venv/bin/pip install "adaption>=0.7.0" python-dotenv
training/.venv/bin/python scripts/train_with_adaption.py upload --round v2
training/.venv/bin/python scripts/train_with_adaption.py start --round v2      # uses credits
training/.venv/bin/python scripts/train_with_adaption.py download --round v2
```

`scripts/install_trained_model.sh` turns the download into a model for Ollama.

## Measuring the result

Test each model under its own label, then write [the report](../docs/ADAPTION.md):

```bash
LOCAL_LLM_MODEL=my-model .venv/bin/python scripts/benchmark_ai_fixes.py --local v2 --runs 2
LOCAL_LLM_MODEL=my-model .venv/bin/python scripts/benchmark_reviews.py v2
.venv/bin/python scripts/compare_models.py before v1=0.35 v2=0.55
```
