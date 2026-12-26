# ForgeDFM

**Find out why a part is hard to make, get a repaired CAD file, and see proof that the repair worked.**

Try it: **https://forgedfm.azurewebsites.net** (choose a part under *Load Sample Part*, then *Analyze Part*)

![A box with untapered walls in gold, and the same box after the automatic repair](docs/images/before_after.jpg)

*Left: walls without the taper a mold needs. Right: after the automatic repair, the score goes from 81 to 94. The post still has a thick-wall warning, and the app says so.*

## The problem

A part can look finished on screen and still stick in a mold, break a cutting tool or need costly rework. Students, makers and small shops often have no manufacturing engineer to ask, so they find out from the factory, when changes are expensive.

## What it does

- **Checks** a STEP or STL file against 9 processes: 3D printing (PLA, TPU, metal), CNC (woodshop, 3-axis, 5-axis), injection molding, die casting and aluminum extrusion
- **Shows** each problem on the 3D part, with the measured value, the limit and a rough cost
- **Compares** all 9 processes in one table
- **Reviews** the part with three AI agents: a process strategist, a CAD redesign engineer and a cost critic
- **Repairs** missing draft (taper) and sharp internal corners, and gives you the new STEP file
- **Works offline** with a model we trained on [Adaption](https://adaptionlabs.ai), so private designs stay on your computer

## The AI proposes. Geometry decides.

```mermaid
flowchart LR
    A[STEP or STL file] --> B[Geometry engine<br/>measures the part]
    B --> C[Three AI agents]
    C --> D[Proposed fix<br/>allowed operations only]
    D --> E[Rebuild the part<br/>and measure it again]
    E -->|scores better| F[Verified STEP file]
    E -->|no better| G[Refused, with the reason]
```

The AI never approves its own work. It can only choose from a short list of CAD operations, and nothing it writes is run as code. A fix is offered only if the rebuilt part is valid and measures better.

With Gemini, 22 of 24 test parts were improved on the first try ([details](docs/BENCHMARK.md)).

![The AI review board with a verified repair](docs/images/review.jpg)

## Teaching a small offline model to be honest

The offline model is Qwen 3.5 4B. Before training, it claimed tests that had never been run in every one of our 24 test reviews. We trained it on Adaption with answers that were checked against real measurements.

| 24 parts not used in training | Before | After |
| --- | --- | --- |
| Reviews that pass every fact check | 0 | **23** |
| Reviews citing tests that never ran | 24 | **0** |
| Reviews naming defects the part does not have | 7 | **0** |
| Automatic fixes that improved the part (48 tries) | 44 | 44 |

Adaption's own judge preferred the trained model 55% of the time, up from 35% in our first training round. Training made the reviews truthful. It did not change how often the repairs work. The app's instructions ask for test results, which partly explains the 24 before training.

[Full results](docs/ADAPTION.md) · [How the training data was made](training/README.md)

## Run it on your computer

You need Python 3.14.

```bash
git clone https://github.com/OlenNasser/forge-dfm.git
cd forge-dfm
python3.14 -m venv .venv
.venv/bin/pip install -r backend/requirements.txt
.venv/bin/python -m uvicorn backend.app.main:app --port 8000
```

Open http://localhost:8000. The checks, costs and process comparison need no AI. For the AI review, use one of these:

- **Cloud:** put `GEMINI_API_KEY=...` in a file named `.env`.
- **Offline:** install [Ollama](https://ollama.com), then run `ollama pull qwen3.5:4b` and add `LOCAL_LLM_MODEL=qwen3.5:4b` to `.env`. This is the untrained model. The trained one is too large for this repository. [The training guide](training/README.md) and `scripts/install_trained_model.sh` show how to rebuild it.

Run the tests with `.venv/bin/python -m pytest backend/tests`.

## How it is built

| Folder | Contents |
| --- | --- |
| `backend/app/kernel` | Geometry checks, scoring and cost estimates (trimesh, CadQuery) |
| `backend/app/agents` | The three agents, the repair step and the spending limit |
| `static` | The website and 3D viewer |
| `training`, `scripts` | Training data, benchmarks and tools |

Every push to `main` is tested, then [deployed to Azure](docs/AZURE.md).

## Limits

- Costs are rough estimates for comparing options, not quotes.
- Automatic repair covers draft and sharp internal corners. Other problems get advice only.
- The automatic repair needs a STEP file. STL files can be checked but not repaired.
- The offline review still loads the page's styling from the internet, so open the page before you disconnect.
