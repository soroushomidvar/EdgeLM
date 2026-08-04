# EdgeLM

**EdgeLM** is an edge demonstration-selection method for few-shot data wrangling
with frozen LLMs. EdgeLM selects in-context demonstrations that lie near a task's
decision boundary. This repository implements the method and five data wrangling
tasks, together with the demonstration-selection baselines it is compared with.

## Method

For a wrangling task cast as a decision function over structured instances
(cells, record pairs, column pairs, rows), **edge demonstrations** are examples
that sit close to the decision boundary. EdgeLM builds each prompt from two
complementary sources:

1. **Data edge** — examples that are similar to the query but carry a different
   ground-truth label (a local label contrast), so the prompt shows where the
   decision flips.
2. **Model edge** — examples similar to the query that the frozen model itself
   answered incorrectly in the zero-shot setting (mined once, offline), shown
   as a wrong→right correction.

## Tasks

Each task is a binary or few-class classification.

| Task | type | datasets |
|---|---|---|
| Error Detection | binary | Beers, Flights, Hospital |
| Entity Matching | binary | Amazon-Google, DBLP-ACM, Walmart-Amazon |
| Schema Matching | binary | ChEMBL-Join, OpenData-Join, TPC-DI-Join |
| Data Imputation | categorical | Splice, DiabetesPima, BalanceScale |
| Anomaly Detection | binary | KDD-DoS, KDD-Probe, KDD-RareAttack |

## Datasets

Fifteen public datasets, three per task, downloaded into `data/<task>/`:

```bash
uv run main.py download                                    # all tasks (idempotent; --force to refetch)
uv run main.py download --only imputation error_detection  # a subset of groups
```

Groups: `imputation`, `error_detection`, `entity`, `valentine` (schema matching),
`anomaly`.

| Task | Datasets | Source |
|---|---|---|
| Error Detection | Beers, Flights, Hospital | Raha benchmark — dirty/clean table pairs; label = is a cell an error |
| Entity Matching | Amazon-Google, DBLP-ACM, Walmart-Amazon | DeepMatcher benchmarks — structured tableA/tableB with labelled record pairs |
| Schema Matching | ChEMBL-Join, OpenData-Join, TPC-DI-Join | Valentine benchmark — column-pair matching (Joinable scenarios) |
| Data Imputation | Splice, DiabetesPima, BalanceScale | OpenML classification tables with a masked categorical target cell |
| Anomaly Detection | KDD-DoS, KDD-Probe, KDD-RareAttack | KDDCup99 network intrusion, split by attack family; label = normal vs anomaly |

Data is gitignored and re-downloadable. `src/data_download.py` orchestrates the
fetch; schema-matching data is built by `src/data_valentine.py` and entity
matching by `src/data_entity_matching.py`.

## Demonstration-selection modes

Every run compares five modes with a frozen model:

| mode | demonstrations |
|---|---|
| `zero` | none |
| `random` | K random pool items |
| `diverse` | K label-balanced pool items |
| `similar` | the K most similar pool items |
| `edge` | EdgeLM: the boundary-aware prompt described above |

## Setup

Dependencies are managed with [uv](https://docs.astral.sh/uv/):

```bash
uv sync                            # create .venv and install from pyproject.toml
uv run main.py download            # populate data/<task>/ (idempotent)
```

`uv sync` installs the default PyTorch wheel, which is built against a recent CUDA
release. If it does not match your GPU driver you will see `The NVIDIA driver on
your system is too old`; install the build for your CUDA version instead, e.g.

```bash
uv pip install torch --index-url https://download.pytorch.org/whl/cu128
```

Everything runs through `main.py` (sub-commands `run` | `download` | `submit`;
`run` is the default). Data is gitignored and re-downloadable.

## API keys and `.env`

Open-weight models (`provider: local`) run on a local GPU and need **no key**.
Keys are only required for the hosted-API providers and for cluster submission.
Copy `.env.example` to `.env` in the repository root and fill in what you need
(`.env` is gitignored; a value already exported in your shell takes precedence):

| variable | needed for |
|---|---|
| `OPENAI_API_KEY` | `provider: openai` models (e.g. `gpt-4o-mini`) |
| `OPENROUTER_API_KEY` | `provider: openrouter` models (e.g. `qwen-or`) |
| `CLUSTER_USER`, `CLUSTER_SSH_KEY` | `main.py submit` (SSH user and private-key path) |

The `.env` file is read when a hosted-API provider is used and by `main.py
submit`. A run stops immediately with an explicit message if the key its provider
needs is missing. Gated Hugging Face weights are the one exception to the table:
authenticate with `huggingface-cli login`, or export `HF_TOKEN` in your shell,
since local runs do not read `.env`.

The provider is chosen per model in `config/models.yaml` (or with `--provider`).

## Configuration

`config/config.yaml` is the main settings file:

- `tasks` — which tasks to run.
- `provider` / `model` — a key in `config/models.yaml`, or a literal HF id/path.
- `embedder` — sentence-transformer for demonstration retrieval.
- `modes` — which selection modes to evaluate.
- `similarity` — per-task retrieval (`mpnet` or `charsim`).
- `edge` — `K`, `per_dataset_ratio`, `ratio` (diverse:mistake split), `gate_window`,
  `diverse_window`, `dedup_demos`. With `per_dataset_ratio: false` the fixed `ratio`
  is used everywhere; with `true` the split is read per (model, dataset) from
  `config/edge_ratios.yaml`, and any pair not stored there yet is selected once by
  pool cross-validation and saved back.
- `eval` — `K`, `test_size` / `pool_size`, batch, seed.
- `compute` — local GPU, or a SLURM cluster block for `main.py submit`.

Any CLI flag overrides the config value.

## Running

```bash
# everything from config/config.yaml:
uv run main.py

# overrides:
uv run main.py run --task error_detection --model llama8b --seed 7
```

Each run appends one JSON line per mode to `out` and writes a styled Excel
report.

### Cluster submission (optional)

Set the `compute.cluster` block in `config/config.yaml` and provide the cluster
credentials in `.env` (see above), then:

```bash
uv run main.py submit --tasks all --seeds 42,43,44 --models llama8b,qwen7b
```

This rsyncs the project, writes an sbatch from the config block, and submits one
job per (task, seed).
