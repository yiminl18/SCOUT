# SCOUT — Learned Retrieval Rules for Cheap Document Question Answering

SCOUT learns lightweight, reusable **span-retrieval rules** from a small sample of
documents, then answers questions over a large corpus by feeding an LLM only the
rule-retrieved spans instead of whole documents. This slashes per-question answering
cost (often to <1% of a full-document read) while matching or beating agentic
whole-document baselines on accuracy.

This repository contains **code only**. Datasets and experimental outputs are stored
separately and are **not** included (see [Data](#data)). This README explains how to set
up the code, how to run the pipeline and the baselines, and what each option produces.

---

## 1. What's in here

```
src/
  pipeline.py               # ★ main entry point — runs the full 4-stage pipeline
  sampling/                 # Stage 1: document sampling (random / FPS)
  rule_gen/                 # Stage 2: rule generation (llm_coarse / agent_codex / ...)
  rule_refine/              # Stage 3: rule refinement/selection (Pareto / agentic / ...)
  rule_apply/               # Stage 4: rule application + answer/judge (merge / default / descent)
  models/                   # LLM + embedding clients (Azure OpenAI / OpenAI provider switch)
  azure_local.py            # credential loading + provider selection
  baseline/                 # no-rule baselines + rule-end-to-end approach
  pdf2json_docling.py       # (data prep) PDF -> reconstructed-JSON
tools/                      # agent-facing utilities used by the agentic rule strategies
agent/                      # driver scripts for the Claude/Codex agentic generation
scripts/
  run_grid_parallel.py      # ★ parallel DAG driver — sweeps the full strategy grid
  sweep_court_grid_staged.sh# staged (stage-first) grid driver
  convert_officeqa_to_texts.py
docs/                       # methodology + detailed pipeline documentation
  pipeline.md               #   full stage-by-stage reference (read this next)
  approach/                 #   per-stage algorithm specs
  codex_setup.md            #   configuring the Codex/Claude CLIs for agentic strategies
```

The pipeline has four independently selectable stages:

```
[1] Sampling  →  [2] Rule Generation  →  [3] Rule Refinement (optional)  →  [4] Rule Application + Eval
```

See [`docs/pipeline.md`](docs/pipeline.md) for the authoritative, detailed reference.

---

## 2. Installation

Requires **Python 3.9**.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

System dependency (only for the PDF→JSON data-prep step): the Tesseract OCR engine,
e.g. `brew install tesseract` (macOS) or `apt-get install tesseract-ocr` (Debian/Ubuntu).

The **agentic** strategies (`agent_codex*`, `agentic_codex*`, `agent_claude`, `agentic`)
shell out to an external agent CLI (Codex or Claude). These are only needed for those
strategies — the `llm_coarse` + Pareto-refiner path needs only the Python deps above.
See [`docs/codex_setup.md`](docs/codex_setup.md).

---

## 3. Configuration (API keys)

All LLM/embedding calls go through a **provider switch** (`src/azure_local.py`). Create a
config file `local/azure.json` (this path is git-ignored) and point the code at it.

**Provider selection** — set the environment variable `SCOUT_LLM_PROVIDER` to `azure`
(default) or `openai`; it overrides the `provider` field in the config file.

### Azure OpenAI

```json
{
  "provider": "azure",
  "key_file":            "keys/azure_key.txt",
  "key_file_cheap":      "keys/azure_key_mini.txt",
  "embedding_key_file":  "keys/azure_embedding_key.txt"
}
```

Each key file is a small YAML-style file:

```
api_key: <YOUR_AZURE_OPENAI_KEY>
api_version: <API_VERSION>
azure_endpoint: <YOUR_AZURE_ENDPOINT>
deployment: <YOUR_DEPLOYMENT_NAME>
```

For the Codex/Claude agentic strategies, also export the key into the environment
(the agent CLI reads it directly):

```bash
export AZURE_OPENAI_API_KEY=$(awk -F': ' '/^api_key:/{print $2; exit}' "$AZURE_KEY_FILE")
```

### General OpenAI

```json
{
  "provider": "openai",
  "openai_key_file": "keys/openai_key.txt",
  "openai_model": "gpt-...",
  "openai_model_cheap": "gpt-...-mini",
  "openai_embedding_model": "text-embedding-3-small"
}
```

The three model **roles** are `chat_large` (answering/judging), `chat_mini` (cheap gate),
and `embedding` (FPS sampling + coarse rule gen). Both providers expose the same client
interface, so strategy code is provider-agnostic.

---

## 4. Data

**Data is stored separately (it is not part of this repository).** All datasets, queries,
and ground-truth labels are packaged as a single archive:

> **Download:** https://drive.google.com/file/d/1MxUZPRKQpimrjH3i9BzzFCwo1MQwdQEr/view?usp=sharing

### Where to put it

Download the archive, unzip it, and place its contents at the repository root as `data/`
(this path is git-ignored, so it will never be committed):

```bash
# from the repository root, after downloading data_and_query.zip here:
unzip data_and_query.zip          # -> creates ./data_and_query/
mv data_and_query data            # -> becomes ./data/
```

You should end up with `data/court/`, `data/nopv/`, `data/financebench/`, etc. directly
under the repo root.

### Layout you get

Each pipeline stage operates on the **reconstructed JSON** documents (not raw PDF).

```
data/<dataset>/
  json/<DOC>.json                 # reconstructed span JSON  (court, nopv, officeqa, product, tropic)
  text/<DOC>.txt                  # raw extracted text (used by the *_txt baselines)
  all_labels.json                 # ground truth: {"<DOC>.pdf": {"<question>": "<answer>", ...}, ...}
  queries.json                    # [{"text": "<question>", "answer_type": "string"}, ...]

data/financebench/
  processing/<DOC>_reconstructed.json      # reconstructed span JSON (financebench naming)
  text/<DOC>.txt
  multi_cluster_all_labels.json            # ground-truth labels (canonical multi_cluster set)
  multi_cluster_queries.json               # queries
  sample/multi_cluster/random/             # fixed sampled / unsampled split labels
```

- **Document JSON**: a dict with a `texts` list of span dicts (`text`, `label`, `page_no`,
  `bold`, `size`, `structure.level`, `structure.path_text`, optional `table_data.cells`, …).
  Retrieval rules `rule_<name>(doc) -> list[dict]` operate directly on `doc["texts"]`.
- **Labels** (`all_labels.json` / `multi_cluster_all_labels.json`): flat map of document →
  {question → gold answer}. For court/nopv/officeqa/product/tropic, Stage 1 splits this into
  a ≤20-doc *sampled* set (rule learning) and an *unsampled* set (held-out eval) at run time.
  FinanceBench ships a fixed split under `sample/multi_cluster/`.
- **Queries** (`queries.json`, or a `.txt` with one question per line): the questions to run.

### How the code finds it

Point the pipeline at the dataset with `--dataset`, and at the document-JSON directory with
`--processing-dir` (`json/` for most datasets, `processing/` for financebench — the pipeline
auto-probes both):

```bash
# court / nopv / officeqa / product / tropic
python src/pipeline.py --dataset court   --processing-dir data/court/json \
    --queries-file data/court/queries.json ...

# financebench
python src/pipeline.py --dataset financebench --cluster multi_cluster \
    --processing-dir data/financebench/processing \
    --queries-file data/financebench/multi_cluster_queries.json ...
```

Datasets: `financebench`, `court`, `nopv`, `officeqa`, `product`, `tropic` (per-dataset
specifics: [`docs/datasets.md`](docs/datasets.md), [`docs/pipeline.md`](docs/pipeline.md)).

> Note: financebench ships reconstructed JSON for 86 of the 100 docs — the 14 10-Q/8-K
> filings have no reconstructed JSON and are skipped by the JSON pipeline (see the docs).
> To rebuild reconstructed JSON from raw PDFs yourself, see `src/pdf2json_docling.py`.

---

## 5. Running the pipeline

A single combination is one invocation of `src/pipeline.py`:

```bash
python src/pipeline.py \
    --sampling-strategy random \
    --rule-gen-strategy  llm_coarse \
    --refine-strategy    none \
    --apply-strategy     merge \
    --dataset            financebench \
    --cluster            multi_cluster \
    --queries-file       data/financebench/queries.json \
    --processing-dir     data/financebench/processing \
    --output-dir         results/financebench/grid \
    [--skip-existing]
```

### What each option means (and what it changes in the result)

| Option | Values | What it selects | Effect on the result |
|---|---|---|---|
| `--sampling-strategy` | `random`, `fps` | **Stage 1** — which ≤20 docs form the rule-learning sample | `fps` (farthest-point sampling) covers rare document clusters better → usually higher held-out accuracy than `random`. |
| `--rule-gen-strategy` | `llm_coarse[_gpt54\|_gpt54mini]`, `agent_codex[_gpt54\|_gpt54mini]`, `agent_claude`, `agent_langchain` | **Stage 2** — how the rule pool is produced | `llm_coarse` reads the whole sample once → ~100 broad rules, **higher accuracy but higher rule-learning + apply cost**. `agent_codex` reads selectively → few tight rules, **~15× cheaper to learn and apply, a few points lower accuracy** (the core accuracy↔cost trade-off in the paper). |
| `--refine-strategy` | `none`, `p_mini`, `p_hybrid`, `agentic_codex[_gpt54\|_gpt54mini]`, `agentic`, `v1`, `p_gpt54`, `p_proxy`, `p_v2`, `p_v3` | **Stage 3** — selects a smaller rule subset | Barely changes accuracy; mainly moves **apply cost**. `p_hybrid` typically retrieves the least; `p_mini` the cheapest to *run*; `agentic_codex` selects the fewest rules. `none` feeds the full Stage-2 pool through. |
| `--apply-strategy` | `merge`, `default` | **Stage 4** — how rules are applied at answer time | `merge` unions all selected rules' spans, one LLM answer call. `default` adds a cheap `gpt-mini` relevance gate with **full-pool fallback** on a miss — recovers full-pool accuracy at a fraction of the cost (requires a non-`none` refine). |
| `--dataset` / `--cluster` | `financebench`/`court`/`nopv`/`officeqa`; `single_cluster`/`multi_cluster`/`all_docs` | which corpus + label sub-tree | selects which dataset's results you reproduce. |
| `--model` | `gpt54`, `gpt54mini` | default answer/judge backbone for strategies that don't pin one | the mini model is cheaper and lower-accuracy. |
| `--skip-existing` | flag | reuse any stage output already on disk | makes runs idempotent/resumable. |
| `--stop-after` | `sampling`/`rule_gen`/`precompute`/`refine`/`apply` | run up to and including a stage, then stop | used by the staged grid driver for fail-fast, stage-by-stage runs. |

Outputs are written under `--output-dir`, namespaced by every strategy axis, plus the
shared rule pool under `rules/<dataset>/grid/<sampling>/<rule_gen>/`. The per-combo summary
is `apply/<s>/<g>/<r>/<a>/pipeline_summary.json` (accuracy + cost ratio per question and
overall). Full output schema: [`docs/pipeline.md`](docs/pipeline.md).

### Example combinations

```bash
# Cheapest-to-learn, cheap to apply (accuracy-lean):
python src/pipeline.py --sampling-strategy fps --rule-gen-strategy agent_codex_gpt54 \
    --refine-strategy agentic_codex_gpt54 --apply-strategy default --dataset court ...

# Highest accuracy tier (costlier rule learning):
python src/pipeline.py --sampling-strategy random --rule-gen-strategy llm_coarse_gpt54 \
    --refine-strategy p_mini --apply-strategy default --dataset nopv ...
```

---

## 6. Running the full strategy grid

The paper's grids sweep `sampling × rule_gen × refine × apply`. Use the parallel DAG
driver, which runs independent branches concurrently and reuses shared stages
(sampling / rule_gen / precompute) across combos:

```bash
python3 scripts/run_grid_parallel.py --dry-run          # print the DAG (nodes + deps)
python3 scripts/run_grid_parallel.py --jobs 4           # run, up to 4 concurrent stages
```

Configure the dataset and the strategy axes in the config block at the top of
`scripts/run_grid_parallel.py` (`DATASET`, `CLUSTER`, `QUERIES`, `SAMPLINGS`, `RULEGENS`,
`PARETO`/`NONPARETO` refiners, `APPLY`). Keep `--jobs` modest (~4) to avoid tripping LLM
rate limits. `scripts/sweep_court_grid_staged.sh` is an alternative stage-first driver with
per-stage logs and fail-fast branch pruning.

Each grid combo produces one `pipeline_summary.json`; aggregating these across combos
reproduces the per-dataset grid tables (accuracy + cost ratio for every
sampling/rule_gen/refine combination).

---

## 7. Running the baselines

The no-rule baselines and the rule-end-to-end approach live in `src/baseline/`.

```bash
# Baseline 1 — Agentic QA, one agent session per (question, doc) pair:
python3 src/baseline/run_eval.py --baseline agentic_codex_qa --model gpt54 \
    --split sampled --queries-file <Q> --labels-file <LABELS> --output-name <NAME>

# Baseline 2 — Agentic QA "All", one session amortized across all docs:
python3 src/baseline/run_eval_all.py --baseline agentic_codex_qa_gpt54_all \
    --split all_docs --queries-file <Q> --labels-file <LABELS> --output-name <NAME>

# Rule-end-to-end — agent learns Python retrieval rules from the full corpus,
# then rules are applied with merge (see docs/approach/rule_end_to_end.md):
python3 src/baseline/run_eval_rule_full_data.py ...
```

Per-dataset convenience drivers exist as `run_eval_<dataset>.py` /
`run_eval_all_<dataset>.py`. The `--model` flag switches between the full and mini models
(`gpt54` / `gpt54mini`), which is what distinguishes the per-model baseline rows.
`--baseline` selects the baseline module by name; `--queries-file` lets you score any
question subset (e.g. an "easy questions" subset).

---

## 8. Reproducibility notes

- **Determinism.** Sampling is seeded (`random` uses a fixed seed; `fps` is deterministic
  given the embedding cache). LLM answering/judging is inherently non-deterministic;
  reported numbers are single-run measurements and may vary by ~1 point across runs.
- **Cost accounting.** Accuracy is per-`(question, doc)` correctness; the "cost ratio" is
  `retrieved_tokens / doc_tokens` for the pipeline (or `input_tokens / doc_tokens` for the
  whole-document baselines). Definitions are detailed in `docs/pipeline.md`.
- **Runtime / hardware.** No GPU required. Cost is dominated by LLM API latency; a full
  12-combo grid over a few hundred documents can take several hours and meaningful API
  spend. Start with `--dry-run` and a single combo before launching a grid.
- **Idempotence.** Every stage keys on disk paths; re-running with `--skip-existing`
  reuses completed work, so interrupted runs resume cleanly.

---

## 9. Documentation index

| Topic | File |
|---|---|
| Full pipeline reference (stages, CLI, output schema) | `docs/pipeline.md` |
| Stage 1 — sampling algorithm | `docs/approach/sampling.md` |
| Stage 2 — rule generation | `docs/approach/rule_generation.md` |
| Stage 3 — rule refinement | `docs/approach/rule_refinement.md` |
| Stage 4 — rule application | `docs/approach/rule_application.md` |
| Cost-descent application variant | `docs/approach/rule_apply_descent.md` |
| Rule-end-to-end baseline | `docs/approach/rule_end_to_end.md` |
| Dataset specifics | `docs/datasets.md` |
| Codex/Claude CLI setup | `docs/codex_setup.md` |
