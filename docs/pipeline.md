# End-to-End Rule Pipeline — `test/rule_end_to_end.py`

---

## Overview

This script runs the full rule-based QA pipeline for a set of questions on sampled and unsampled documents. It chains **four** stages: document sampling → rule generation → (optional) rule refinement → rule application + evaluation. Every stage exposes a strategy choice, so a single CLI invocation can mix-and-match the documented approaches in the four `docs/approach/*.md` files.

### Data source — reconstructed JSON

Every stage in this pipeline operates on **reconstructed JSON** documents, not raw text/PDF:

```
data/<dataset>/processing/<DOC_NAME>_reconstructed.json
```

Each file is a single dict with a `texts` list of span dicts (fields: `text`, `label`, `page_no`, `bold`, `size`, `structure.level`, `structure.path_text`, optional `table_data.cells`, …). Span-retrieval rules in `rule_<name>(doc) -> list[dict]` operate directly on `doc["texts"]`. There is no PDF or raw-text ingestion inside the pipeline — that's done upstream by the doc-reconstruction step, which is out of scope for this doc.

If a strategy expects raw `.txt` (e.g., the legacy `agentic_rule_full_data` baseline in `docs/approach/rule_end_to_end.md`), it is **not** wired into this pipeline.

### Dataset stats (docs + queries in scope)

Each dataset has a canonical source for the pipeline. Counts come from the file paths shown:

| Dataset | Docs | Queries | Data source | Query source |
|---|---:|---:|---|---|
| **financebench** | **100** (20 sampled + 80 unsampled) | **12** | `data/financebench/sample/multi_cluster/random/{sample,unsampled}_doc_labels.json` | `data/financebench/multi_cluster_queries.txt` |
| **court** | **294** | **13** | `data/court/all_labels.json` | `data/court/queries.json` |
| **nopv** | **242** | **12** | `data/nopv/all_labels.json` | `data/nopv/queries.json` |
| **officeqa** | **200** | **16** | `data/officeqa/all_labels.json` | `data/officeqa/queries.json` |

For FinanceBench the **multi_cluster** split is the canonical one — single_cluster's 10/50 split is a legacy single-doc-type benchmark and is not used by this pipeline going forward. For Court / NOPV / OfficeQA the labels file is flat and Stage 1 (sampling) creates the sampled / unsampled split at run time using the chosen strategy and the size cap.

### Per-dataset data source and query source

| Dataset | Document JSON dir | Labels file (all docs) | Queries file | Total docs | Q |
|---|---|---|---|---:|---:|
| **financebench** | `data/financebench/processing/<DOC>_reconstructed.json` | `data/financebench/sample/<cluster>/<sampler>/sample_doc_labels.json` + `unsampled_doc_labels.json` (split-aware) | `data/financebench/sample_queries.txt` (single_cluster, 10 Q) or `data/financebench/multi_cluster_queries.txt` (multi_cluster, 12 Q) | 141 in `processing/`; 60 / 100 in checked-in benchmark splits | 10 / 12 |
| **court** | `data/court/processing/<DOC>_reconstructed.json` (must be built before this pipeline can run on court) | `data/court/all_labels.json` (single file, no pre-split) | `data/court/queries.json` (list of `{text, answer_type}`) | 294 (labels) / 300 (raw `.txt`) | 13 |
| **nopv** | `data/nopv/processing/<DOC>_reconstructed.json` (must be built before this pipeline can run on nopv) | `data/nopv/all_labels.json` (single file, no pre-split) | `data/nopv/queries.json` (list of `{text, answer_type}`) | 242 (labels) / 250 (raw `.txt`) | 12 |
| **officeqa** | `data/officeqa/processing/<DOC>_reconstructed.json` (must be built before this pipeline can run on officeqa) | `data/officeqa/all_labels.json` (single file, no pre-split) | `data/officeqa/queries.json` (list of `{text, answer_type}`) | 200 (labels) / 697 (raw `.txt`) | 16 |

**Labels file format**

- FinanceBench: pre-split into `sample_doc_labels.json` + `unsampled_doc_labels.json` per cluster + sampler. Each is `{"<DOC>.pdf": {<question>: <answer>}}`.
- Court / NOPV / OfficeQA: single flat file `data/<dataset>/all_labels.json` of the same shape. The pipeline's Stage 1 (sampling) splits it into sampled / unsampled at run time using the chosen strategy and the size cap.

**Queries file format**

- FinanceBench: plain `.txt`, one question per line.
- Court / NOPV / OfficeQA: JSON list of objects with `{"text": <question>, "answer_type": <"string" | "list[string]" | …>}`. The pipeline reads the `text` field as the question and may pass `answer_type` to downstream judges that support it.

**Reconciling label and `.txt` counts:** for court/nopv/officeqa the raw `text/` directory has more docs than `all_labels.json` (e.g., 300 vs 294 for court). Only docs present in `all_labels.json` are in scope for this pipeline; unlabeled `.txt` files are ignored.

```
[1] Sampling           docs/approach/sampling.md
       ↓ picks K sampled docs + leaves the rest as "unsampled"
[2] Rule Generation    docs/approach/rule_generation.md
       ↓ produces a rule pool per question from the sampled docs
[3] Rule Refinement    docs/approach/rule_refinement.md     (optional)
       ↓ selects a smaller subset of the pool
[4] Rule Application   docs/approach/rule_application.md
       ↓ applies the (refined) rule set to every doc + LLM judge
   Evaluation          accuracy, cost ratio, latency on sampled + unsampled
```

Each stage's strategy can be selected independently. The pipeline does the wiring (paths, naming, output layout) so individual approaches stay decoupled.

---

## Pipeline Stages and Strategies

### Stage 1 — Sampling

Pick which docs go into the **sampled** split (used as training signal for rule gen and as the in-loop oracle for refinement). The rest of the corpus becomes **unsampled** for evaluation.

| Strategy | Code | Notes |
|---|---|---|
| `random` ⭐ | (pre-built JSONs in `data/<dataset>/sample/<cluster>/random/`) | Sample/unsampled split is fixed once per dataset/cluster — just point at the existing label files. Fine for uniform corpora. Included in the test grid. |
| `fps` ⭐ | `src/sampling/run_fps_sampling.py` | Farthest-Point Sampling on contrast-normalised similarity-curve vectors. Hyperparameter-free; elbow self-detects K. Deterministic cluster-coverage guarantee when features are well-separated — picks rare-cluster docs *first*, not last. Included in the test grid. |

See `docs/approach/sampling.md` for the algorithm spec.

**Recommended:** `fps`. Random sampling can miss rare clusters (probability `(1−s/n)^k` for k under-represented clusters); FPS picks at least one rep per cluster by construction when separation holds.

#### Sample-size cap

The sampled split must contain **at most 20 docs** for every dataset, regardless of corpus size. The cap is a hard ceiling on rule-gen and refinement cost. Twenty docs is generally enough variety to capture the cluster structure of the corpora used in this pipeline without blowing the verify-accuracy budget downstream.

`fps` may **stop early** with fewer than 20 picks: if its elbow rule (`g_{i+1} < 0.5 · g_i`) fires at `K < 20`, that's the algorithmic signal that further picks don't add new cluster structure — keep the smaller sample and move on. The 20-doc cap is the worst-case ceiling when the elbow never fires; it is not the target.

`random` should be configured to draw exactly 20 docs (or all docs if `N < 20`).

##### Recommended sampled count per dataset

| Dataset | `N` | Recommended sample size | Resulting unsampled count |
|---|---:|---:|---:|
| **financebench** (multi_cluster) | 100 | **20** (cap) | 80 |
| **court** (`all_labels.json`) | 294 | **20** (cap) | 274 |
| **nopv** (`all_labels.json`) | 242 | **20** (cap) | 222 |
| **officeqa** (`all_labels.json`) | 200 | **20** (cap) | 180 |

FinanceBench's checked-in `data/financebench/sample/multi_cluster/random/` already uses a 20-doc sample. For Court / NOPV / OfficeQA the pipeline reads `data/<dataset>/all_labels.json` and Stage 1 produces the split at run time. Court / NOPV / OfficeQA currently have raw `.txt` only — the JSON-based stages of this pipeline cannot run on them until `_reconstructed.json` files are built; the `agentic_rule_full_data` baseline (see `docs/approach/rule_end_to_end.md`) operates directly on the `.txt` files and is not part of this pipeline.

### Stage 2 — Rule Generation

For each question, produce a rule pool from the sampled docs.

| Strategy | Code | Notes |
|---|---|---|
| `llm_coarse` | `src/rule_gen/llm_coarse.py` | Single-shot LLM generates ~100 broad rules. Best uAcc on its own (0.892). Backwards-compatible alias for `llm_coarse_gpt54`. |
| `llm_coarse_gpt54` ⭐ | `src/rule_gen/llm_coarse.py` (model=gpt54) | LLM-coarse with full gpt-5.4. Included in the test grid. |
| `llm_coarse_gpt54mini` ⭐ | `src/rule_gen/llm_coarse.py` (model=gpt54mini) | LLM-coarse with gpt-5.4-mini. Included in the test grid. |
| `agent_langchain` | `src/rule_gen/agent_langchain.py` | LangChain AgentExecutor with substring-match feedback + LLM union check. |
| `agent_claude` | `src/rule_gen/agent_claude.py` (driver: `agent/run_agent_gen.py`) | Claude Opus 4.7 free-form agent. ~5–10 rules/Q, highest sAcc. |
| `agent_codex` | `src/rule_gen/agent_codex.py` | Codex equivalent of `agent_claude` with the same prompt. Backwards-compatible alias for `agent_codex_gpt54`. |
| `agent_codex_gpt54` ⭐ | `src/rule_gen/agent_codex.py` (model=gpt54) | Agentic Codex generation with gpt-5.4. Included in the test grid. |
| `agent_codex_gpt54mini` ⭐ | `src/rule_gen/agent_codex.py` (model=gpt54mini) | Agentic Codex generation with gpt-5.4-mini. Included in the test grid. |

See `docs/approach/rule_generation.md` for full per-strategy results.

**Recommended (in the test grid):**
- `llm_coarse` for **breadth + best generalization on its own** (single LLM call, ~100 rules, 0.892 uAcc without any refinement).
- `agent_codex` for **focused agentic rule sets via Codex/gpt-5.4** (~5–10 rules/Q, same prompt as `agent_claude`, no Claude Code dependency on the gen side).

### Stage 3 — Rule Refinement (optional)

Take the Stage 2 pool and select a smaller subset.

| Strategy | Code | Notes |
|---|---|---|
| `v1` | `src/rule_refine/v1.py` | Cost-sort + exponential search + backward prune. |
| `p_mini` ⭐ | `src/rule_refine/selection/select_rules_pareto.py` (`run_selection_pareto`, model_name=gpt54mini) | Pareto greedy + cheap judge. Lowest cost, smallest overfit gap. Reads the Phase C precompute caches (cost_profile, eval_merge_base, eval_individual). |
| `p_hybrid` ⭐ | `src/rule_refine/selection/select_rules_pareto_hybrid.py` | Hybrid: **gpt-5.4-mini** for coverage estimation (sort key), **gpt-5.4** for in-loop admission + final merge verification. Cheap signal where it's good, strong signal where correctness matters. Included in the test grid. |
| `p_gpt54` | `src/rule_refine/selection/select_rules_pareto.py` (MODEL_NAME=gpt54) | Pareto greedy + strong judge. |
| `p_proxy` | `src/rule_refine/selection/select_rules_pareto_proxy.py` | Pareto greedy + substring-only judge (no LLM). |
| `p_v2` | `src/rule_refine/selection/select_rules_pareto_v2.py` | p_gpt54 + accuracy floor + backward prune. |
| `p_v3` | `src/rule_refine/selection/select_rules_pareto_v3.py` | p_v2 + cumulative-prefix fallback for hard questions. |
| `agentic` | `src/rule_refine/agentic.py` | Claude Opus 4.7 selector. Highest measured uAcc (0.870), fewest rules. Replaced by `agentic_codex` in the test grid to keep the pipeline Claude-free. |
| `agentic_codex` | `src/rule_refine/agentic_codex.py` | Codex equivalent of `agentic` — same prompt and constraints. Backwards-compatible alias for `agentic_codex_gpt54`. |
| `agentic_codex_gpt54` ⭐ | `src/rule_refine/agentic_codex.py --model gpt54` | Codex selector with gpt-5.4 as the agent backbone. Included in the test grid. |
| `agentic_codex_gpt54mini` ⭐ | `src/rule_refine/agentic_codex.py --model gpt54mini` | Codex selector with gpt-5.4-mini as the agent backbone — cheaper, more variable picks. Included in the test grid. |

Skip Stage 3 entirely with `--refine-strategy none` to feed the full Stage 2 pool directly into Stage 4. See `docs/approach/rule_refinement.md` for results.

**Recommended:**
- `p_mini` for **cheap, regularizing selection** (smallest overfit gap, cheapest cost — runs in minutes).
- `agentic_codex` for **agentic selection without a Claude dependency** — uses gpt-5.4 via Codex with the same prompt as `agentic`. (`agentic` itself remains available if you have Claude Code; it has the only measured uAcc numbers in this stage.)

### Stage 4 — Rule Application + Evaluation

Apply the rule set (refined if Stage 3 ran, else the full Stage 2 pool) to every doc and judge the answer.

| Strategy | Code | Notes |
|---|---|---|
| `merge` ⭐ | `src/rule_apply/merge.py` | Apply all rules in the set, union + dedupe spans, one LLM call per doc. Included in the test grid. |
| `default` ⭐ | `src/rule_apply/default.py` | Same as merge over the refined subset, but on a "NO" verdict from a cheap gpt54mini gate, re-merge over the full Stage 2 pool. Requires both a refined subset and the full pool. Included in the test grid. |

`individual` exists in the codebase for per-rule debugging but is not a pipeline strategy. See `docs/approach/rule_application.md`.

Evaluation is identical regardless of which apply strategy ran: `gpt54`-as-judge over the predicted vs. ground-truth answer, computing per-doc correctness, retrieved tokens, and cost ratio.

**Recommended (in the test grid):** both `merge` and `default` (recovers full-pool uAcc at fraction of cost via the cheap gpt54mini gate when Stage 3 ran).

---

## Test grid — 64 combinations

The recommended-strategy set across the four stages spans a **2 × 4 × 4 × 2 = 64** combinations test grid. Each stage's "recommended" axis now includes model variants where the underlying strategy supports both gpt-5.4 and gpt-5.4-mini:

| Stage | Recommended choices |
|---|---|
| Sampling | `random`, `fps` |
| Rule Generation | `llm_coarse_gpt54`, `llm_coarse_gpt54mini`, `agent_codex_gpt54`, `agent_codex_gpt54mini` |
| Rule Refinement | `p_mini`, `p_hybrid`, `agentic_codex_gpt54`, `agentic_codex_gpt54mini` |
| Rule Application | `merge`, `default` |

Notes on the new model-explicit variants:
- `llm_coarse_gpt54` / `llm_coarse_gpt54mini` — same `src/rule_gen/llm_coarse.py`, just `model_name=gpt54` vs `gpt54mini`.
- `agent_codex_gpt54` / `agent_codex_gpt54mini` — same `src/rule_gen/agent_codex.py`, just `--model gpt54` vs `gpt54mini`.
- `agentic_codex_gpt54` / `agentic_codex_gpt54mini` — same `src/rule_refine/agentic_codex.py`, just `--model gpt54` vs `gpt54mini`.
- `p_mini` is already gpt-5.4-mini by design; `p_hybrid` uses gpt-5.4-mini for coverage + gpt-5.4 for verify by design. Neither has a model toggle in the test grid.

### Sweeping the grid

```bash
for s in random fps; do
  for g in llm_coarse_gpt54 llm_coarse_gpt54mini agent_codex_gpt54 agent_codex_gpt54mini; do
    for r in p_mini p_hybrid agentic_codex_gpt54 agentic_codex_gpt54mini; do
      for a in merge default; do
        python src/pipeline.py \
          --sampling-strategy "$s" --rule-gen-strategy "$g" \
          --refine-strategy   "$r" --apply-strategy    "$a" \
          --dataset financebench --cluster multi_cluster \
          --output-dir "results/grid/${s}_${g}_${r}_${a}"
      done
    done
  done
done
```

### Staged sweep — `--stop-after` + `scripts/sweep_court_grid_staged.sh`

The loop above is **combo-first**: each `pipeline.py` call runs a full combo
end-to-end. Because every stage is keyed on disk paths + `--skip-existing`, the
shared stages (sampling, rule_gen, precompute) are computed once and reused —
so combo-first already deduplicates work. The downside is debuggability: a bug
in a late stage (e.g. refinement) only surfaces partway through a combo, after
the expensive precompute for that combo has already run.

`--stop-after` enables a **stage-first** driver that runs one stage across the
*whole grid* before moving to the next. Same results, same cost, but each stage
is a single step with its own log, and a failure shows up immediately and for
every combo at once. The stage order is:

```
sampling → rule_gen → precompute → refine → apply
```

`pipeline.py --stop-after <stage>` runs every stage up to and including
`<stage>`, then returns (writing `pipeline_summary.json` only when `apply` runs;
earlier stops just print a "stage complete" line). Each prior stage SKIPs when
its output already exists, so the staged steps chain cheaply:

```bash
# Step N reuses everything steps 1..N-1 wrote, then does only its own stage.
python src/pipeline.py ... --stop-after sampling   --skip-existing   # step 1
python src/pipeline.py ... --stop-after rule_gen   --skip-existing   # step 2
python src/pipeline.py ... --stop-after precompute --skip-existing   # step 3
python src/pipeline.py ... --stop-after refine     --skip-existing   # step 4
python src/pipeline.py ... --stop-after apply      --skip-existing   # step 5 (full)
```

**Driver:** `scripts/sweep_court_grid_staged.sh` runs the 12-combo court grid
this way — five steps, looping the relevant grid axes within each:

| Step | Stage | Looped over | Runs once per |
|---|---|---|---|
| 1 | sampling | `random`, `fps` | sampling strategy |
| 2 | rule_gen | sampling × rule_gen | (sampling, rule_gen) pair |
| 3 | precompute | sampling × rule_gen | (sampling, rule_gen) pair |
| 4 | refine | sampling × rule_gen × refine | (sampling, rule_gen, refine) |
| 5 | apply | sampling × rule_gen × refine | full combo |

**Per-step checks with branch pruning.** After a combo's stage runs, the driver
checks its output. If the check passes (`[CHECK:OK]`), that branch advances to
the next stage. If it fails, the driver **prunes the branch** (`[PRUNE]`): every
downstream stage for that lineage is skipped, and a warning is recorded.
Branches that pass keep going independently. The pruning key is hierarchical —
a pruned `<s>` skips all `<s>/*`; a pruned `<s>/<g>` skips all `<s>/<g>/*`; a
pruned `<s>/<g>/<r>` skips just that refine→apply chain.

| Step | Check (prunes the branch if it fails) | Pruned key |
|---|---|---|
| 1 sampling | `≥ 2` `*.json` under `sampling/<s>/` | `<s>` (skips all rule_gen/refine/apply for `<s>`) |
| 2 rule_gen | `≥ 1` `*.py` under `rules/<dataset>/grid/<s>/<g>/` | `<s>/<g>` (skips refine+apply for that pool) |
| 3 precompute | `cost_profile/*.json` + `eval_merge_base/*.json` + `eval_individual_gpt54mini/*_eval.json` under `cache/<s>/<g>/` | `<s>/<g>/<r>` for each **Pareto** refine (`p_mini`, `p_hybrid`) only — `agentic_codex` doesn't need precompute and is left alive |
| 4 refine | `≥ 1` `*.py` under `refined/<s>/<g>/<r>/` (catches the empty-refined-folder failure mode) | `<s>/<g>/<r>` (skips apply for that combo) |
| 5 apply | non-empty `apply/<s>/<g>/<r>/default/pipeline_summary.json` | `<s>/<g>/<r>` |

Example: if Stage 2 rule-gen for `(random, agent_codex_gpt54)` returns an empty
pool, the driver prunes `random/agent_codex_gpt54` — Stages 3–5 for that lineage
are skipped — while `(random, llm_coarse_gpt54)` proceeds into refinement
normally. At the end the driver prints the pruned branches and **exits non-zero
(2)** if any were pruned, so failures are visible in the log / exit status.

The combo-first `scripts/sweep_court_grid.sh` remains for a quick end-to-end
run; use the staged driver when you want fail-fast isolation per stage, want one
broken branch to stop wasting compute downstream, or need to re-run a single
stage across the whole grid after a fix.

### Parallel tree/DAG driver — `scripts/run_grid_parallel.py`

The staged driver is correct but **serial** — it finishes every combo's STEP N
before any combo starts STEP N+1, so a slow branch (e.g. agentic Codex rule-gen)
holds up everything. The grid is actually a **dependency tree**, and independent
branches can run **in parallel**. This is the general model to reuse for any
dataset.

**The tree.** Imagine a virtual root. Its children are the Stage-1 (sampling)
strategies. Each sampling node's children are the Stage-2 (rule_gen) strategies,
and so on down the stages:

```
                          (virtual root)
              ┌─────────────────┴─────────────────┐
        sampling=random                      sampling=fps          ← Step 1
        ┌──────┴──────┐                      ┌──────┴──────┐
   rule_gen=llm   rule_gen=codex        rule_gen=llm   rule_gen=codex   ← Step 2
        │              │                     │              │
   precompute     precompute             precompute     precompute      ← Step 3 (Pareto refiners only)
     ┌─┴─┐          ┌─┴─┐                  ┌─┴─┐          ┌─┴─┐
  refine r1..rk  refine r1..rk          refine r1..rk  refine r1..rk    ← Step 4
     │              │                     │              │
   apply          apply                 apply          apply           ← Step 5
```

A node's path from the root is its full strategy prefix (e.g.
`fps → agent_codex_gpt54 → p_mini → apply`). Two scheduling rules govern when a
task may be issued:

1. **Ancestors clean.** Every task on the path from the root to this node's
   parent has completed **and passed its output check**. (If any ancestor's
   check failed, this node — and its whole subtree — is **pruned**.)
2. **No write collision.** No other *currently running* task writes to the same
   output folder. In this pipeline that's automatic: every node writes to a path
   keyed by its full strategy prefix (`rules/.../<s>/<g>/`,
   `cache/<s>/<g>/`, `refined/<s>/<g>/<r>/`, `apply/<s>/<g>/<r>/`), so distinct
   nodes never write the same folder. The one case to avoid is running the
   **same** `(sampling, rule_gen)` rule-gen twice concurrently — the scheduler
   guarantees each node runs once, so this can't happen.

Any node satisfying both rules can be dispatched immediately, regardless of what
else is running. So `fps` sampling can run while `random`'s rule-gen is going;
`random/llm_coarse` precompute can run while `random/agent_codex` rule-gen is
still generating; the two refiners under one pool (`p_mini`, `p_hybrid`) run
concurrently once their shared precompute is done. A failed check prunes only
its subtree; siblings keep going.

`scripts/run_grid_parallel.py` implements exactly this: it builds the node graph,
runs each node via `pipeline.py --stop-after <stage> --skip-existing`, checks the
output (same checks as the staged driver), and dispatches ready nodes on a thread
pool (`--jobs N`, default 4). It is idempotent — any work already on disk is
reused — so it cleanly resumes an interrupted run.

```bash
python3 scripts/run_grid_parallel.py --dry-run     # print the DAG (nodes + deps)
python3 scripts/run_grid_parallel.py --jobs 4      # run, up to 4 concurrent stages
```

**Adapting to another dataset:** edit the config block at the top of the script
(`DATASET`, `CLUSTER`, `QUERIES`, `SAMPLINGS`, `RULEGENS`, `PARETO`/`NONPARETO`
refiners, `APPLY`). The dependency wiring and checks are dataset-agnostic — only
the strategy lists and paths change. Keep `--jobs` modest (≈4) so concurrent
LLM/Codex calls don't trip Azure rate limits; a throttled call would fail a
check and prune a branch that was actually fine.

---

## Results — court grid (12 combos × 13 questions, full 294-doc corpus)

Full 2 × 2 × 3 grid (sampling × rule_gen × refine, `apply=default`) run on the
court dataset (2026-05-29/30) via the parallel DAG driver. `sAcc` = accuracy on
the 20 sampled docs; `uAcc` = accuracy on the 274 held-out docs; `cost` = mean
`retrieved/total` token ratio on held-out. All 12 combos completed 13/13.

| sampling | rule_gen | refine | sAcc | uAcc | cost ratio |
|---|---|---|---:|---:|---:|
| random | agent_codex_gpt54 | agentic_codex_gpt54 | 0.973 | 0.904 | 0.0048 |
| random | agent_codex_gpt54 | p_mini | 0.969 | 0.906 | 0.0055 |
| random | agent_codex_gpt54 | p_hybrid | 0.973 | 0.907 | 0.0055 |
| fps | agent_codex_gpt54 | agentic_codex_gpt54 | 0.965 | **0.922** | **0.0047** |
| fps | agent_codex_gpt54 | p_mini | 0.965 | 0.922 | 0.0052 |
| fps | agent_codex_gpt54 | p_hybrid | 0.965 | 0.922 | 0.0052 |
| random | llm_coarse_gpt54 | agentic_codex_gpt54 | 0.854 | 0.845 | 0.0178 |
| random | llm_coarse_gpt54 | p_mini | 0.865 | 0.845 | 0.0311 |
| random | llm_coarse_gpt54 | p_hybrid | 0.865 | 0.844 | 0.0261 |
| fps | llm_coarse_gpt54 | agentic_codex_gpt54 | 0.854 | 0.868 | 0.0529 |
| fps | llm_coarse_gpt54 | p_mini | 0.842 | 0.876 | 0.0753 |
| fps | llm_coarse_gpt54 | p_hybrid | 0.846 | 0.875 | 0.0493 |

**Findings**
- **`agent_codex` ≫ `llm_coarse`:** ~0.91 uAcc at ~0.005 cost vs ~0.85–0.88 uAcc
  at 0.018–0.075 cost — higher accuracy *and* ~10× cheaper. Small focused Codex
  pools win decisively on court.
- **`fps` ≥ `random`** on held-out (fps/agent_codex 0.922 vs random 0.905;
  fps/llm_coarse 0.876 vs random 0.844).
- **Best combo: `fps / agent_codex_gpt54 / agentic_codex_gpt54`** — uAcc 0.922 at
  cost 0.0047.
- **Low overfit:** uAcc ≈ sAcc throughout.
- Refiner choice barely affects accuracy; on the large `llm_coarse` pools it
  affects **cost** (`p_hybrid` cheapest). On the small `agent_codex` pools the
  Pareto refiners (`p_mini`, `p_hybrid`) fall back to the full pool (greedy
  cover admits nothing on complementary rules), so they ≈ `agentic_codex`, which
  is marginally cheaper because it genuinely sub-selects.

**Caveats**
- **Latency not recorded** this run (`latency_seconds = 0.0` in every per-doc
  record) — the `default` apply path did not capture per-call latency.
- Precompute coverage used **gpt54** here (the cheaper gpt54mini-coverage policy
  was committed but parked for later runs).
- The `p_mini` / `p_hybrid` combos required two fixes to complete: empty-selection
  → full-pool fallback, and a `_build_frontier` arg-count crash in `p_hybrid`.

Results files synced via GitHub (summaries + per-question eval only) under
`results/court/grid/apply/<sampling>/<rule_gen>/<refine>/default/`.

---

## Results — nopv grid (12 combos × 12 questions, full 242-doc corpus)

Full 2 × 2 × 3 grid on nopv (`apply=default`). `sAcc` = 20 sampled docs;
`uAcc` = 222 held-out docs; `cost` = mean retrieved/total token ratio on held-out.
All 12 combos completed 12/12.

| sampling | rule_gen | refine | sAcc | uAcc | cost ratio |
|---|---|---|---:|---:|---:|
| fps | agent_codex_gpt54 | agentic_codex_gpt54 | 0.942 | 0.845 | 0.0393 |
| fps | agent_codex_gpt54 | p_mini | 0.917 | 0.847 | 0.0401 |
| fps | agent_codex_gpt54 | p_hybrid | 0.942 | 0.845 | 0.0401 |
| random | agent_codex_gpt54 | agentic_codex_gpt54 | 0.917 | 0.836 | 0.0374 |
| random | agent_codex_gpt54 | p_mini | 0.925 | 0.839 | 0.0388 |
| random | agent_codex_gpt54 | p_hybrid | 0.925 | 0.839 | 0.0388 |
| fps | llm_coarse_gpt54 | agentic_codex_gpt54 | 0.950 | 0.929 | 0.2807 |
| fps | llm_coarse_gpt54 | p_mini | 0.938 | 0.931 | 0.3880 |
| fps | llm_coarse_gpt54 | p_hybrid | 0.929 | **0.929** | 0.2036 |
| random | llm_coarse_gpt54 | agentic_codex_gpt54 | 0.850 | 0.906 | 0.3000 |
| random | llm_coarse_gpt54 | p_mini | 0.913 | **0.937** | 0.4242 |
| random | llm_coarse_gpt54 | p_hybrid | 0.888 | 0.931 | 0.3655 |

**Findings (nopv contrasts with court):**
- **`llm_coarse` wins accuracy** (uAcc 0.91–0.94) but is **expensive** (cost 0.20–0.42);
  **`agent_codex` is ~8–10× cheaper** (0.037–0.040) but ~8 pts lower uAcc (0.84–0.85).
- So on nopv it's a genuine **accuracy↔cost trade-off, with no dominator** — the
  opposite of court, where `agent_codex` dominated on both axes.
- Best held-out accuracy: `random/llm_coarse/p_mini` (uAcc 0.937, cost 0.424);
  cheapest strong option: any `agent_codex` combo (~0.84 uAcc at ~0.04).
- Refiner choice barely moves accuracy within a pool; on `llm_coarse` it mainly
  affects cost (`p_hybrid` cheapest of the three).

## Results — officeqa grid (agent_codex only, 6 combos × 16 questions, 200-doc corpus)

OfficeQA docs are layout-detector JSON converted to the `texts` schema via
`scripts/convert_officeqa_to_texts.py` (→ `data/officeqa/normalized_json/`).
**Only the `agent_codex` rule-gen was run.** `llm_coarse` is **omitted on purpose**:
officeqa's large documents + `llm_coarse`'s ~43 broad rules/question produce merged
retrieval over the model's context limit (`context_length_exceeded`, up to ~333K
tokens > 272K) — so the `llm_coarse` officeqa combos are not viable as-is.

| sampling | rule_gen | refine | sAcc | uAcc | cost ratio |
|---|---|---|---:|---:|---:|
| fps | agent_codex_gpt54 | agentic_codex_gpt54 | 0.441 | 0.583 | 0.0035 |
| fps | agent_codex_gpt54 | p_mini | 0.441 | 0.586 | 0.0036 |
| fps | agent_codex_gpt54 | p_hybrid | 0.444 | 0.586 | 0.0036 |
| random | agent_codex_gpt54 | agentic_codex_gpt54 | 0.600 | 0.550 | 0.0041 |
| random | agent_codex_gpt54 | p_mini | 0.644 | 0.578 | 0.0053 |
| random | agent_codex_gpt54 | p_hybrid | 0.641 | 0.578 | 0.0053 |

**Findings (officeqa):**
- **Much harder dataset:** uAcc ~0.55–0.59 (vs ~0.84–0.92 on court/nopv) — agent_codex's
  small focused pools cover officeqa's 16 (often computational) questions less well.
- Cost is **very low** (~0.004–0.005) — the small pools retrieve little.
- `fps` vs `random` is mixed: `random` has higher sAcc (0.60–0.64) but `fps` edges
  uAcc (~0.58); refiner choice barely matters (Pareto refiners fall back to the
  full small pool here, as on court/nopv).
- **Caveat:** `llm_coarse` (often the accuracy leader on nopv) is unavailable on
  officeqa pending a fix for the context overflow (fewer/narrower rules or chunked
  apply). So these officeqa numbers are agent_codex-only.

Result files for all three datasets are synced under
`results/<dataset>/grid/apply/<sampling>/<rule_gen>/<refine>/default/`.

---

## CLI Interface

```bash
python src/pipeline.py \
    --sampling-strategy   random \
    --rule-gen-strategy   llm_coarse \
    --refine-strategy     none \
    --apply-strategy      merge \
    --queries-file        data/financebench/sample_queries.txt \
    --dataset             financebench \
    --cluster             single_cluster \
    --processing-dir      data/financebench/processing \
    --output-dir          results/financebench/grid \
    [--skip-existing]
```

The CLI is a thin wrapper around `stage_sampling → stage_rule_gen →
stage_refine → stage_apply_and_eval` (see "Running a full pipeline — proven
step-by-step recipe" above for the per-stage Python form). Use the CLI for
sweep runs; use the step-by-step form for debugging a single (question, combo).

### Arguments

| Argument | Default | Values | Description |
|---|---|---|---|
| `--sampling-strategy` | `random` | `random`, `fps` | Stage 1 strategy. `random` reuses pre-built label files under `data/<dataset>/sample/<cluster>/random/` (FinanceBench) or derives a 20-doc split from `data/<dataset>/all_labels.json` (court/nopv/officeqa). `fps` runs `src/sampling/run_fps_sampling.py` and writes a fresh `fps/` sub-directory. |
| `--rule-gen-strategy` | `llm_coarse` | `llm_coarse`, `llm_coarse_gpt54`, `llm_coarse_gpt54mini`, `agent_langchain`, `agent_claude`, `agent_codex`, `agent_codex_gpt54`, `agent_codex_gpt54mini` | Stage 2 strategy. Variants with `_gpt54` / `_gpt54mini` suffix pin the backbone model; base names default to gpt-5.4. |
| `--refine-strategy` | `none` | `none`, `v1`, `p_mini`, `p_gpt54`, `p_proxy`, `p_v2`, `p_v3`, `p_hybrid`, `agentic`, `agentic_codex`, `agentic_codex_gpt54`, `agentic_codex_gpt54mini` | Stage 3 strategy. `none` skips refinement and passes the Stage 2 pool through. |
| `--apply-strategy` | `merge` | `merge`, `default` | Stage 4 strategy. `default` requires a non-`none` refine strategy (it needs both a refined subset and a full pool to fall back to). |
| `--queries-file` | `data/financebench/sample_queries.txt` | path | Questions to run. Accepts `.txt` (one per line) or `.json` (list of strings or list of `{"text": "..."}`). |
| `--dataset` | `financebench` | `financebench`, `court`, `nopv`, `officeqa` | Selects the data/labels/rules root paths. |
| `--cluster` | `single_cluster` | `single_cluster`, `multi_cluster`, `all_docs` | Sub-directory under the dataset for label files. |
| `--processing-dir` | `data/<dataset>/processing` *or* `data/<dataset>/json` (auto-probed) | path | Doc JSON dir. Files may be named `<DOC>_reconstructed.json` (FinanceBench) or `<DOC>.json` (court). |
| `--rules-dir` | derived | path | Optional override; otherwise the pipeline writes to `rules/<dataset>/grid/<sampling>/<rule_gen>/`. |
| `--output-dir` | `results/e2e` | path | Root output directory for this run. Recommended: `results/<dataset>/grid`. |
| `--model` | `gpt54` | `gpt54`, `gpt54mini` | Default backbone for strategies that don't pin one in their name. |
| `--skip-existing` | off | flag | Skip any stage whose output already exists on disk. |
| `--stop-after` | none (run all) | `sampling`, `rule_gen`, `precompute`, `refine`, `apply` | Run stages **up to and including** the named one, then stop. Stages are idempotent, so a later invocation with a further `--stop-after` cheaply reuses everything already on disk. Used by the staged sweep driver (below). |

---

## Stage 1 — Sampling

**Default (`random`):** the pipeline just reads existing files at:
```
data/<dataset>/sample/<cluster>/random/sample_doc_labels.json
data/<dataset>/sample/<cluster>/random/unsampled_doc_labels.json
```

**FPS (`fps`):** the pipeline invokes `src/sampling/run_fps_sampling.py` which:
1. Merges sampled + unsampled label files into a single pool.
2. Embeds each doc in `L=50` span-binned chunks plus every query.
3. Builds contrast-normalised similarity-curve vectors `v_d`.
4. Runs farthest-point sampling with elbow stopping (`stop_ratio=0.5`, optional `max_K`).
5. Writes new `sample_doc_labels.json` / `unsampled_doc_labels.json` under `data/<dataset>/sample/<cluster>/fps/` and a diagnostic `fps_run.json`.

The pipeline picks up these new files for the rest of the run. The `embeddings.npz` cache means repeat FPS runs cost only the elbow search.

---

## Stage 2 — Rule Generation

For each question:
1. Load all sampled docs (from Stage 1's output).
2. Read this question's ground-truth answers per doc from the labels JSON.
3. Call the chosen `src/rule_gen/<strategy>.py` function (or subprocess into
   `agent_codex` / `agent_claude` with `--question-slug`) and write rule `.py`
   files to:
   ```
   rules/<dataset>/grid/<sampling>/<rule_gen>/<question_slug>/rule_*.py
   ```
4. Save normalized rule-gen stats to:
   ```
   <output_dir>/rule_gen/<sampling>/<rule_gen>/<question_slug>.json
   ```

The rule-gen drivers accept an explicit `question_slug` (and `rule_subdir` for
`llm_coarse` / `agent_langchain`) so the on-disk folder always matches the
slug `_make_slug(question)` produces — see `docs/approach/rule_generation.md`
for per-strategy details.

---

## Stage 3 — Rule Refinement (skip with `--refine-strategy none`)

If a refinement strategy is selected:
1. Load Stage 2's rule pool for each question.
2. Run the refine algorithm — its in-loop oracle (LLM judge or substring proxy) evaluates candidate subsets on the sampled docs.
3. Write the refined `rule_*.py` files to:
   ```
   <output_dir>/refined/<sampling>/<rule_gen>/<refine>/<question_slug>/rule_*.py
   ```
4. Save refinement metadata + trace to:
   ```
   <output_dir>/refined/<sampling>/<rule_gen>/<refine>/<question_slug>_refine.json
   <output_dir>/refined/<sampling>/<rule_gen>/<refine>/<question_slug>.json            # agentic selection JSON
   <output_dir>/refined/<sampling>/<rule_gen>/<refine>/_trace/<question_slug>.codex.jsonl
   ```

Every refiner only *selects* rules — none of them write the chosen `rule_*.py`
files into the refined folder themselves. `stage_refine` materializes the
selection so Stage 4 finds the files:
- **Agentic refiners** (`agentic`, `agentic_codex*`): the driver writes a
  `<q_slug>.json` listing `selected_rules`; `stage_refine` copies each
  `<name>.py` from the rule pool into the refined folder.
- **Pareto-family refiners** (`p_mini`, `p_gpt54`, `p_proxy`, `p_v2`, `p_v3`,
  `p_hybrid`): the selector returns a dict with `selected_rules`; the shared
  `_materialize_selected()` helper copies those `<name>.py` files into the
  refined folder. (Without this step the refined folder would be empty and
  Stage 4 would have nothing to apply.)

The effective `rule_folder` Stage 4 sees becomes
`<output_dir>/refined/.../<question_slug>/`. For `--apply-strategy default`,
Stage 4 keeps a handle to the original Stage 2 pool as `fallback_folder`.

---

## Stage 4 — Rule Application + Evaluation

Per (question, doc) pair on **both** splits (sampled and unsampled):
1. Call the chosen `src/rule_apply/<strategy>.py` function on the (possibly refined) rule set.
2. Run the LLM-as-judge on the predicted answer.
3. Write per-doc records to:
   ```
   <output_dir>/apply/<sampling>/<rule_gen>/<refine>/<apply>/<question_slug>/sampled/<rule_set_slug>.json
   <output_dir>/apply/<sampling>/<rule_gen>/<refine>/<apply>/<question_slug>/unsampled/<rule_set_slug>.json
   ```
   Records are flushed after every doc, so partial runs are recoverable.
4. Aggregate to:
   ```
   <output_dir>/apply/<sampling>/<rule_gen>/<refine>/<apply>/<question_slug>_sampled.json
   <output_dir>/apply/<sampling>/<rule_gen>/<refine>/<apply>/<question_slug>_unsampled.json
   ```

Per-doc and per-question schemas are identical regardless of `apply_strategy`; `apply_strategy = default` adds `used_fallback`, `relevance_verdict`, and separate token counts for the gate vs. answer model.

### Per-question per-split eval file

`<output_dir>/apply/<sampling>/<rule_gen>/<refine>/<apply>/<question_slug>_<split>.json`:

```json
{
  "question": "...",
  "question_slug": "..._10",
  "split": "sampled",
  "apply_strategy": "merge",
  "n": 10,
  "n_correct": 9,
  "accuracy": 0.9,
  "avg_latency": 1.16,
  "avg_retrieved": 35.9,
  "avg_input_tok": 120.0,
  "avg_cost_ratio": 0.0021,
  "per_doc": [
    {
      "doc_name": "AMCOR_2019_10K",
      "predicted": "Amcor plc",
      "ground_truth": "Amcor plc",
      "correct": true,
      "latency_seconds": 1.2,
      "retrieved_tokens": 42,
      "input_tokens": 123,
      "used_fallback": false
    }
  ]
}
```

### Summary file

`<output_dir>/apply/<sampling>/<rule_gen>/<refine>/<apply>/pipeline_summary.json`:

```json
[
  {
    "question": "...",
    "question_slug": "..._10",
    "sampled":   { "n": 10, "accuracy": 0.9, "avg_cost_ratio": 0.0021, "...": "..." },
    "unsampled": { "n": 50, "accuracy": 0.88, "avg_cost_ratio": 0.0019, "...": "..." }
  }
]
```

---

## Full Output Directory Structure

Grid-layout outputs are namespaced by every strategy axis so 64 combos coexist
without clobber. Two roots: `<output_dir>/` (per-run data) and `rules/<dataset>/grid/`
(shared rule pools).

```
{output_dir}/                                          e.g. results/<dataset>/grid/
├── sampling/<sampling>/
│   ├── sample_doc_labels.json
│   ├── unsampled_doc_labels.json
│   └── fps_run.json                                  (fps only)
├── cache/<sampling>/<rule_gen>/                       (only if refine ∈ {p_mini,p_gpt54,p_hybrid,p_v2,p_v3})
│   ├── cost_profile/<q_slug>.json
│   ├── eval_merge_base/<q_slug>.json                  full-pool sAcc; defines D*
│   ├── eval_individual_gpt54/<q_slug>/<rule>_eval.json
│   └── eval_individual_gpt54mini/<q_slug>/<rule>_eval.json
├── refined/<sampling>/<rule_gen>/<refine>/            (only if refine != none)
│   ├── <q_slug>/rule_*.py                             selected subset
│   └── <q_slug>_refine.json                           metadata: selected_rules, sAcc, latency, tokens
└── apply/<sampling>/<rule_gen>/<refine>/<apply>/
    ├── <q_slug>/sampled/<rule_set_slug>.json          per-doc apply records
    ├── <q_slug>/unsampled/<rule_set_slug>.json
    ├── <q_slug>_sampled.json                          per-question eval (sAcc, cost, latency)
    ├── <q_slug>_unsampled.json
    └── pipeline_summary.json                          overall summary for this combo

rules/<dataset>/grid/<sampling>/<rule_gen>/<q_slug>/rule_*.py        full rule pool (Stage 2 output)
```

### Concrete example — one combo on court

Combo: `random + llm_coarse + agentic_codex + default`, `--output-dir results/court/grid`

```
results/court/grid/
├── sampling/random/
│   ├── sample_doc_labels.json                         20 docs (cap)
│   └── unsampled_doc_labels.json                      274 docs
│
├── refined/random/llm_coarse/agentic_codex/<q_slug>/
│   ├── rule_*.py                                      codex-selected subset (~2 rules/Q)
│   └── <q_slug>_refine.json                           codex agent metadata
│
└── apply/random/llm_coarse/agentic_codex/default/
    ├── <q_slug>/sampled/<rule_set_slug>.json          20 per-doc apply records
    ├── <q_slug>/unsampled/<rule_set_slug>.json        274 per-doc apply records
    ├── <q_slug>_sampled.json                          per-question summary
    ├── <q_slug>_unsampled.json
    └── pipeline_summary.json

rules/court/grid/
└── random/llm_coarse/<q_slug>/rule_*.py               LLM-coarse pool (~100 rules/Q)
                                                       — used by Stage 2 + as fallback for `default` apply
```

`cache/` is skipped because `agentic_codex` doesn't need precompute (the agent
uses `verify_accuracy` on demand). A Pareto-family refiner (`p_mini`, `p_hybrid`,
etc.) would populate `cache/random/llm_coarse/` with `cost_profile`,
`eval_merge_base`, and `eval_individual_*` caches.

### `pipeline_summary.json`

```json
{
  "timestamp": "2026-05-27T16:30:00Z",
  "sampling_strategy":  "random",
  "rule_gen_strategy":  "llm_coarse",
  "refine_strategy":    "p_mini",
  "apply_strategy":     "default",
  "queries_file":       "data/financebench/sample_queries.txt",
  "dataset":            "financebench",
  "cluster":            "single_cluster",
  "num_questions":      10,
  "num_sampled_docs":   10,
  "num_unsampled_docs": 50,
  "questions": [
    {
      "question": "What is the registrant's exact name?",
      "question_slug": "what_is_the_registrants_exact_name_10",
      "num_rules_generated":     25,
      "num_rules_after_refine":  4,
      "sampled_accuracy":        0.9,
      "unsampled_accuracy":      0.98,
      "avg_cost_ratio_sampled":  0.0021,
      "avg_cost_ratio_unsampled":0.0019,
      "mean_fallback_rate":      0.10
    }
  ],
  "overall": {
    "avg_sampled_accuracy":   0.84,
    "avg_unsampled_accuracy": 0.81,
    "avg_cost_ratio":         0.031
  }
}
```

---

## Running a full pipeline — proven step-by-step recipe

This section is the recipe we used end-to-end on **court Q12** with `random +
llm_coarse_gpt54 + agentic_codex_gpt54 + default`. It works for any
(dataset, question, combo) without modification — just swap the variables. The
one-shot CLI (next section) calls these same `stage_*` functions in order.

### 0. Environment setup (one-time per shell)

```bash
cd /path/to/SCOUT

# Azure key for any rule_gen / refine / apply step that calls gpt-5.4 / gpt-5.4-mini.
# The key file is YAML — extract the api_key field, do NOT cat the whole file.
export AZURE_OPENAI_API_KEY=$(awk -F': ' '/^api_key:/{print $2; exit}' \
  $AZURE_KEY_FILE)

# Sanity check: should be 84 chars.
echo ${#AZURE_OPENAI_API_KEY}
```

The codex backbone (used by `agent_codex*` and `agentic_codex*`) also needs the
`codex` binary on PATH and configured for Azure — see `docs/codex_setup.md`.

### 1. Stage variables (set these once)

```python
# in a Python REPL launched from the repo root, OR write to a small driver .py
import sys; sys.path.insert(0, "src")
from pathlib import Path
from pipeline import (
    stage_sampling, stage_rule_gen, stage_refine, stage_apply_and_eval,
    _make_slug, _load_docs, _default_processing_dir,
)
import json

# ── choose dataset, question, combo ──────────────────────────────────────
DATASET   = "court"
CLUSTER   = "all_docs"                              # court / nopv / officeqa use this
QUESTION  = "What legal subject matter does the court staff SUMMARY identify ..."
Q_SLUG    = _make_slug(QUESTION)                    # canonical slug used by every stage

SAMPLING  = "random"
RULE_GEN  = "llm_coarse_gpt54"                      # or "agent_codex_gpt54", etc.
REFINE    = "agentic_codex_gpt54"                   # or "none", "p_hybrid", ...
APPLY     = "default"                               # or "merge"

OUTPUT    = Path("results") / DATASET / "grid"
RULES     = Path("rules")   / DATASET / "grid" / SAMPLING / RULE_GEN
PROC_DIR  = _default_processing_dir(DATASET)        # auto-probes processing/ then json/
```

Two **conventions** the code depends on, surface them here so they are not surprises:
- `_make_slug` is the *one* slug source of truth: lowercase, strip punctuation,
  collapse whitespace to `_`, truncate to 60 chars. Every stage uses this slug
  to find inputs/outputs. The rule_gen drivers (`agent_codex`, `agent_claude`)
  accept `--question-slug` so they reuse the pipeline-derived slug verbatim
  instead of redoing the derivation themselves.
- `_load_docs` and `_default_processing_dir` accept **either** `<DOC>.json`
  (court / nopv / officeqa) **or** `<DOC>_reconstructed.json` (FinanceBench).
  Don't symlink — just point `--processing-dir` at the directory that holds
  whichever convention your dataset uses.

### 2. Stage 1 — Sampling

```python
sample_labels, unsampled_labels = stage_sampling(
    strategy      = SAMPLING,
    dataset       = DATASET,
    cluster       = CLUSTER,
    output_dir    = OUTPUT,
    skip_existing = True,
)
print("sample:", sample_labels)        # → results/court/grid/sampling/random/sample_doc_labels.json
print("unsamp:", unsampled_labels)
```

- For FinanceBench, this returns the **pre-built** label files under
  `data/financebench/sample/<cluster>/random/`.
- For court / nopv / officeqa, it **derives** a 20-doc split at run time from
  `data/<dataset>/all_labels.json` (seed=0, hard cap `_SAMPLE_CAP = 20`).
  Re-running with `skip_existing=True` re-uses the previously derived split.

### 3. Stage 2 — Rule generation (for one question)

```python
labels             = json.loads(Path(sample_labels).read_text())
unsampled_labels_d = json.loads(Path(unsampled_labels).read_text())
sample_doc_map     = _load_docs(labels, str(PROC_DIR))
unsampled_doc_map  = _load_docs(unsampled_labels_d, str(PROC_DIR))
sample_docs        = list(sample_doc_map.values())
sample_doc_names   = list(sample_doc_map.keys())
gt                 = {k.replace(".pdf", "").replace(".PDF", ""): labels[k][QUESTION]
                      for k in labels if QUESTION in labels[k]}

rule_folder, gen_meta = stage_rule_gen(
    strategy        = RULE_GEN,                      # e.g. "llm_coarse_gpt54"
    question        = QUESTION,
    question_slug   = Q_SLUG,
    sample_docs     = sample_docs,
    sample_doc_names= sample_doc_names,              # needed only by subprocess gens
    ground_truth    = gt,
    rules_dir       = RULES,                         # rules/<ds>/grid/<sampling>/<rule_gen>/
    output_dir      = OUTPUT,
    model           = "gpt54",
    skip_existing   = True,
)
# → rule_folder = rules/court/grid/random/llm_coarse_gpt54/<q_slug>/
#   contains rule_*.py files
# → stats at      results/court/grid/rule_gen/random/llm_coarse_gpt54/<q_slug>.json
```

The `rule_subdir` override (in `llm_coarse.py` / `agent_langchain.py`) and
`--question-slug` (in `agent_codex.py` / `agent_claude.py`) guarantee that the
generator writes into `rules_dir/<q_slug>/` exactly — no surprise
`<q_slug>_<N>_llm/` sub-folder.

### 4. Stage 3 — Refinement (optional)

If `REFINE == "none"`, skip this stage and pass `rule_folder` straight to
Stage 4. Otherwise:

```python
refined_root = OUTPUT / "refined" / SAMPLING / RULE_GEN / REFINE
cache_root   = OUTPUT / "cache"   / SAMPLING / RULE_GEN   # only needed by p_hybrid etc.

refined_folder = stage_refine(
    strategy           = REFINE,                       # e.g. "agentic_codex_gpt54"
    question           = QUESTION,
    question_slug      = Q_SLUG,
    rule_folder        = rule_folder,                  # Stage 2's output
    sample_docs        = sample_docs,
    ground_truth       = gt,
    rules_dir          = rule_folder.parent,           # parent of <q_slug>/ folder
    refined_root       = refined_root,
    cache_root         = cache_root,                   # pass even if refine doesn't need it
    sample_labels_path = Path(sample_labels),          # threaded into codex prompt
    processing_dir     = str(PROC_DIR),                # threaded into codex prompt
    skip_existing      = True,
)
# → refined_folder = results/court/grid/refined/random/llm_coarse_gpt54/agentic_codex_gpt54/<q_slug>/
#   contains the subset rule_*.py files (auto-copied from rule_folder)
# → metadata at      results/court/grid/refined/.../<q_slug>_refine.json
# → selection JSON   results/court/grid/refined/.../<q_slug>.json
# → codex trace      results/court/grid/refined/.../_trace/<q_slug>.codex.jsonl
```

How the agentic-codex driver populates `refined_folder`: it writes a
`<q_slug>.json` listing the `selected_rules` it chose, then `stage_refine`
auto-copies each `<name>.py` from the rule pool into `refined_folder/`.
**If a refine run finishes but `refined_folder` is empty, the auto-copy
silently warned about a missing rule** — re-run with the warnings visible.

### 5. Stage 4 — Apply + evaluate

```python
eval_results = stage_apply_and_eval(
    apply_strategy  = APPLY,                        # "merge" or "default"
    question        = QUESTION,
    question_slug   = Q_SLUG,
    rule_folder     = refined_folder,               # subset for merge / for default's primary
    fallback_folder = rule_folder,                  # full pool — required when apply="default"
    sample_docs     = sample_doc_map,               # dict[doc_name -> doc_json]
    unsampled_docs  = unsampled_doc_map,
    sample_labels   = labels,                       # the parsed sample labels dict
    unsampled_labels= unsampled_labels_d,
    rules_dir       = rule_folder.parent,
    apply_root      = OUTPUT / "apply" / SAMPLING / RULE_GEN / REFINE / APPLY,
    model           = "gpt54",
    skip_existing   = False,                        # set True to resume partial runs
)
# eval_results == {"sampled": {...}, "unsampled": {...}}  per-split summary dicts
# → per-doc records flushed after EVERY doc to:
#   results/court/grid/apply/.../<q_slug>/sampled/<rule_set_slug>.json
#   results/court/grid/apply/.../<q_slug>/unsampled/<rule_set_slug>.json
# → per-question summaries: <q_slug>_sampled.json / <q_slug>_unsampled.json
```

`apply_strategy="default"`:
1. Apply `merge` over the **refined** subset.
2. Send retrieved-text to a gpt-5.4-mini gate: "does this answer the question?".
3. If gate says NO, re-apply `merge` over the **fallback (full)** pool.
4. gpt-5.4 produces the final answer from whichever retrieved-text was used.

This is why Stage 4 needs **both** a `rule_folder` and a `fallback_folder` in
different parents — they cannot be the same path.

### 6. Smoke result — court Q12 (reference numbers)

| combo                                                                  | sAcc  | uAcc  | wall (min) |
|------------------------------------------------------------------------|------:|------:|----------:|
| `random + llm_coarse_gpt54 + agentic_codex_gpt54 + default`            | 1.000 | 0.982 |  ~25      |
| `random + agent_codex_gpt54 + agentic_codex_gpt54 + default`           | 0.850 | 0.898 |  ~30      |
| baseline (no refine, raw pool, merge)                                  | —     | 0.860 |  —        |

The llm_coarse+agentic_codex variant beat the no-refine baseline; this is the
canonical "the pipeline works" smoke result for the court dataset.

### 7. Known caveats — read before running

| Caveat | Effect | Workaround |
|---|---|---|
| Court JSON drops ~41% of caption-block content (docket Q1/Q4) | Rules built from JSON cover only ~40% of docs for docket-style questions | Avoid JSON pipeline for docket-style court questions; pick a question with high JSON coverage (e.g. Q12 = 100%) |
| `agent_codex` and `agent_claude` derive an internal slug that differs from `_make_slug` | Stage 2 writes rules to a folder Stage 3+4 can't find | Always pass `--question-slug $(python -c "from pipeline import _make_slug; print(_make_slug('...'))")` |
| `default` apply requires refined ≠ fallback paths | `merge` over the same path twice gives no benefit and the gate is wasted | Always run a refine stage before `apply="default"`; if no refine wanted, use `apply="merge"` instead |
| Codex needs the YAML key extracted, not raw cat'd | `codex exec` 401s against Azure | See section 0 above; the awk one-liner is the canonical recipe |

---

## Recipes

A few common combos, run via the one-shot CLI (which calls the same `stage_*`
functions documented above):

```bash
# Baseline: random sampling + LLM-coarse + no refinement + merge
python src/pipeline.py \
  --sampling-strategy random --rule-gen-strategy llm_coarse \
  --refine-strategy none --apply-strategy merge

# Recommended cost-conscious deployment:
# random sampling, LLM-coarse pool, p_hybrid refinement, fallback application
python src/pipeline.py \
  --sampling-strategy random --rule-gen-strategy llm_coarse \
  --refine-strategy p_hybrid --apply-strategy default

# Recommended accuracy-conscious deployment:
# FPS sampling, Codex agent gen, agentic-codex refinement, fallback application
python src/pipeline.py \
  --sampling-strategy fps --rule-gen-strategy agent_codex_gpt54 \
  --refine-strategy agentic_codex_gpt54 --apply-strategy default
```

---

## Edge Cases

| Situation | Behavior |
|---|---|
| `--apply-strategy default` with `--refine-strategy none` | Error: default needs both refined and full pools. Either pick a refine strategy or switch to `--apply-strategy merge`. |
| Stage output already exists (`--skip-existing`) | Skip that stage; load existing artifacts from disk. |
| No rule folder for a question | Skip all downstream stages for that question; log warning. |
| `--sampling-strategy fps` but `fps_run.json` exists | Reuse cached embeddings + re-run elbow (cheap). |
| Doc JSON missing from processing dir | Skip that doc; per_doc record gets `predicted=null, correct=false`. |
| Stage fails for one question | Log error and continue to next question. |

---

## Relation to other docs

| Stage | Doc | Code package |
|---|---|---|
| 1 Sampling | `docs/approach/sampling.md` | `src/sampling/` |
| 2 Rule Generation | `docs/approach/rule_generation.md` | `src/rule_gen/` |
| 3 Rule Refinement | `docs/approach/rule_refinement.md` | `src/rule_refine/` |
| 4 Rule Application | `docs/approach/rule_application.md` | `src/rule_apply/` |
| End-to-end runner | this doc | `test/rule_end_to_end.py` |
