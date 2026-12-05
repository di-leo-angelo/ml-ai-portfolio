# llm-eval-harness (P0)

Open-source, dependency-light eval framework - the backbone of the
portfolio chain: task specs (JSONL), multi-backend inference (local HF /
OpenAI-compatible API / RunPod), LLM-as-judge with structured rubric
scoring, judge calibration against reference labels (a different model
running the label set one by one - PLAN section 5 note), bootstrap/McNemar
statistics, and a CI regression gate.

**Status: M6 complete (2026-12-05) - the full plan is done. M6 ran P1's
published recipe on the local RTX 3090 ($0) and reproduced P1's numbers
from P0 outputs alone: exact match 51/115 vs P1's 52/115 (one row,
reconciled flip-by-flip), word cap 212/230 and peak VRAM 19.3 GB exact,
v2-judge means 4.620/4.332/4.170 vs the 4.61/4.35/4.12 like-for-like
reference; plus a 1,380-row seed-variance run (3 seeds x 6 conditions,
pass rate 41-51/115 across seeds). The reproduction also caught a
defect in the P1 project itself: the committed LoRA adapter is silently
disabled at inference - P1's "lora" and "base" outputs are byte-identical
in P1's own committed data (25/25), and a PEFT key-namespace mismatch
(transformers 5.19 flattens the LLM to `model.layers` vs the adapter's
`model.language_model.layers`) is the verified root cause. The
key-remapped adapter was then re-evaluated on the same 230 tasks
(`reports/m6-final-report.md` sections 3 + 5): the actually-applied
fine-tune scores **71/115 (61.7 %)** vs the base's 51/115 (44.3 %) -
McNemar p = 0.0043 on the 101 both-answered pairs, step-structure 30 %
to 75 %: the fine-tune is real and significantly better than the base;
P1's published 52/115 was the base model with the adapter off. After
the judge endpoint returned 402 (2026-12-05), all fresh judging moved
local - Qwen3-32B NF4 on the same 3090 behind a stdlib OpenAI-compatible
server (zero harness code changes; `tools/local_judge_server.py` + the
`*_localjudge.toml` configs) - and a 255-row bridge run measures instead
of assuming the local-vs-API judge offset (section 6). Earlier status: M5 complete
(2026-11-25) + M4 calibration run and rubric v2 re-judge (2026-12-01) -
report + CI-gate live with committed baselines (re-baselined under
rubric `custom-v2`) and the `eval-gate` Actions job; no judge dimension
is gate-worthy (all report-only), so the deterministic exact-match
signal is the enforced CI floor; M2 accepted with one documented
exception.**

Blog post #1 (the M6 deliverable, PLAN section 13):
[An eval harness I trust before I train one more model](blog/2026-12-05-an-eval-harness-i-trust-before-i-train-one-more-model.md).
M0-M4 shipped: run config + task specs; `local` HF / `api` / `runpod`
backends with resume-safe generation; the deterministic graders and the
LLM-as-judge ported from P1's frozen eval scripts (config-extensible
rubric, explicit parse coverage, position-swapped pairwise); P1 output
import; and Pearson/Spearman agreement stats, plus the M3 statistics
layer (bootstrap CIs - plain / stratified / paired, exact McNemar with
Clopper-Pearson CI, Cohen's / quadratic / tolerance kappa) and the M4
judge-calibration pipeline (`calibrate`: join reference labels - a
different model running the label set one by one, plus a small
human-labeled subset (PLAN section 5 note) - to judge scores,
per-dimension agreement + bias + 5x5 confusion, gate-worthy vs
report-only verdicts). M5 adds `report` (summary.json + report.md, the
gate contract) and `gate` (committed-baseline comparison with
min/max-delta, CI-floor and parse-coverage guards; 0/1/2 exit codes),
plus the committed 30-task CI smoke set and its baseline. 156 tests
green, and the
graders reproduce P1's `graded.jsonl` field-for-field on all 230 LoRA
rows (0/7-field mismatches). Live acceptance on the RTX 3090: local
smoke PASS (adapter on/off, peaks 18.8/19.3 GB, resume-safety
demonstrated), live judging at **100 % parse coverage on all 255**
(recovering the 10 rows P1 silently dropped), pairwise smoke 25/25 with
disagreements reported (21 position-bias / 4 tie). The judge
correlation bar (pearson >= 0.8 vs P1's legacy) is formally unmet and
documented with evidence as endpoint drift + ceiling saturation - P1's
own byte-exact prompt re-scored today tops out at ~0.67 against P1's
own legacy file. Milestone history, the acceptance evidence, and the
M4 labeling tooling (`tools/`) are in [PLAN.md](PLAN.md) section 10.

## Design notes

- **TOML for config, JSON/JSONL for data.** Run configs are read with
  stdlib `tomllib` (read-only); the harness only ever writes JSON/JSONL.
- **Backends are discriminated by `kind`**: `local` (HF transformers,
  optionally + LoRA adapter), `api` (any OpenAI-compatible endpoint,
  including RunPod public endpoints), `runpod` (serverless job queue).
- **The judge is a backend config.** The P1 judge - Qwen3-32B-AWQ via
  the RunPod public OpenAI-compatible endpoint - is an `api` backend,
  so no new auth or deployment is needed.
- **The rubric is a contract.** Five dimensions (correctness, tone,
  format, safety, helpfulness) with 1..5 anchors each; anchors are
  quoted verbatim in the judge prompt, so a rubric change is a
  `RUBRIC_VERSION` bump and gate comparisons require the same version.
- **No new dependencies.** stdlib + numpy (statistics, M3); model code
  reuses `transformers`/`peft` already used by P1.

## Layout

| Path | Contents |
| --- | --- |
| `src/llm_eval_harness/config.py` | TOML run config: conditions, judge, gate + validation |
| `src/llm_eval_harness/tasks.py` | Task spec: JSONL load + validation |
| `src/llm_eval_harness/rubric.py` | five-dimension rubric with 1..5 anchors |
| `src/llm_eval_harness/legacy.py` | P1 (qwen-qlora) split/seed to task import |
| `src/llm_eval_harness/backends/` | `api`/`runpod` (OpenAI-compatible, stdlib urllib) + `local` HF (4-bit + LoRA) generation backends; `imported` is a provenance-only kind (no generation) |
| `src/llm_eval_harness/graders/` | deterministic graders (P1 `auto_grade.py` port: exact-match, format) + LLM judge (prompt, parse ladder, resume-safe store, pairwise with swap) |
| `src/llm_eval_harness/stats/` | agreement statistics (Pearson/Spearman with midranks; M3 adds bootstrap/McNemar) |
| `src/llm_eval_harness/runner.py` | run orchestration: manifest + resume-safe generation + grade/judge/pairwise |
| `src/llm_eval_harness/cli.py` | `python -m llm_eval_harness generate / import-tasks / import-generations / grade / judge / pairwise` |
| `configs/` | run configs (dogfood example + free-endpoint smoke + `dogfood_p1.toml`, the M2 acceptance config + `m6_repro.toml` / `m6_seeds.toml`, the M6 reproduction and seed-variance configs) + example tasks file |
| `tests/` | CPU-only unit tests (no models, no real network; loopback fake HTTP only) |
| `data/legacy/` | imported P1 task files (generated, gitignored) |
| `reports/` | run outputs (gitignored; final reports force-added) - `m6-final-report.md` is the M6 reproduction-gate report incl. the no-op-adapter finding; `m6-adapter-remapped/` is the key-remapped P1 adapter (reproducible from P1's `artifacts/` with `tools/p1_adapter_remap.py`; since 2026-12-05 this is the version published on the adapter repo's `main`, original at tag `v1-original-namespace`) |

## Quickstart (M1)

```powershell
# from the repo root: CPU-only test suite, no models or API keys
uv run pytest projects/llm-eval-harness/tests -q

# convert a P1 split/seed file to the harness task schema
uv run python -m llm_eval_harness import-tasks `
    --input projects/qwen-qlora/data/test.jsonl `
    --output projects/llm-eval-harness/data/legacy/p1_test.jsonl

# generate outputs for every condition of a run config (resume-safe:
# re-running generates only the missing task/condition/seed keys)
uv run python -m llm_eval_harness generate `
    --config projects/llm-eval-harness/configs/smoke_runpod.toml `
    --env-file projects/qwen-qlora/.env --limit 10
```

M2 (grading + judging, CPU-first):

```powershell
# import P1's recorded outputs (no GPU, no network) into harness generations
uv run python -m llm_eval_harness import-generations `
    --input projects/qwen-qlora/reports/auto_eval/raw_outputs.jsonl `
    --output projects/llm-eval-harness/reports/qwen-qlora-dogfood/generations.jsonl

# deterministic graders over the generations (CPU-only, no backends)
uv run python -m llm_eval_harness grade `
    --config projects/llm-eval-harness/configs/dogfood_p1.toml

# LLM-as-judge (resume-safe; --against prints Pearson/Spearman vs a
# P1-style legacy judge_scores.jsonl for the port validation)
uv run python -m llm_eval_harness judge `
    --config projects/llm-eval-harness/configs/dogfood_p1.toml `
    --env-file projects/qwen-qlora/.env `
    --against projects/qwen-qlora/reports/auto_eval/judge_scores.jsonl

# position-swapped pairwise smoke (25 paired base-vs-lora samples)
uv run python -m llm_eval_harness pairwise `
    --config projects/llm-eval-harness/configs/dogfood_p1.toml `
    --condition-a lora --condition-b base `
    --env-file projects/qwen-qlora/.env
```

The smoke config (`configs/smoke_runpod.toml`) targets the free public
RunPod endpoint - no deployment needed; `RUNPOD_API_KEY` is loaded from
`projects/qwen-qlora/.env` via `--env-file` and sent when present.
Run outputs (`manifest.json` + `generations.jsonl`) land in the config's
`output_dir` (the project's `reports/`, gitignored - final reports are
force-added, P1's convention).

The `local` backend is the only path that needs the GPU pod (setup per
[PLAN.md](PLAN.md) section 8); the committed dogfood config is
`configs/example_run.toml` (P1's test split, adapter on/off, P1 eval
decoding settings).

## Importing the P1 test split

P1's 230-row `test.jsonl` (and the `data/split.json` manifest) is
committed as reference data, so this works on a fresh clone:

```python
from llm_eval_harness.legacy import import_jsonl

tasks = import_jsonl("projects/qwen-qlora/data/test.jsonl")
# -> 230 Task objects with stable p1_XXXX ids and a source marker
```

The train/dev splits (1,270 rows) remain gitignored - regenerate them with
the P1 data pipeline (see its README). The committed 10-row
`seed_prompts.jsonl` is already importable, and `tests/test_legacy.py`
exercises the importer against it.

## Correspondence with P1

P1's frozen eval scripts (see its README) map onto this harness as
follows. Task ids are aligned by line order of `test.jsonl`: P1
`sample_id N` (0-based) is harness task `p1_{N+1:04d}`, and P1's
`"N:condition"` keys map through `legacy.p1_key_to_task_id`.

| P1 (`qwen-qlora`) | P0 (this harness) | Notes |
| --- | --- | --- |
| `auto_grade.py` `exact_match` | `graders/exact_match.py` (`exact_match` grader) | verbatim port: `MATH_SUBJECTS`, fraction-preferred tail extraction (last 500 chars), exact fraction arithmetic; non-math rows carry `exact_match: null` |
| `auto_grade.py` `format_metrics` | `graders/format.py` (`format` grader) | verbatim port: whitespace word count, `WORD_CAP = 350`, step-scaffolding regex `(?im)^\s*(step\s*\d+|\d+[.):])` |
| `graded.jsonl` | `grades.jsonl` (from `grade`) | recomputed whole each run, like P1 |
| `judge_run.py` batched judge (N=5, max_tokens 1024) | `graders/judge.py` `judge_pending` (from `judge`) | same endpoint/shape; `batch_size`/`max_tokens` from `[judge]` |
| judge dimensions `correctness` / `format` / `completeness` | `[judge.dimensions]` table in `configs/dogfood_p1.toml` | P1's dimensions were plain questions without 1-5 anchors; the config holds the P0-contract rendering (one anchor line per dimension, quoted verbatim in the prompt); the rubric version is `custom` so it never mixes with the built-in five |
| `judge_scores.jsonl` rows `{key, correctness, format, completeness}` | `judge_scores.jsonl` rows `{key: "p1_XXXX:cond", task_id, condition, model, judge_model, rubric_version, <dims>, parse, ts}` | P0 rows carry the parse method (`json`/`fence`/`span`/`regex`) so coverage is explicit; `judge --against <P1 file>` aligns the two key schemes and prints Pearson/Spearman per dimension |
| pairwise (planned in P1, never run) | `pairwise` command + `graders/judge.py` `pairwise_compare` | position-swapped; a preference is recorded only when both directions agree |
| judge retry policy (3 attempts, 5s x attempt, 408/429/5xx retry, other 4xx fail fast) | `backends/openai_compat.py` | shared by the judge via the normal backend interface; a 200 + error body fails the job instead of becoming a record |
| judge self-bias risk (Qwen3-32B judging Qwen3.8-27B) | config guard + data-driven guard | identical model = load error; same family = loud warning (the dogfood config prints it) |

M2 acceptance (live): judge the imported 230 lora + 25 base generations
with parse coverage >= 97% (P1 baseline 96.1%); per-dimension
correlation with P1's legacy `judge_scores.jsonl` >= 0.8; 25-pair
pairwise smoke with swap. Note P1's legacy file holds 245 rows (220
lora + 25 base): 10 lora rows were silently dropped by P1's parser -
the 10/255 incident that motivates the explicit parse coverage here -
so the correlation overlap is those 245 rows.
