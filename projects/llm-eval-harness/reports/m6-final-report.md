# M6 final report — P1 reproduction gate, seed variance, the no-op adapter, and the fixed-adapter re-evaluation

**Date:** 2026-12-04/05 · **Milestone:** M6 (PLAN §10) · **Machine:** local RTX 3090 (24 GB), $0
**Judge:** rubric `custom-v2` throughout. The §2.2 like-for-like acceptance anchor
was judged on the exact P1 endpoint (`Qwen/Qwen3-32B-AWQ` via RunPod; 459/460
rows, archived as `judge_scores.api.jsonl`). All other judging (seed variance §4,
P1 redo §5, calibration bridge §6) runs locally on the 3090 with Qwen3-32B (NF4)
after that endpoint returned 402 "Insufficient Balance" on 2026-12-05.
**Scope:** P1 (`projects/qwen-qlora/`) frozen; every number below computed from P0 harness outputs alone.

## 1. Verdict

**P1's published numbers reproduce from P0 outputs alone** — and the reproduction
caught a defect that changes what those numbers mean:

| Pillar | P1 published | Fresh (P0, this 3090) | Result |
| --- | --- | --- | --- |
| Exact match (lora, all-math, n=115) | 52/115 (45.2 %) | **51/115 (44.3 %)** | reproduces (−1 row; §2) |
| Word cap ≤ 350 words (n=230) | 212/230 (92.2 %) | **212/230 (92.2 %)** | exact |
| Peak VRAM | 19.3 GB (lora) | 19.3 GB (lora) / 18.8 GB (base) | exact |
| Judge, v2 like-for-like (lora) | 4.61 / 4.35 / 4.12 (reference on imported P1 outputs) | **4.620 / 4.332 / 4.170** (n=229) | reproduces (Δ ≤ 0.05) |

**Finding (headline): the committed LoRA adapter is silently disabled at inference —
in P1's original run and in every P0 run.** All "LoRA" outputs (P1's 230 rows, this
repro's 230 rows, all seed rows) are byte-identical to the base model's outputs.
P1's published 52/115 and the base-vs-LoRA comparison are therefore
**base-model numbers, and a self-comparison respectively**. The harness was working
correctly; the defect is in the adapter→inference key-namespace mapping. Root cause,
evidence chain, and a verified fix: §3.

**P1 redo (2026-12-05):** with the defect fixed, the actually-applied fine-tune was
re-evaluated on the same 230 tasks (§5): exact match **71/115 (61.7 %)** vs the
base's 51/115 (44.3 %), McNemar p = 0.0043 on the 101 both-answered pairs —
the first committed measurement of what the fine-tune actually does.

## 2. Reproduction detail (P1's exact recipe: greedy, max_tokens 512, NF4 4-bit)

### 2.1 Row-level agreement vs P1's committed outputs

- **lora:** 42/230 outputs byte-identical; 188 differ, almost all diverging within
  the first few tokens (first diff as early as character 8). Near-tie token flips:
  greedy decoding is not bit-reproducible across GPU/CUDA stacks (P1 ran on a rented
  4090; different cuBLAS kernels → slightly different logits → one near-tie flip
  cascades through 512 tokens). Not recipe drift.
- **base (25-task comparison set):** 9/25 byte-identical vs P1's base rows;
  fresh base scores **14/15** answered-correct on the set (P1's base: 13/15).
- **Exact-match status flips (lora, the 115 math rows):** 16 rows changed status.
  Wrong→right: p1_0007, p1_0066, p1_0108, p1_0166, p1_0197 (+5).
  Right→wrong: p1_0009, p1_0058, p1_0072, p1_0093, p1_0096, p1_0178, p1_0224 (−7).
  Newly answered (P1 never produced an extractable answer; fresh does, correctly):
  p1_0069 (+1, denominator-only on the answered style).
  **Arithmetic: 52 − 7 + 5 + 1 = 51.** Every flip is a genuine answer change
  (e.g. p1_0093: ref −9, P1 said −9, fresh said −26), not a grader artifact —
  the graders reproduce P1's `graded.jsonl` field-for-field (M2 acceptance).
- **Denominators (all stated, per the acceptance contract):**
  - all-math style (P1's published): 51/115 fresh vs 52/115 P1 (unanswered math rows count as misses).
  - answered style: 51/105 fresh vs 52/105 P1 (10 math rows have no extractable answer).
  - harness pooled `exact_match.pass_rate` (lora+base, abstentions excluded): 0.50,
    95 % CI [0.431, 0.569] (n=204) — a third aggregation, reported for completeness.
  - Under the no-op finding (§3), all of these rows are base-model outputs; the
    lora/base split of the pooled figure is an artifact.

### 2.2 Judge (custom-v2, like-for-like)

Fresh judge on the 460 repro rows: coverage 459/460 (99.8 %, above the 95 % gate
floor; one row — p1_0212 lora — failed the parse ladder twice and is excluded;
452 rows parsed as clean JSON, 7 via the regex fallback).

| condition | correctness | format | completeness | n |
| --- | --- | --- | --- | --- |
| lora (fresh) | 4.620 | 4.332 | 4.170 | 229 |
| base (fresh) | 4.596 | 4.417 | 4.274 | 230 |
| imported P1 outputs, v2 reference (lora) | 4.61 | 4.35 | 4.12 | 230 |

The small lora/base differences (≤ 0.08) despite byte-identical text come from the
condition label embedded in the judge prompt (`### Sample p1_XXXX:lora`) plus
judge endpoint non-determinism — a few point flips across ~230 rows.

## 3. The no-op adapter (root cause, evidence, fix)

### 3.1 What was observed

- Fresh repro: lora vs base outputs **230/230 byte-identical**.
- Fresh seeds: lora_sK vs base_sK **230/230 byte-identical for all 3 seeds**
  (seed sampling itself works: lora_s1 vs lora_s2 = 0/230 identical).
- P1's own committed `raw_outputs.jsonl`: lora vs base **25/25 byte-identical**
  on P1's 25-task comparison set — the adapter was a no-op in P1's original run too.
- P1's README line on the paired comparison — "same answers in the trained voice:
  the adapter transfers the step-by-step, self-checking tutor *format* without
  changing the base model's knowledge" — describes, at face value, a
  self-comparison.

### 3.2 Root cause

PEFT 0.21.2 (with transformers 5.19.0, torch 2.14.1+cu130, bitsandbytes 0.50.2)
logs this on every adapter load:

```
peft/peft_model.py:642: UserWarning: Found missing adapter keys while loading the
checkpoint: ['base_model.model.model.layers.0.linear_attn.out_proj.lora_A.default.weight',
 'base_model.model.model.layers.0.linear_attn.out_proj.lora_B.default.weight', ...]  (992 keys)
```

- `AutoModelForCausalLM.from_pretrained` (P1's `eval_run.py` and the P0 `local`
  backend both use it) resolves this checkpoint to the **text-only class
  `transformers.models.qwen3_5.modeling_qwen3_5.Qwen3_5ForCausalLM`**, whose
  in-memory module tree is `model.layers.N.…` — the LLM flattened at `model`,
  no `language_model` segment (transformers 5.19.0 maps the checkpoint's
  `model.language_model.*` weight keys into that layout at load time, so the
  base weights load fine — 851/851).
- The checkpoint (saved 2026-11-05, training era on the 4090 pod) stores adapter
  keys as `base_model.model.model.language_model.layers.N.…lora_{A,B}.weight` —
  the multimodal parent's layout.
- The two namespaces never intersect: **no adapter key matches any model
  parameter**. PEFT still injects lora layers into the target modules (matched
  by name in the current tree) and proceeds with a *warning*, not an error.
  The injected `lora_B` matrices stay at their zero initialization → the LoRA
  delta `B·A·x` is **exactly 0** → the wrapped model is bit-identical to the
  base model. (In-memory parameter names also carry a `.default.`
  adapter-name segment vs the checkpoint's bare `lora_A.weight` — a second,
  independent mismatch; the remapped adapter below sidesteps both because PEFT
  matches the model's live parameter names, not the checkpoint strings.)

The adapter file itself is intact: 992 language-model tensors, all non-zero
(r=16, α=32, dropout 0.05, 124.7 M trainable params), saved 2026-11-05.
(The 220 vision-tower tensors are a no-op anyway: every vision `lora_B` is exactly
zero — the LoRA delta `B·A` is 0 regardless of `lora_A` — because training saw
no image tokens.)

### 3.3 Verified fix (2026-12-04, this 3090)

Key-remapped adapter written to
`projects/llm-eval-harness/reports/m6-adapter-remapped/` (992 language tensors
renamed `…language_model.layers.N…` → `…layers.N…`, 220 zero-delta vision tensors
dropped, original `adapter_config.json` unchanged; it is a P0 report artifact —
P1's `artifacts/` are untouched):

- A/B on the remapped adapter (same process, same 2 prompts, greedy): loads
  **without** the missing-keys warning and produces outputs that **differ from
  base on both prompts** (`identical=False`; full log in the A/B run). The
  remapped output also shows the fine-tune's "trained voice" — e.g. on
  `2x + 3 = 11` it answers in the step-by-step/self-check register the training
  data taught ("Subtract 3: 2x=8. Divide by 2: x=4. Check: 2*4+3=11. Final x=4.")
  while the base produces formal LaTeX scaffolding. The effect P1 described in
  its README is real — it was just never actually applied.
- One-liner for anyone loading this adapter on the current stack: rename the
  `base_model.model.model.language_model.` prefix to `base_model.model.model.`
  (and drop the `visual.` keys), or re-save the adapter with the current PEFT.

### 3.4 Consequences for the published record

1. **P1's 52/115 / 212/230 / judge 4.8–4.0–4.2 (v1) describe the base model.**
   They are still valid as *this base model on this test set* — the M2/M4
   calibration and gate baselines were built on them and remain valid.
2. **P1's base-vs-LoRA "format transfer" claim was unsupported as run**: the
   paired outputs were identical. Measured after the fix (§5), the
   fine-tune does improve format *and* accuracy — the claim's direction was
   right; P1 just never had the fine-tune switched on to verify it.
3. **M6's acceptance criterion** ("P1's published numbers reproduce from P0
   outputs alone") **is met as stated** — P1's numbers are reproduced, and the
   reproduction now also explains *why* lora≡base everywhere.
4. **Follow-up — executed 2026-12-05 (owner green light):** the remapped adapter
   was re-evaluated on the 230-task test set (§5, `configs/m6_lora_fixed.toml`) —
   the first committed measurement of the fine-tune's actual effect. It rides this
   same report/commit as P0 artifacts; P1's files remain untouched.
5. **Published artifact replaced (2026-12-05, owner green light):** the HF repo
   `di-leo-angelo/qwen3.8-27b-qlora-tutor` `main` now carries the key-remapped
   (working) adapter — `adapter_model.safetensors` replaced byte-for-byte
   (467 MB, sha256 `b5f52a40…`; `adapter_config.json` unchanged — identical
   JSON, LF vs CRLF only), README gained this post-hoc note (commits
   `74dd40e` + `5065e06`). The original no-op-able adapter is preserved at tag
   `v1-original-namespace` (commit `f389d45`), which §10 fetches for the as-is
   P1 recipe (`uv run hf download … --revision v1-original-namespace`).
   We apologize to anyone who downloaded between 2026-10-29 and 2026-12-05:
   the published adapter in that window was accidentally inert — effectively
   the base model itself, without the fine-tune. `main` has carried the
   working adapter since 2026-12-05; please re-download.
   The README also carries the apology (HF commit `10abd56d`) and a
   front-matter line-ending fix (`e930da0b`): an intermediate re-upload was
   written through a Windows text-mode write that doubled the line endings
   to CR CR LF, so the Hub's card parser rejected the YAML block (public
   banner "empty or missing yaml metadata in repo card"). The original P1
   README was clean LF and rendered correctly, so the banner existed only
   between this morning's two README commits; live-verified fixed (banner
   gone, `cardData` parsed, metadata in the sidebar).

## 4. Seed variance (temp 0.7, seeds 1/2/3, 6 conditions × 230 = 1,380 rows)

Caveat: because of §3, the three "lora" conditions are duplicates of the base
model. The statistics below are **seed variance of the base model**; the
per-seed McNemar lora-vs-base tables are degenerate by construction
(0 discordant pairs, p = 1.0) and are reported as such rather than as evidence.

Per-seed exact match (all-math style, lora-condition = base model):

| seed | exact (all-math) | word cap | judge means (corr/format/comp) |
| --- | --- | --- | --- |
| 1 | 41/115 (35.7 %) | 214/230 (93.0 %) | 4.770 / 4.474 / 4.452 |
| 2 | 49/115 (42.6 %) | 208/230 (90.4 %) | 4.700 / 4.370 / 4.322 |
| 3 | 51/115 (44.3 %) | 216/230 (93.9 %) | 4.704 / 4.291 / 4.265 |
| greedy (repro §2) | 51/115 (44.3 %) | 212/230 (92.2 %) | 4.620 / 4.332 / 4.170 |

Seed spread 41–51/115 (±10 rows ≈ ±8.7 pts) on the 115-row math set: single-run
greedy numbers like 52/115 sit inside the sampled band, which is the point of
this dataset. Cross-seed agreement and bootstrap CIs: in `m6_stats.json`
(`seeds.cross_seed`, `seeds.per_seed`).

Footnote on judge deployment in the table above: the per-seed judge means are
local NF4 (§6), n = 230 lora-condition rows each (95 % CIs in
`m6_stats.json → seeds.per_seed`), while the greedy row is the archived API
anchor (§2.2).
Compare across deployments only after applying the measured bridge offset
(§6); the exact-match and word-cap columns are judge-free and directly
comparable.

## 5. P1 redo: the actually-applied adapter (2026-12-05)

Recipe: P1's exact greedy recipe (temp 0, max_tokens 512, NF4 4-bit, P1's
prompt template) on the same 230 tasks, the only delta being §3.3's remapped
adapter (`configs/m6_lora_fixed.toml`, condition `lora_fixed`,
`reports/m6-lora-fixed/`). 230/230 rows, 0 failures; peak 19.3 GB VRAM
(identical to base — the LoRA delta adds no memory); ≈ 3.1 h wall
(49.1 s/row mean vs 29.5 s/row for base — the per-token LoRA delta on the
reference linear-attention kernels).

| Metric, identical 230 tasks | base (repro §2) | **lora_fixed** |
| --- | --- | --- |
| Exact match, all-math (n=115) | 51/115 (44.3 %) | **71/115 (61.7 %)** |
| Exact match, answered (n=105) | 51/105 (48.6 %) | **71/105 (67.6 %)** |
| Word cap ≤ 350 (n=230) | 212/230 (92.2 %) | **224/230 (97.4 %)** |
| Step-structure rate | 30 % | **75 %** |
| Outputs differing from base | — | **230/230** |
| Judge means corr / format / comp (local §6, n=230) | 4.678 / 4.457 / 4.387 | **4.870 / 4.765 / 4.739** |

**McNemar** (harness `stats.mcnemar`: exact two-sided binomial on the
discordant pairs, exact Clopper–Pearson CI on the difference scale): 101
pairs both answered (105 answered each; 4 answered by base only, 4 by
lora_fixed only): **b = 30** (lora right / base wrong), **c = 11** (base
right / lora wrong), 41 discordant, difference (b−c)/(b+c) = **+0.463**,
**p = 0.0043**, 95 % CI **[0.14, 0.72]**. Within the both-answered set the
net gain is +19; the all-math denominator adds +1 (lora_fixed answered one
more base-unanswered row, correctly).

Read: the fine-tune does what P1's README *said* it does — the step-by-step,
self-checking tutor format (step-structure 30 % → 75 %; cap compliance
92.2 % → 97.4 %) — and, beyond what P1 claimed, it **improves raw
accuracy** by 17.4 points (44.3 % → 61.7 %). P1's published 52/115 was the
base model with the adapter silently off (§3); the model P1 actually trained
is measurably better than its own base on this set. Judge means for this
condition come from the local judge pass (§6); the exact-match numbers above
need no judge.

Honesty note: one greedy run on one test set. The seed band (§4: greedy 51
sits inside 41–51 for the base) means part of any single-run difference is
sampling position — but the McNemar discordance (30 vs 11) is not a sampling
artifact: with the adapter off, lora ≡ base byte-for-byte and the test is
degenerate (p = 1.0). This is the first non-degenerate base-vs-adapter
comparison in the project.

## 6. Judge deployment: local NF4 on the 3090, and the measured API↔local bridge

**Why.** The like-for-like acceptance anchor (§2.2) was judged on P1's exact
endpoint (`Qwen/Qwen3-32B-AWQ` via RunPod). That endpoint returned
402 "Insufficient Balance" on 2026-12-05 with no top-up; rather than mix two
judge deployments, all fresh judging (this §5 pass, §4 seeds, and the bridge
below) runs locally on the same 3090 that ran the generations.

**Deployment.** `Qwen/Qwen3-32B` quantized NF4 (bitsandbytes) via the proven
P1 load recipe (19.3 GB on the 24 GB card), served behind a stdlib
OpenAI-compatible server (`tools/local_judge_server.py`, port 8788 — the
default 8787 was occupied by an unrelated local process on the dev
machine) that the existing `openai_compat` judge backend talks to
unchanged — **zero harness code changes**: same rubric `custom-v2`,
temperature 0.0 (greedy), max_tokens 1024,
`apply_chat_template(..., enable_thinking=False)`, batch 2.
Every local row carries `model = "Qwen/Qwen3-32B (local NF4)"` so local and
API rows can never be conflated in a store. The AWQ weights were parked
mid-download (no AWQ loader in this transformers 5.19.0 build); the
NF4-vs-AWQ judge-model difference is what the bridge below *measures*
instead of assuming.

**Bridge (255 shared rows).** The 255 imported-P1 rows of
`reports/qwen-qlora-dogfood-v2/` (the like-for-like v2 reference, judged on
the API endpoint while it was alive) were re-judged locally into
`reports/qwen-qlora-dogfood-v2-local/` — same generations, same rubric, same
prompt; only the judge deployment differs. Per-dimension offset and
agreement (255 pairs; `m6_stats.json → judge_bridge`):

| dimension | API mean | local mean | Δ (local − API) | Spearman ρ |
| --- | --- | --- | --- | --- |
| correctness | 4.608 | 4.643 | +0.035 | 0.579 |
| format | 4.353 | 4.376 | +0.024 | 0.697 |
| completeness | 4.122 | 4.322 | +0.200 | 0.712 |

All fresh local numbers are reported as judged; where they are read against
the API-judged anchor (§2.2), the measured offset above is stated
explicitly. The archived API stores (`judge_scores.api.jsonl`, 459 rows;
`judge_scores.api-partial.jsonl`, 315 rows) are kept out of every local table.

## 7. Calibration appendix (M4, rubric custom-v2, 120 reference labels)

From `reports/calibration/qwen-qlora-dogfood-v2/agreement.json`:

| dimension | Spearman ρ vs reference | bias (judge − ref) | verdict |
| --- | --- | --- | --- |
| correctness | 0.4593 | +0.0333 (95 % CI [−0.11, +0.18]) | report-only |
| format | 0.5362 | +0.95 (95 % CI [+0.77, +1.13]) | report-only |
| completeness | 0.3812 | −0.10 (95 % CI [−0.37, +0.17]) | report-only |

120 reference labels joined; the notable skew is the **format dimension: the
judge runs ~1.0 point above the reference labels** (consistent with the
judge's leniency on packaging, which is exactly why it stayed report-only).
**No dimension is gate-worthy**; the exact-match pass rate remains the enforced
CI signal (`gate.py` `judge_coverage_min = 0.95` floor).

## 8. Cost

| Item | Amount |
| --- | --- |
| GPU (generation) | **$0** — local RTX 3090; repro 460 + seeds 1,380 + P1 redo 230 rows (sum of `wall_s` → `m6_stats.json → cost`) |
| Judge (fresh) | **$0** — local NF4 32B on the same 3090 (2,325 rows: bridge 255 + P1 redo 230 + repro 460 + seeds 1,380) |
| Judge (archived API, historical) | 459 repro + 315 seeds-partial rows on the RunPod endpoint before the 402 — the only paid judge rows in the project; archived, never mixed with local rows |
| **Total M6 eval cost** | **$0** |

## 9. M6 acceptance checklist (PLAN §10)

- [x] P1's published numbers reproduce from P0 outputs alone — 51/115 vs 52/115
  (reconciled row-by-row, §2.1), 212/230 exact, 19.3 GB exact, judge Δ ≤ 0.05 (§2.2).
- [x] New numbers in the report: bootstrap CIs (report.md + `m6_stats.json`),
  McNemar p on 25 and 230 pairs (degenerate by §3 — reported, not hidden),
  seed variance over 3 seeds (§4), calibration appendix (§7), total eval cost (§8).
- [x] README + blog outline committed (README status → M6; PLAN §13 outline gains
  the no-op-adapter section as item (8)).
- [x] P1 redo with the actually-applied adapter (§5): 71/115 vs 51/115, McNemar
  p = 0.0043 — P1 and M6 now share one judge/machine/stack comparison basis.
- [x] All fresh judging local, no API/local mixing: API↔local bridge offset
  measured on 255 shared rows (§6); archived API stores untouched.

## 10. Reproduce

A machine needs: the repo (everything code/data/configs/reference-outputs),
a CUDA GPU with >= 24 GB VRAM (one model at a time fits: base peak 19.3 GB,
judge peak 20.9 GB), and ~120 GB of disk for the weights. The exact stack is
pinned by `uv.lock` (transformers 5.19.0 / peft 0.21.2 / torch 2.14.1+cu130 /
bitsandbytes 0.50.2).

```bash
# from the repo root
uv sync --extra dev

# 1. Base testee model Qwen/Qwen3.8-27B (public, Apache-2.0, ~50 GB)
#    into the gitignored models/ dir the configs point at
uv run python tools/fast_hf_download.py \
    --repo Qwen/Qwen3.8-27B --dest projects/qwen-qlora/models
#    (P1's original downloader also works: projects/qwen-qlora/scripts/download_model.py)

# 2. P1's LoRA adapter into the gitignored artifacts/ dir - public HF repo.
#    Strict M6 reproduction = the as-is P1 recipe, whose lora conditions
#    (repro + seeds) load the ORIGINAL adapter - the one that no-ops on the
#    current stack (section 3); that is exactly what the repro gate
#    re-measures. The repo's `main` now serves the fixed, key-remapped
#    adapter (replaced 2026-12-05, owner green light), so fetch the tagged
#    original (commit f389d45, preserved as tag v1-original-namespace):
uv run hf download di-leo-angelo/qwen3.8-27b-qlora-tutor \
    --revision v1-original-namespace --local-dir projects/qwen-qlora/artifacts
#    (Retraining from the committed recipe is also documented in the P1
#    README. If artifacts/ instead holds `main`'s fixed adapter, the remap
#    below is a passthrough and the repro/seeds lora conditions are no
#    longer no-ops - that would measure the fixed adapter, not the as-is
#    P1 run.)

# 3. Judge model Qwen/Qwen3-32B (public, ~66 GB) - the local judge deployment
uv run python tools/fast_hf_download.py \
    --repo Qwen/Qwen3-32B --dest projects/qwen-qlora/models/Qwen3-32B
```

Then, in order (repro and seeds before the redo, because the redo's
McNemar pairs against the repro base outputs):

```bash
# repro run (P1's exact recipe; ~2.5 h GPU), then grade
uv run python -m llm_eval_harness generate --config projects/llm-eval-harness/configs/m6_repro.toml
uv run python -m llm_eval_harness grade    --config projects/llm-eval-harness/configs/m6_repro.toml

# seeds run (~14 h GPU), then grade
uv run python -m llm_eval_harness generate --config projects/llm-eval-harness/configs/m6_seeds.toml
uv run python -m llm_eval_harness grade    --config projects/llm-eval-harness/configs/m6_seeds.toml

# P1 redo: the original adapter no-ops at inference (PEFT key-namespace
# mismatch, section 3), so first rebuild a working adapter (992 keys
# remapped, 220 vision keys dropped; ~2 min, CPU-only, output stays in the
# gitignored reports/m6-adapter-remapped/; a passthrough copy if the input
# is already the fixed adapter), then generate with it (~3.1 h GPU)
uv run python projects/llm-eval-harness/tools/p1_adapter_remap.py
uv run python -m llm_eval_harness generate --config projects/llm-eval-harness/configs/m6_lora_fixed.toml
uv run python -m llm_eval_harness grade    --config projects/llm-eval-harness/configs/m6_lora_fixed.toml

# local judge (zero harness changes): Qwen3-32B NF4 behind a stdlib
# OpenAI-compatible server; the *_localjudge.toml configs point at 8788
# (keep the --port in sync with them; the server default port is 8787)
uv run python projects/llm-eval-harness/tools/local_judge_server.py --port 8788
uv run python -m llm_eval_harness judge --config projects/llm-eval-harness/configs/dogfood_v2_localjudge.toml
uv run python -m llm_eval_harness judge --config projects/llm-eval-harness/configs/m6_lora_fixed_localjudge.toml
uv run python -m llm_eval_harness judge --config projects/llm-eval-harness/configs/m6_repro_localjudge.toml
uv run python -m llm_eval_harness judge --config projects/llm-eval-harness/configs/m6_seeds_localjudge.toml

# final stats (exact-match, McNemar, CIs, bridge offsets, cost) + per-run report
uv run python projects/llm-eval-harness/tools/m6_stats.py
uv run python -m llm_eval_harness report --run projects/llm-eval-harness/reports/m6-repro       --config projects/llm-eval-harness/configs/m6_repro.toml
uv run python -m llm_eval_harness report --run projects/llm-eval-harness/reports/m6-seeds       --config projects/llm-eval-harness/configs/m6_seeds.toml
uv run python -m llm_eval_harness report --run projects/llm-eval-harness/reports/m6-lora-fixed  --config projects/llm-eval-harness/configs/m6_lora_fixed.toml
```

Artifacts (all force-added; the remapped adapter weights and the model dir
stay gitignored local): `reports/m6-repro/`, `reports/m6-seeds/`,
`reports/m6-lora-fixed/`, `reports/qwen-qlora-dogfood-v2/` (bridge anchor),
`reports/qwen-qlora-dogfood-v2-local/` (bridge local),
`reports/qwen-qlora-dogfood/` (v1 reference), `m6_stats.json`, this report.
