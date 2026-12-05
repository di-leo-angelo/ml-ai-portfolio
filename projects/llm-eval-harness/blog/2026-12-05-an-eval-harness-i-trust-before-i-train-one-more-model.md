# An eval harness I trust before I train one more model

*2026-12-05 — P0, `llm-eval-harness`. Repo:
[di-leo-angelo/ml-ai-portfolio](https://github.com/di-leo-angelo/ml-ai-portfolio),
project [`projects/llm-eval-harness`](https://github.com/di-leo-angelo/ml-ai-portfolio/tree/main/projects/llm-eval-harness).*

I fine-tuned a 27B model, evaluated it, published the adapter, and six weeks
later rebuilt the evaluation from scratch — and the rebuild found that the
fine-tune had never actually been applied. This post is about the harness that
made that possible, and why "the judge said 4.8/5" is not a number you should
trust until you have calibrated it.

## 1. Why naive LLM-judge numbers lie

Three failure modes, all seen in the wild on my own test set:

- **Saturation.** A strong judge model scores plausible answers 4–5 across the
  board. On the dogfood run, a 32B judge scored all 255 rows within 3–5
  (correctness mean 4.85). A judge that cannot separate a subtly wrong
  derivation from a right one cannot support a comparison.
- **Position bias.** In pairwise A/B judging, one answer comes first. The
  harness runs every pair twice with the order swapped; disagreement between
  the two runs is itself a position-bias tell.
- **Silently dropped samples.** The project before this one (the QLoRA
  fine-tune, "P1") judged 245 of 255 rows and never said so — 10 rows were
  silently dropped, and the headline numbers were computed on a subset nobody
  could see. Parse coverage has to be a first-class, gate-checked metric,
  never a silent exclusion.

And then there is the deeper failure mode, which none of the above cover:
the thing you are judging may not be what you think it is. Section 8.

## 2. The harness in ten minutes

- **Task files (JSONL) + one run config (TOML).** A config names the testee
  model(s), the conditions, the generation backend, and the judge. The dogfood
  config reuses P1's recorded outputs, so the core validation runs CPU-only,
  with no GPU and no network.
- **Backends.** Hosted OpenAI-compatible endpoints, local Hugging Face
  (4-bit NF4, P1's exact load recipe), and `imported` — grade already-recorded
  outputs without re-running any GPU code.
- **Resume-safe everywhere.** Kill a run mid-way and re-run it: it generates
  only the missing rows. Demonstrated live: the first local run OOM'd on the
  second condition, printed `(re-run to resume)`, and the second run produced
  exactly the 10 missing rows. A crash-torn final JSONL line self-heals on the
  next append.
- **A parse ladder, not a prayer.** Judge responses go through
  `strict-JSON → fence → span → regex`, with a per-row `parse` tag; parse
  coverage is printed next to every judge metric and gated at 95 %.
- **Guards at config load.** Judge ≠ testee (identical model is a hard
  error, same family is a loud warning), and rubric versions are stamped so a
  gate can never compare scores from two different rubrics.
- **Statistics are stdlib.** Bootstrap CIs, exact McNemar with an exact
  Clopper–Pearson CI, and Cohen's/tolerance kappa — zero new dependencies
  beyond the model stack.

## 3. Calibrating the judge: no dimension earned the gate

The protocol: a 120-item reference set (fixed seed), labeled independently of
the judge, joined to the judge rows, and scored per dimension (Spearman,
Pearson, strict/tolerance/weighted kappa, judge bias with a bootstrap CI,
5×5 confusion matrix). A dimension is *gate-worthy* only if Spearman ≥ 0.6
and |bias| ≤ 0.5; everything else is *report-only* and may not drive a gate
or a go/no-go.

The original design was human labels. What actually shipped was 114 rows
labeled by a **different model** (an OpenCode assistant that is neither the
judge nor the subject) plus 6 user spot-check labels that take precedence for
their items. The contract the harness actually enforces is that the labels be
independent of judge and subject — and reproducible. A different model running
the set one by one satisfies that at near-zero cost and can be re-run; the
human spot-checks stay as the anchor.

The verdict (rubric v1): correctness ρ 0.385 (bias +0.300), format 0.400
(+1.242), completeness 0.247 (+0.592); strict κ around 0.19/0.19/−0.04.
**No dimension is gate-worthy.** The root cause is saturation, not labeler
error: the judge only ever scored 3–5, so the defective tail of the set
(leaked reasoning with no stated final answer, cut-off finals, wrong math)
collapsed to 4–5. The follow-up rubric (v2) measures what this judge can
actually discriminate — and still came back report-only (correctness ρ 0.459,
format 0.536 with bias +0.95, completeness 0.381).

The honest conclusion: on this test set, this judge is a sanity check, not a
gate. The gate is the deterministic exact-match signal plus parse coverage and
abstention rate. That is not a failure of the harness. That is the harness
doing its job.

## 4. Bootstrap CIs and exact McNemar instead of "it's 3 points higher"

Every headline number carries its bootstrap CI (B = 10,000, fixed seed) and
its n. Paired comparisons use the **exact** McNemar test — exact two-sided
binomial p, exact Clopper–Pearson CI on the discordant difference — no normal
approximation at n = 25.

And degenerate cases are reported as data, not hidden: P1's 25-pair base-vs-LoRA
McNemar came out 0+ / 0− discordant. A hand-wavy eval would have printed "no
significant difference" and moved on. The harness made the zero-discordance a
first-class, visible result — which, as section 8 shows, was the clue.

## 5. Seed variance: what greedy decoding hides

P1's eval was greedy, so its numbers were deterministic — and its *variance*
was unknown. Re-running the 230 tasks sampled at temperature 0.7 with seeds
1/2/3 (1,380 rows) put a number on it: pass rate on the 115-row math set was
**41 / 49 / 51** across seeds — a ±10-row swing that no single greedy run will
ever show you. (Per-seed McNemar is degenerate at this n — 0 discordant,
p = 1.0 — and is reported as such, not papered over.)

## 6. The CI gate that has never failed a run (honesty clause)

`gate` compares a run's summary against a committed baseline: per-metric
min/max delta and CI floors, a judge-coverage guard, and explicit exit codes
(0 pass / 1 regression / 2 error). Acceptance was demonstrated with planted
regressions: a −0.05 regression fails with exit 1; a 90 % coverage fixture
trips the guard with exit 2. The Actions job runs a 30-task deterministic
smoke on every push (it skips cleanly when the API secret is absent).

Honesty clause, per the plan: it has never failed a *real* run. It will,
eventually — and when it does, that is the feature, not the bug.

## 7. Cost: $0

The entire final gate — the 230-task reproduction, the 1,380-row seed study,
the fixed-adapter re-evaluation, and all 2,325 fresh judge rows (100 % parse)
— ran on an owned RTX 3090: **$0 GPU, $0 judge** (~24.4 h of owned GPU time,
2,070 generations). The hosted judge endpoint returned 402 (balance
exhausted) on the day of the final run, so the same 32B judge ran **local**,
behind a stdlib OpenAI-compatible server — zero harness code changes, and a
255-row bridge run *measured* the local-vs-API offset (+0.035 / +0.024 /
+0.200 per dimension) instead of assuming it. The only money ever spent on
judging is the archived pre-402 API rows (459 + 315), and those are never
mixed with local rows.

## 8. The reproduction that found the bug the previous project couldn't

The final acceptance bar: reproduce P1's published numbers from the recorded
outputs alone. It reproduced them — 51/115 vs P1's 52/115 (one row, every
flip reconciled), word cap 212/230 and peak VRAM 19.3 GB exact, judge means
matching the like-for-like reference. And while doing it, it exposed the bug:

P1's "base vs LoRA" comparison produced **byte-identical outputs** — 25/25 on
the paired set in P1's own committed data, 230/230 on a fresh reproduction.
The published LoRA adapter was a **silent no-op**: it had been saved against
the multimodal parent's `model.language_model.*` key layout, but the current
stack resolves the text-only model to `model.layers.*`, so PEFT matched
**none** of the adapter's 992 language keys (it logged exactly that) and
loaded zero-initialized LoRA layers. Delta exactly 0. The training was real;
the adapter just never got switched on.

The harness didn't cause this and couldn't have caught it by design. It
caught it by *reproducing*: byte-for-byte parity is only achievable if you
re-run the whole pipeline, and re-running the whole pipeline is exactly where
"lora == base on every row" stops being an anomaly and becomes a finding.

**The punchline.** A deterministic key remap — 992 keys renamed, 220
exactly-zero vision tensors dropped, *no weights changed*, ~2 min on CPU —
loads cleanly. Re-evaluated on the same 230 tasks under P1's exact greedy
recipe: **71/115 (61.7 %) exact match vs the base's 51/115 (44.3 %)**;
McNemar on the 101 both-answered pairs 30+ / 11−, **p = 0.0043** (95 % CI
[0.14, 0.72]); word cap 224/230 (97.4 %) vs 212/230; step-structure 75 % vs
30 %; 230/230 outputs differing from base. The fine-tune was genuinely good.
P1 just never had it switched on.

The published adapter on the Hugging Face Hub now carries the fixed version;
the original is preserved at a tag for as-is reproduction, and the repo and
the Hub both carry a dated post-hoc note — and an apology to anyone who
downloaded in the window.

## Reproduce

```bash
git clone https://github.com/di-leo-angelo/ml-ai-portfolio.git
cd ml-ai-portfolio
uv sync --extra dev

# CPU-only parity check: no GPU, no network, no keys.
uv run python -m llm_eval_harness import-generations \
    --input projects/qwen-qlora/reports/auto_eval/raw_outputs.jsonl \
    --output projects/llm-eval-harness/reports/qwen-qlora-dogfood/generations.jsonl
uv run python -m llm_eval_harness grade \
    --config projects/llm-eval-harness/configs/dogfood_p1.toml
```

Expect `[lora] n=230 exact=45% (52/115) steps=30% under-cap=92%` — P1's own
numbers, from P1's own outputs. The full chain (model downloads, pinned
adapter revisions, every stage command) is in
[`reports/m6-final-report.md`, section 10](https://github.com/di-leo-angelo/ml-ai-portfolio/blob/main/projects/llm-eval-harness/reports/m6-final-report.md).
