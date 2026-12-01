# M4 reference labeling - how it works

Everything is in `data/human_labels/` (gitignored). The tooling is two
files in `tools/` (+ this file).

## Reference labeler (design change, 2026-12-01)

The 120-item set was originally drawn for a **human** labeler (~2-3 h in
the UI below). Human labeling was replaced by a **different model running
the set one by one**: the OpenCode assistant model (provider `work`,
model `chat`) scores each item on correctness / format / completeness +
pass with the PLAN section 3.4 rubric anchors, and independently
re-derives every math final answer (numerically, Python) before scoring
it. The labeler is a different model from both the judge
(Qwen/Qwen3-32B-AWQ) and the subject (Qwen3.8-27B+LoRA) - this avoids
the same-family agreement inflation measured in T3.

- Model-labeled rows carry `annotator: "model:work:chat"`.
- The 6 items already labeled in the UI carry `annotator: "self"` and
  take precedence for those items.
- Caveats (also in PLAN section 5): the reference is a strong model, not
  a human - the calibration measures judge-vs-reference consistency, not
  human validity; and the labeler is the assistant's runtime model, not a
  pinned public release.

## Prepare the set (already done, 2026-11-24)

```
python tools/prep_labels.py
```

- Draws **120 answers** (protocol: 100-150) from the dogfood generations
  (230 lora + 25 base), deterministic (seed 1337) - re-running produces
  the identical set.
- **~80% stratified**: proportional by subject x difficulty across all
  30 cells (the `stratum` field records which cell each item came from).
- **~20% deliberate hard slice** (per protocol):
  - `hard:long` - 8 longest answers
  - `hard:wrong-math` - 8 answers with a visibly wrong final answer
    (deterministic grader `exact_match = false` on math rows)
  - `hard:base` - 6 base-condition outputs (including the one base row
    with a wrong math answer)
  - `hard:mediocre` - 2 lora answers the judge scored <= 3 on some
    dimension
- Writes `label_set.jsonl` (the items) and `labeling.html` (the UI with
  the set embedded - a single self-contained file, no server, no network).

## Spot-check / human override (the UI)

The UI remains the way a human inspects, spot-checks, or overrides any
item (including the model's labels once the label file exists).

1. Open `data/human_labels/labeling.html` in any browser (double-click).
2. One screen = one model answer to the question shown. The reference
   answer is collapsed by default - score the model answer on its own
   merits first; expand the reference if you want to check a claim.
   Math answers arrive as raw LaTeX (that is what the judge scored);
   the header **Math: ON/OFF** button (default ON) renders the LaTeX
   via KaTeX (CDN) for readability. Genuinely broken LaTeX stays
   visibly broken in both views, and non-LaTeX defects (a leaked `
</think>` block, a "We need answer user:" preamble) are visible in both
   views. Score `format` on what the model actually produced - toggle
   OFF to see exactly what the judge saw.
3. Score each item:

   | Key / control | Action |
   | --- | --- |
   | `1`-`5` | score the next unrated dimension (correctness -> format -> completeness) |
   | `Y` / `N` | pass yes / no ("would you accept this as a good tutor reply?") |
   | `Enter` or `->` / `<-` | next / previous |
   | auto-advance | on by default - item flips to the next once complete (toggle in the footer) |
   | dot grid | jump to any item (green = complete, yellow = partial) |

   An optional notes box is on every item. Each item takes ~1-2 min, so
   the full set is ~2-3 h; progress auto-saves in the browser
   (localStorage) mid-session. If the page shows a yellow banner
   ("blocks persistent storage"), work in shorter sessions and hit
   **Backup progress** every ~15 items; **Restore** reloads a backup at
   the start of a session.
4. When done (or at any checkpoint), **Download labels** produces
   `tutor_labels.jsonl` with only the *complete* items. Save it to
   `data/human_labels/tutor_labels.jsonl` (a human-downloaded file
   replaces the model labels for the items it covers).

## Label format (PLAN section 3.4)

```json
{"task_id": "p1_9999", "condition": "lora",
 "scores": {"correctness": 4, "format": 5, "completeness": 4},
 "pass": true, "notes": "", "annotator": "self"}
```

The `task_id` above is fictitious; the block only illustrates the file
format. Do not let example scores anchor you - every item is scored
from the rubric alone.

Deviation from the PLAN example, intentional: the dogfood judge scores
exactly three dimensions (correctness / format / completeness - the P1
rubric), so labels are restricted to those three. M4 calibration
compares reference vs. judge on the same dimensions; labeling
tone/safety/helpfulness would calibrate nothing.

## What M4 does with it

`calibrate --run qwen-qlora-dogfood --labels
data/human_labels/tutor_labels.jsonl` joins the labels to the judge
store on `(task_id, condition)` and reports, per dimension: Spearman /
Pearson / kappa / bias / the 5x5 confusion matrix, and marks each
dimension gate-worthy or report-only. (M4 builds that command.)
