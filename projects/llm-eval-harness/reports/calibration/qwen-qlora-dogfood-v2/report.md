# Judge calibration: qwen-qlora-dogfood-v2

Generated 2026-12-01T19:45:16.550528+00:00 by llm-eval-harness (schema 1).

- Judge: Qwen/Qwen3-32B-AWQ (rubric custom-v2)
- Human labels: C:\Users\Angelo\Documents\GitHub\ml-ai-portfolio\projects\llm-eval-harness\data\human_labels\tutor_labels.jsonl - 120 rows, annotators: model:work:chat, self
- Joined on (task_id, condition): 120 of 120 labels (0 unmatched), vs 255 judge rows.
- **Decision rule:** a dimension is gate-worthy iff spearman >= 0.6 and |bias| <= 0.5; otherwise report-only. Undefined Spearman (n < 2 or zero variance) is report-only.

| dimension | n | Spearman | Pearson | kappa strict | kappa (±1) | kappa weighted | bias 95% CI | verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| completeness | 120 | 0.381 | 0.364 | 0.137 | 0.335 | 0.361 | -0.100 [-0.367, +0.167] | **report-only** |
| correctness | 120 | 0.459 | 0.424 | 0.305 | 0.561 | 0.423 | +0.033 [-0.108, +0.175] | **report-only** |
| format | 120 | 0.536 | 0.471 | 0.018 | 0.313 | 0.319 | +0.950 [+0.767, +1.133] | **report-only** |

## completeness

| human \ judge | 1 | 2 | 3 | 4 | 5 |
| --- | --- | --- | --- | --- | --- |
| 1 | 0 | 5 | 4 | 1 | 3 |
| 2 | 0 | 2 | 1 | 0 | 3 |
| 3 | 0 | 8 | 1 | 2 | 4 |
| 4 | 0 | 2 | 1 | 1 | 4 |
| 5 | 1 | 8 | 8 | 7 | 54 |

Verdict: **report-only** - Spearman 0.381 < 0.6. This dimension may appear in reports but must not drive the CI gate or a go/no-go decision.

## correctness

| human \ judge | 1 | 2 | 3 | 4 | 5 |
| --- | --- | --- | --- | --- | --- |
| 1 | 0 | 0 | 0 | 0 | 0 |
| 2 | 0 | 0 | 0 | 1 | 2 |
| 3 | 0 | 1 | 4 | 2 | 1 |
| 4 | 0 | 1 | 6 | 10 | 16 |
| 5 | 0 | 0 | 3 | 9 | 64 |

Verdict: **report-only** - Spearman 0.459 < 0.6. This dimension may appear in reports but must not drive the CI gate or a go/no-go decision.

## format

| human \ judge | 1 | 2 | 3 | 4 | 5 |
| --- | --- | --- | --- | --- | --- |
| 1 | 0 | 1 | 7 | 1 | 2 |
| 2 | 0 | 0 | 3 | 3 | 4 |
| 3 | 1 | 2 | 12 | 6 | 8 |
| 4 | 0 | 0 | 7 | 6 | 56 |
| 5 | 0 | 0 | 0 | 0 | 1 |

Verdict: **report-only** - Spearman 0.536 < 0.6; |bias| 0.950 > 0.5. This dimension may appear in reports but must not drive the CI gate or a go/no-go decision.

## Reading this report

Rows are human scores, columns judge scores; the diagonal is exact agreement. Mass stacked on the 5 column with a positive bias is the judge's ceiling saturation (it cannot tell a 4 from a 5), which is what the weighted kappa and the (±1) kappa separate from genuine disagreement. The gate (M5) may only use gate-worthy dimensions.
