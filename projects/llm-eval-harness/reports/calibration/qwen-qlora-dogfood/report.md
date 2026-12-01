# Judge calibration: qwen-qlora-dogfood

Generated 2026-12-01T19:01:07.704279+00:00 by llm-eval-harness (schema 1).

- Judge: Qwen/Qwen3-32B-AWQ (rubric custom)
- Human labels: C:\Users\Angelo\Documents\GitHub\ml-ai-portfolio\projects\llm-eval-harness\data\human_labels\tutor_labels.jsonl - 120 rows, annotators: model:work:chat, self
- Joined on (task_id, condition): 120 of 120 labels (0 unmatched), vs 255 judge rows.
- **Decision rule:** a dimension is gate-worthy iff spearman >= 0.6 and |bias| <= 0.5; otherwise report-only. Undefined Spearman (n < 2 or zero variance) is report-only.

| dimension | n | Spearman | Pearson | kappa strict | kappa (±1) | kappa weighted | bias 95% CI | verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| completeness | 120 | 0.247 | 0.206 | 0.139 | 0.133 | 0.135 | +0.592 [+0.350, +0.858] | **report-only** |
| correctness | 120 | 0.385 | 0.357 | 0.186 | 0.449 | 0.276 | +0.300 [+0.183, +0.433] | **report-only** |
| format | 120 | 0.400 | 0.416 | -0.036 | 0.185 | 0.182 | +1.242 [+1.075, +1.408] | **report-only** |

## completeness

| human \ judge | 1 | 2 | 3 | 4 | 5 |
| --- | --- | --- | --- | --- | --- |
| 1 | 0 | 0 | 1 | 5 | 7 |
| 2 | 0 | 0 | 0 | 0 | 6 |
| 3 | 0 | 2 | 1 | 4 | 8 |
| 4 | 0 | 0 | 0 | 3 | 5 |
| 5 | 0 | 0 | 3 | 9 | 66 |

Verdict: **report-only** - Spearman 0.247 < 0.6; |bias| 0.592 > 0.5. This dimension may appear in reports but must not drive the CI gate or a go/no-go decision.

## correctness

| human \ judge | 1 | 2 | 3 | 4 | 5 |
| --- | --- | --- | --- | --- | --- |
| 1 | 0 | 0 | 0 | 0 | 0 |
| 2 | 0 | 0 | 0 | 1 | 2 |
| 3 | 0 | 0 | 0 | 5 | 3 |
| 4 | 0 | 0 | 2 | 7 | 24 |
| 5 | 0 | 0 | 0 | 5 | 71 |

Verdict: **report-only** - Spearman 0.385 < 0.6. This dimension may appear in reports but must not drive the CI gate or a go/no-go decision.

## format

| human \ judge | 1 | 2 | 3 | 4 | 5 |
| --- | --- | --- | --- | --- | --- |
| 1 | 0 | 0 | 6 | 1 | 4 |
| 2 | 0 | 0 | 0 | 3 | 7 |
| 3 | 0 | 0 | 4 | 14 | 11 |
| 4 | 0 | 0 | 1 | 12 | 56 |
| 5 | 0 | 0 | 0 | 0 | 1 |

Verdict: **report-only** - Spearman 0.400 < 0.6; |bias| 1.242 > 0.5. This dimension may appear in reports but must not drive the CI gate or a go/no-go decision.

## Reading this report

Rows are human scores, columns judge scores; the diagonal is exact agreement. Mass stacked on the 5 column with a positive bias is the judge's ceiling saturation (it cannot tell a 4 from a 5), which is what the weighted kappa and the (±1) kappa separate from genuine disagreement. The gate (M5) may only use gate-worthy dimensions.
