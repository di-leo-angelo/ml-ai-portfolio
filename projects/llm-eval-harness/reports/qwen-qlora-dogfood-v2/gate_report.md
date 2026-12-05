# Gate report: qwen-qlora-dogfood-v2

Verdict: **PASS** (exit code 0). Baseline: `projects\llm-eval-harness\baselines\tutor.json` - run qwen-qlora-dogfood-v2. Config: `projects\llm-eval-harness\configs\gate.toml`.

| metric | baseline | new | delta | thresholds | checked | verdict |
| --- | --- | --- | --- | --- | --- | --- |
| exact_match.pass_rate | +0.5603 | +0.5603 | +0.0000 | ci_low_min=0.3, min_delta=-0.02 | yes | pass |
| format.word_count.p95 | +356.0000 | +356.0000 | +0.0000 | max_delta=50 | yes | pass |
| judge.completeness.mean | +4.1216 | +4.1216 | +0.0000 | check=False | no | report-only |
| judge.correctness.mean | +4.6078 | +4.6078 | +0.0000 | check=False, min_delta=0.0 | no | report-only |
| judge.format.mean | +4.3529 | +4.3529 | +0.0000 | check=False | no | report-only |

Guards:
- judge_coverage_min = 0.95: value 1.0 -> pass

Note: report-only metrics (checked = no) may appear in this report but must not drive the gate or a go/no-go decision (PLAN sections 5 and 7).
