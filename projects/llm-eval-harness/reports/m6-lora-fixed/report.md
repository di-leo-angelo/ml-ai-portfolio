# Run report: m6-lora-fixed

Generated 2026-12-05T01:52:17.107463+00:00 by llm-eval-harness 0.1.0 (summary schema 1).

| metric | value | 95% CI | n |
| --- | --- | --- | --- |
| exact_match.pass_rate | 0.6762 | [0.5810, 0.7619] | 105 |
| exact_match.abstention_rate | 0.0870 | - | 115 |
| format.word_count.p95 | 335.4000 | - | 230 |
| judge.coverage | 1.0000 | - | 230 |
| judge.parse_json_rate | 0.7130 | - | 230 |
| judge.correctness.mean | 4.8696 | [4.8130, 4.9217] | 230 |
| judge.format.mean | 4.7652 | [4.6783, 4.8435] | 230 |
| judge.completeness.mean | 4.7391 | [4.6478, 4.8174] | 230 |

Parse coverage: 1.0000 (printed next to every judge metric per section 6).

## Exact match by condition

| condition | passed | answered | abstained | math rows |
| --- | --- | --- | --- | --- |
| lora_fixed | 71 | 105 | 10 | 115 |

## Judge means by condition

| condition | completeness | correctness | format | n |
| --- | --- | --- | --- | --- |
| lora_fixed | 4.7390 | 4.8700 | 4.7650 | 230 |

## Provenance

- Tasks file: projects/qwen-qlora/data/test.jsonl
- Git commit: 08e75564fb99605d6f027446819dfef9a9935ee4
- Judge: Qwen/Qwen3-32B (local NF4) (rubric custom-v2)
- Rows: 230 generations, 230 graded, 230 judged.
