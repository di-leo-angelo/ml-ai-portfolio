# Run report: qwen-qlora-dogfood

Generated 2026-11-24T22:43:19.864156+00:00 by llm-eval-harness 0.1.0 (summary schema 1).

| metric | value | 95% CI | n |
| --- | --- | --- | --- |
| exact_match.pass_rate | 0.5603 | [0.4655, 0.6466] | 116 |
| exact_match.abstention_rate | 0.1077 | - | 130 |
| format.word_count.p95 | 356.0000 | - | 255 |
| judge.coverage | 1.0000 | - | 255 |
| judge.parse_json_rate | 1.0000 | - | 255 |
| judge.correctness.mean | 4.8549 | [4.8039, 4.9020] | 255 |
| judge.format.mean | 4.6353 | [4.5608, 4.7059] | 255 |
| judge.completeness.mean | 4.7333 | [4.6588, 4.8039] | 255 |

Parse coverage: 1.0000 (printed next to every judge metric per section 6).

## Exact match by condition

| condition | passed | answered | abstained | math rows |
| --- | --- | --- | --- | --- |
| base | 13 | 14 | 1 | 15 |
| lora | 52 | 102 | 13 | 115 |

## Judge means by condition

| condition | completeness | correctness | format | n |
| --- | --- | --- | --- | --- |
| base | 4.7200 | 4.8400 | 4.6800 | 25 |
| lora | 4.7350 | 4.8570 | 4.6300 | 230 |

## Provenance

- Tasks file: projects/qwen-qlora/data/test.jsonl (sha256 52b6cd95d48c...)
- Git commit: e27c4f3382d15219815a3c47b7ef2884d6e4e5c6
- Judge: Qwen/Qwen3-32B-AWQ (rubric custom)
- Rows: 255 generations, 255 graded, 255 judged.
