# Run report: m6-repro

Generated 2026-12-05T01:52:23.029605+00:00 by llm-eval-harness 0.1.0 (summary schema 1).

| metric | value | 95% CI | n |
| --- | --- | --- | --- |
| exact_match.pass_rate | 0.5000 | [0.4314, 0.5686] | 204 |
| exact_match.abstention_rate | 0.1130 | - | 230 |
| format.word_count.p95 | 358.0000 | - | 460 |
| judge.coverage | 1.0000 | - | 460 |
| judge.parse_json_rate | 0.4130 | - | 460 |
| judge.correctness.mean | 4.6935 | [4.6370, 4.7478] | 460 |
| judge.format.mean | 4.4739 | [4.3957, 4.5500] | 460 |
| judge.completeness.mean | 4.4043 | [4.3217, 4.4848] | 460 |

Parse coverage: 1.0000 (printed next to every judge metric per section 6).

## Exact match by condition

| condition | passed | answered | abstained | math rows |
| --- | --- | --- | --- | --- |
| base | 51 | 102 | 13 | 115 |
| lora | 51 | 102 | 13 | 115 |

## Judge means by condition

| condition | completeness | correctness | format | n |
| --- | --- | --- | --- | --- |
| base | 4.3870 | 4.6780 | 4.4570 | 230 |
| lora | 4.4220 | 4.7090 | 4.4910 | 230 |

## Provenance

- Tasks file: projects/qwen-qlora/data/test.jsonl
- Git commit: 08e75564fb99605d6f027446819dfef9a9935ee4
- Judge: Qwen/Qwen3-32B (local NF4) (rubric custom-v2)
- Rows: 460 generations, 460 graded, 460 judged.
