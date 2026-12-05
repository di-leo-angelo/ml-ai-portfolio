# Run report: m6-seeds

Generated 2026-12-05T01:52:16.691931+00:00 by llm-eval-harness 0.1.0 (summary schema 1).

| metric | value | 95% CI | n |
| --- | --- | --- | --- |
| exact_match.pass_rate | 0.4812 | [0.4420, 0.5222] | 586 |
| exact_match.abstention_rate | 0.1507 | - | 690 |
| format.word_count.p95 | 359.0000 | - | 1380 |
| judge.coverage | 1.0000 | - | 1380 |
| judge.parse_json_rate | 0.4783 | - | 1380 |
| judge.correctness.mean | 4.7051 | [4.6761, 4.7341] | 1380 |
| judge.format.mean | 4.3768 | [4.3319, 4.4225] | 1380 |
| judge.completeness.mean | 4.3449 | [4.2986, 4.3906] | 1380 |

Parse coverage: 1.0000 (printed next to every judge metric per section 6).

## Exact match by condition

| condition | passed | answered | abstained | math rows |
| --- | --- | --- | --- | --- |
| base_s1 | 41 | 95 | 20 | 115 |
| base_s2 | 49 | 97 | 18 | 115 |
| base_s3 | 51 | 101 | 14 | 115 |
| lora_s1 | 41 | 95 | 20 | 115 |
| lora_s2 | 49 | 97 | 18 | 115 |
| lora_s3 | 51 | 101 | 14 | 115 |

## Judge means by condition

| condition | completeness | correctness | format | n |
| --- | --- | --- | --- | --- |
| base_s1 | 4.4130 | 4.6830 | 4.4220 | 230 |
| base_s2 | 4.3090 | 4.6830 | 4.3480 | 230 |
| base_s3 | 4.3090 | 4.6910 | 4.3570 | 230 |
| lora_s1 | 4.4520 | 4.7700 | 4.4740 | 230 |
| lora_s2 | 4.3220 | 4.7000 | 4.3700 | 230 |
| lora_s3 | 4.2650 | 4.7040 | 4.2910 | 230 |

## Provenance

- Tasks file: projects/qwen-qlora/data/test.jsonl
- Git commit: 08e75564fb99605d6f027446819dfef9a9935ee4
- Judge: Qwen/Qwen3-32B (local NF4) (rubric custom-v2)
- Rows: 1380 generations, 1380 graded, 1380 judged.
