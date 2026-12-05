# Run report: qwen-qlora-dogfood-v2

Generated 2026-12-01T19:48:40.429476+00:00 by llm-eval-harness 0.1.0 (summary schema 1).

| metric | value | 95% CI | n |
| --- | --- | --- | --- |
| exact_match.pass_rate | 0.5603 | [0.4655, 0.6466] | 116 |
| exact_match.abstention_rate | 0.1077 | - | 130 |
| format.word_count.p95 | 356.0000 | - | 255 |
| judge.coverage | 1.0000 | - | 255 |
| judge.parse_json_rate | 1.0000 | - | 255 |
| judge.correctness.mean | 4.6078 | [4.5216, 4.6941] | 255 |
| judge.format.mean | 4.3529 | [4.2431, 4.4667] | 255 |
| judge.completeness.mean | 4.1216 | [3.9686, 4.2706] | 255 |

Parse coverage: 1.0000 (printed next to every judge metric per section 6).

## Exact match by condition

| condition | passed | answered | abstained | math rows |
| --- | --- | --- | --- | --- |
| base | 13 | 14 | 1 | 15 |
| lora | 52 | 102 | 13 | 115 |

## Judge means by condition

| condition | completeness | correctness | format | n |
| --- | --- | --- | --- | --- |
| base | 4.2800 | 4.7600 | 4.5200 | 25 |
| lora | 4.1040 | 4.5910 | 4.3350 | 230 |

## Provenance

- Tasks file: projects/qwen-qlora/data/test.jsonl (sha256 52b6cd95d48c...)
- Git commit: 9007f80c1bc6806fee01112c3e0e0c030d82cdab
- Judge: Qwen/Qwen3-32B-AWQ (rubric custom-v2)
- Rows: 255 generations, 255 graded, 255 judged.
