"""M6 final stats: reproduction gate vs P1's published numbers + seed variance.

Runs AFTER the M6 generation runs are complete (and graded + judged):
  - repro run:   projects/llm-eval-harness/reports/m6-repro/
  - seeds run:   projects/llm-eval-harness/reports/m6-seeds/
  - P1 redo:     projects/llm-eval-harness/reports/m6-lora-fixed/
                 (the actually-applied remapped adapter on the 230 tasks)
  - bridge:      projects/llm-eval-harness/reports/qwen-qlora-dogfood-v2-local/
                 (local re-judge of the 255 imported P1 rows; measures the
                 local-vs-API judge offset instead of assuming it)

Inputs (all local, all committed or run artifacts):
  - new run dirs (generations/grades/judge_scores)
  - P1 committed reference:
      projects/qwen-qlora/reports/auto_eval/raw_outputs.jsonl
  - imported P1 generations + v2 judge store (the like-for-like judge
    reference): reports/qwen-qlora-dogfood[/v2]/
  - M4 v2 calibration: reports/calibration/qwen-qlora-dogfood-v2/agreement.json

Writes reports/m6_stats.json (repo, force-added) and prints a markdown
digest. Uses the harness stats layer (bootstrap_ci, mcnemar) for the CIs
and the exact McNemar p-values, so the report cites the same code the
tests cover.

CPU-only. Run from the repo root (or anywhere - paths are derived from
this file):

    python projects/llm-eval-harness/tools/m6_stats.py
"""

from __future__ import annotations

import difflib
import json
import sys
from pathlib import Path

HARNESS = Path(__file__).resolve().parents[1]
REPO = HARNESS.parent.parent
sys.path.insert(0, str(HARNESS / "src"))

from llm_eval_harness.stats import bootstrap_ci, mcnemar, spearman  # noqa: E402

REPRO = HARNESS / "reports/m6-repro"
SEEDS = HARNESS / "reports/m6-seeds"
LORA_FIXED = HARNESS / "reports/m6-lora-fixed"
P1_RAW = REPO / "projects/qwen-qlora/reports/auto_eval/raw_outputs.jsonl"
DOG_V2_JUDGE = HARNESS / "reports/qwen-qlora-dogfood-v2/judge_scores.jsonl"
DOG_V2_LOCAL = HARNESS / "reports/qwen-qlora-dogfood-v2-local/judge_scores.jsonl"
CALIB = HARNESS / "reports/calibration/qwen-qlora-dogfood-v2/agreement.json"
OUT = HARNESS / "reports/m6_stats.json"

PAIR_SEEDS = ("lora_s1", "lora_s2", "lora_s3")
BASE_SEEDS = ("base_s1", "base_s2", "base_s3")


def load_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def norm(text: str) -> str:
    return " ".join(text.split())


def sim(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, a, b).ratio()


def p1_style(grades: list[dict], condition: str) -> dict:
    """P1's published aggregation: rows of `condition`, all-math denominator
    (ungradable 'none' counts as a miss), word cap over all rows."""
    rows = [r for r in grades if r["condition"] == condition]
    math = [r for r in rows if r["math"]]
    passed = sum(1 for r in math if r["exact_match"] is True)
    cap = sum(1 for r in rows if r["within_word_cap"])
    return {
        "rows": len(rows),
        "math": len(math),
        "passed": passed,
        "pass_rate_p1_style": passed / len(math) if math else None,
        "word_cap": cap / len(rows) if rows else None,
        "word_cap_n": cap,
    }


def answered_pass(grades: list[dict], condition: str) -> dict[str, int | None]:
    rows = [
        r
        for r in grades
        if r["condition"] == condition and r["exact_match"] in (True, False)
    ]
    return {str(r["task_id"]): 1 if r["exact_match"] is True else 0 for r in rows}


def judge_means(judge_rows: list[dict], condition: str | None) -> dict:
    rows = (
        judge_rows
        if condition is None
        else [r for r in judge_rows if r["condition"] == condition]
    )
    out: dict = {}
    for dim in ("correctness", "format", "completeness"):
        vals = [r[dim] for r in rows if isinstance(r.get(dim), int)]
        if len(vals) >= 2:
            ci = bootstrap_ci(vals)
            out[dim] = {"mean": ci["value"], "ci": ci["ci"], "n": ci["n"]}
        elif vals:
            out[dim] = {"mean": sum(vals) / len(vals), "ci": None, "n": len(vals)}
    return out


def mcnemar_pair(
    a_pass: dict[str, int | None], b_pass: dict[str, int | None], ids: list[str]
) -> dict | None:
    pairs_a = [a_pass[i] for i in ids if i in a_pass and i in b_pass]
    pairs_b = [b_pass[i] for i in ids if i in a_pass and i in b_pass]
    if len(pairs_a) < 2:
        return None
    return mcnemar(pairs_a, pairs_b)


def byte_identity(a: dict[str, str], b: dict[str, str]) -> dict:
    common = [t for t in a if t in b]
    same = sum(1 for t in common if a[t] == b[t])
    return {"pairs": len(common), "identical": same}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    repro_gen = load_jsonl(REPRO / "generations.jsonl")
    repro_grades = load_jsonl(REPRO / "grades.jsonl")
    repro_judge = load_jsonl(REPRO / "judge_scores.jsonl")

    # P1 redo + bridge files (conditional: stats may run before they exist).
    lf_gen_path = LORA_FIXED / "generations.jsonl"
    lf_grades_path = LORA_FIXED / "grades.jsonl"
    lf_judge_path = LORA_FIXED / "judge_scores.jsonl"
    lf_gen = load_jsonl(lf_gen_path) if lf_gen_path.is_file() else []
    lf_grades = load_jsonl(lf_grades_path) if lf_grades_path.is_file() else []
    lf_judge = load_jsonl(lf_judge_path) if lf_judge_path.is_file() else []
    bridge_local = load_jsonl(DOG_V2_LOCAL) if DOG_V2_LOCAL.is_file() else []

    # --- P1 reference outputs (committed) --------------------------------
    p1_raw = load_jsonl(P1_RAW)
    p1_lora_out = {
        r["key"].split(":")[0]: r["output"] for r in p1_raw if r["condition"] == "lora"
    }
    p1_base_ids = sorted(
        int(r["key"].split(":")[0]) for r in p1_raw if r["condition"] == "base"
    )
    p1_base_out = {
        r["key"].split(":")[0]: r["output"] for r in p1_raw if r["condition"] == "base"
    }
    pair25_ids = [f"p1_{i:04d}" for i in p1_base_ids]

    # --- 1. output agreement: new greedy vs P1 greedy ---------------------
    def agreement(condition_new: str, p1_out: dict[str, str], ids: list[str] | None):
        new = {
            r["task_id"]: r["output"]
            for r in repro_gen
            if r["condition"] == condition_new
        }
        exact = norm_exact = 0
        sims = []
        for tid in ids:
            p1_key = str(int(tid.split("_")[1]) - 1)
            if p1_key not in p1_out or tid not in new:
                continue
            a, b = new[tid], p1_out[p1_key]
            exact += int(a == b)
            norm_exact += int(norm(a) == norm(b))
            sims.append(sim(norm(a), norm(b)))
        return {
            "pairs": len(sims),
            "exact_equal": exact,
            "normalized_equal": norm_exact,
            "mean_similarity": sum(sims) / len(sims) if sims else None,
            "min_similarity": min(sims) if sims else None,
            "below_0.9": sum(1 for s in sims if s < 0.9),
        }

    lora_ids = [f"p1_{i:04d}" for i in range(len(p1_lora_out))]
    repro_lora = {
        r["task_id"]: r["output"] for r in repro_gen if r["condition"] == "lora"
    }
    repro_base = {
        r["task_id"]: r["output"] for r in repro_gen if r["condition"] == "base"
    }

    stats: dict = {
        "repro": {
            "output_agreement_lora": agreement("lora", p1_lora_out, lora_ids),
            "output_agreement_base_25": agreement("base", p1_base_out, pair25_ids),
            "p1_style_lora": p1_style(repro_grades, "lora"),
            "p1_style_base": p1_style(repro_grades, "base"),
            "p1_style_published": {
                "pass_rate": "52/115 = 0.4522",
                "word_cap": "212/230 = 0.9217 (92%)",
            },
            "judge_means_lora": judge_means(repro_judge, "lora"),
            "judge_means_base": judge_means(repro_judge, "base"),
            "judge_means_pooled": judge_means(repro_judge, None),
            # the no-op-adapter evidence, computed here:
            "lora_vs_base_identity_fresh": byte_identity(repro_lora, repro_base),
            "lora_vs_base_identity_p1_own_data": byte_identity(
                {f"p1_{int(k) + 1:04d}": p1_lora_out[k] for k in p1_base_out},
                {f"p1_{int(k) + 1:04d}": v for k, v in p1_base_out.items()},
            ),
        }
    }

    # --- like-for-like judge reference: imported P1 outputs, v2 rubric ----
    dog_v2 = load_jsonl(DOG_V2_JUDGE)
    stats["repro"]["judge_reference_imported_p1_v2"] = {
        "lora": judge_means(dog_v2, "lora"),
        "pooled": judge_means(dog_v2, None),
        "n_rows": len(dog_v2),
    }

    # --- 2. McNemar: base vs lora -----------------------------------------
    lora_pass = answered_pass(repro_grades, "lora")
    base_pass = answered_pass(repro_grades, "base")
    stats["repro"]["mcnemar_25_pairs"] = mcnemar_pair(lora_pass, base_pass, pair25_ids)
    stats["repro"]["mcnemar_230_pairs"] = mcnemar_pair(
        lora_pass, base_pass, sorted(lora_pass)
    )
    # reference: P1's own imported outputs, same 25 pairs
    dog_grades = load_jsonl(HARNESS / "reports/qwen-qlora-dogfood/grades.jsonl")
    stats["repro"]["mcnemar_25_pairs_p1_reference"] = mcnemar_pair(
        answered_pass(dog_grades, "lora"),
        answered_pass(dog_grades, "base"),
        pair25_ids,
    )

    # --- 3. seed variance ---------------------------------------------------
    seeds_gen = load_jsonl(SEEDS / "generations.jsonl")
    seeds_grades = load_jsonl(SEEDS / "grades.jsonl")
    seeds_judge = load_jsonl(SEEDS / "judge_scores.jsonl")
    per_seed = {}
    seed_identity = {}
    for lora_cond, base_cond, seed in zip(
        PAIR_SEEDS, BASE_SEEDS, (1, 2, 3), strict=True
    ):
        lp = answered_pass(seeds_grades, lora_cond)
        bp = answered_pass(seeds_grades, base_cond)
        per_seed[f"seed_{seed}"] = {
            "p1_style_lora": p1_style(seeds_grades, lora_cond),
            "judge_means_lora": judge_means(seeds_judge, lora_cond),
            "mcnemar_25_pairs": mcnemar_pair(lp, bp, pair25_ids),
            "n_lora_rows": sum(1 for r in seeds_grades if r["condition"] == lora_cond),
        }
        seed_identity[f"seed_{seed}"] = byte_identity(
            {
                r["task_id"]: r["output"]
                for r in seeds_gen
                if r["condition"] == lora_cond
            },
            {
                r["task_id"]: r["output"]
                for r in seeds_gen
                if r["condition"] == base_cond
            },
        )

    # cross-seed output agreement on lora rows (normalized)
    new_lora = {
        s: {r["task_id"]: norm(r["output"]) for r in seeds_gen if r["condition"] == s}
        for s in PAIR_SEEDS
    }
    all_ids = sorted(new_lora[PAIR_SEEDS[0]])
    agree3 = agree2 = 0
    for tid in all_ids:
        outs = {new_lora[s].get(tid) for s in PAIR_SEEDS}
        outs.discard(None)
        if len(outs) == 1:
            agree3 += 1
        elif len(outs) == 2:
            agree2 += 1
    # exact-match pass/fail agreement across seeds (math, answered only)
    pass_by_seed = [answered_pass(seeds_grades, s) for s in PAIR_SEEDS]
    flip = 0
    for tid in all_ids:
        vals = {p.get(tid) for p in pass_by_seed}
        vals.discard(None)
        if len(vals) > 1:
            flip += 1
    stats["seeds"] = {
        "per_seed": per_seed,
        "cross_seed": {
            "lora_rows": len(all_ids),
            "all3_identical": agree3,
            "exactly2_identical": agree2,
            "all3_different": len(all_ids) - agree3 - agree2,
            "exact_match_flips_across_seeds": flip,
            "lora_vs_base_identity": seed_identity,
        },
    }

    # --- 3b. P1 redo: actually-applied remapped adapter ----------------------
    if lf_gen and lf_grades:
        lf_out = {r["task_id"]: r["output"] for r in lf_gen}
        base_out_repro = {
            r["task_id"]: r["output"] for r in repro_gen if r["condition"] == "base"
        }
        common_tasks = sorted(set(lf_out) & set(base_out_repro))
        differing = sum(1 for t in common_tasks if lf_out[t] != base_out_repro[t])
        stats["lora_fixed"] = {
            "p1_style": p1_style(lf_grades, "lora_fixed"),
            "judge_means": judge_means(lf_judge, "lora_fixed"),
            "vs_repro_base": {
                "pairs": len(common_tasks),
                "outputs_differing": differing,
                "note": (
                    "repro base == repro lora byte-for-byte (no-op adapter); a "
                    "differing output is direct evidence the remapped adapter "
                    "is applied"
                ),
            },
            # first measurement of what the fine-tune actually does vs the
            # base model on the identical 230 tasks (answered style: pairs
            # where both sides produced an extractable answer)
            "mcnemar_230_pairs_vs_base": mcnemar_pair(
                answered_pass(lf_grades, "lora_fixed"),
                answered_pass(repro_grades, "base"),
                common_tasks,
            ),
        }
    else:
        stats["lora_fixed"] = {
            "note": "m6-lora-fixed generations/grades not present yet"
        }

    # --- 3c. judge deployment bridge: local vs API on shared rows -----------
    if DOG_V2_JUDGE.is_file() and bridge_local:
        api_rows = load_jsonl(DOG_V2_JUDGE)
        api_by_key = {r["key"]: r for r in api_rows if isinstance(r.get("key"), str)}
        local_by_key = {
            r["key"]: r for r in bridge_local if isinstance(r.get("key"), str)
        }
        common_keys = sorted(set(api_by_key) & set(local_by_key))
        per_dim = {}
        for dim in ("correctness", "format", "completeness"):
            a_vals, b_vals = [], []
            for key in common_keys:
                av = api_by_key[key].get(dim)
                bv = local_by_key[key].get(dim)
                if isinstance(av, int) and isinstance(bv, int):
                    a_vals.append(av)
                    b_vals.append(bv)
            if len(a_vals) >= 2:
                try:
                    rho = spearman(a_vals, b_vals)
                except Exception:  # noqa: BLE001 - report, don't crash stats
                    rho = None
                per_dim[dim] = {
                    "n": len(a_vals),
                    "api_mean": sum(a_vals) / len(a_vals),
                    "local_mean": sum(b_vals) / len(b_vals),
                    "delta_local_minus_api": (
                        sum(b_vals) / len(b_vals) - sum(a_vals) / len(a_vals)
                    ),
                    "spearman": rho,
                }
        stats["judge_bridge"] = {
            "api_rows": len(api_rows),
            "local_rows": len(bridge_local),
            "joined": len(common_keys),
            "per_dim": per_dim,
            "note": (
                "same 255 generations, same rubric custom-v2, same prompt; "
                "only the judge deployment differs (RunPod endpoint vs local "
                "NF4 on the 3090). Quantifies - instead of assuming - the "
                "local-vs-API offset quoted in the report."
            ),
        }
    else:
        stats["judge_bridge"] = {
            "note": "local bridge store (qwen-qlora-dogfood-v2-local) not present yet"
        }

    # --- 4. calibration appendix (M4 v2) ------------------------------------
    calib = json.loads(CALIB.read_text(encoding="utf-8"))
    stats["calibration_v2"] = {
        "joined": calib.get("joined"),
        "dimensions": {
            dim: {
                "spearman": entry.get("spearman"),
                "bias_mean": entry.get("bias", {}).get("mean"),
            }
            for dim, entry in calib.get("dimensions", {}).items()
        },
    }

    # --- 5. cost -------------------------------------------------------------
    gpu_s = (
        sum(r.get("wall_s") or 0.0 for r in repro_gen)
        + sum(r.get("wall_s") or 0.0 for r in seeds_gen)
        + sum(r.get("wall_s") or 0.0 for r in lf_gen)
    )
    stats["cost"] = {
        "gpu_usd": 0.0,
        "gpu_note": "local RTX 3090 (owned), no rental",
        "gpu_seconds": round(gpu_s, 1),
        "gpu_hours": round(gpu_s / 3600, 2),
        "judge_usd": 0.0,
        "judge_note": (
            "all fresh judging ran locally on the same 3090 (2026-12-05, after "
            "the RunPod endpoint returned 402 insufficient balance); the only "
            "paid judge rows are the archived API stores: repro 459 "
            "(judge_scores.api.jsonl) + seeds partial 315 "
            "(judge_scores.api-partial.jsonl)"
        ),
        "judge_rows_local": (
            len(repro_judge) + len(seeds_judge) + len(lf_judge) + len(bridge_local)
        ),
        "judge_rows_api_archived": 459 + 315,
        "generations_total": len(repro_gen) + len(seeds_gen) + len(lf_gen),
    }

    OUT.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT}")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
