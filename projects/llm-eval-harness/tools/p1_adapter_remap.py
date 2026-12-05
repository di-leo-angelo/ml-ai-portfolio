"""Remap P1's committed LoRA adapter to the current transformers key layout.

Finding (M6, 2026-12-04; see reports/m6-final-report.md section 3): the
adapter at projects/qwen-qlora/artifacts was saved against the
multimodal parent's module layout, where the LLM sits at
``model.language_model.layers.N``. Current transformers
(5.19.0 as of 2026-12) resolves ``AutoModelForCausalLM`` for this
checkpoint to the text-only ``Qwen3_5ForCausalLM``, whose in-memory
module tree is ``model.layers.N`` (no ``language_model`` segment; the
checkpoint's ``model.language_model.*`` weight keys are remapped into it
at load time). PEFT therefore matches none of the adapter's keys
(992 "missing adapter keys" UserWarning) and injects lora layers whose
``lora_B`` matrices stay zero-initialized - the LoRA delta is exactly 0
and the "LoRA" model is bit-identical to the base model. This was true
in P1's original run too: the committed lora/base outputs in
``projects/qwen-qlora/reports/auto_eval/raw_outputs.jsonl`` are
byte-identical on all 25 comparison samples.

This script rewrites the adapter so it loads cleanly on the current
stack:

* language keys: ``base_model.model.model.language_model.X`` ->
  ``base_model.model.model.X`` (992 tensors),
* vision keys: dropped (220 tensors) - every vision ``lora_B`` is
  exactly zero, so the vision LoRA delta is 0 regardless of
  ``lora_A``; and the inference model is text-only (no visual tower in
  the module tree),
* ``adapter_config.json``: copied unchanged.

Output: ``projects/llm-eval-harness/reports/m6-adapter-remapped/``
(gitignored; the weights are ~400 MB and follow P1's convention of not
committing adapter binaries - this script is the reproducibility path).

If the input is the already-remapped adapter (e.g. the current `main`
branch of the public HF repo), the tool is a passthrough copy (0 keys
remapped, 0 dropped) and says so.

CPU-only. Run from anywhere:

    python projects/llm-eval-harness/tools/p1_adapter_remap.py
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
SRC = REPO / "projects/qwen-qlora/artifacts"
OUT = REPO / "projects/llm-eval-harness/reports/m6-adapter-remapped"


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    from safetensors import safe_open
    from safetensors.torch import save_file

    tensors: dict[str, object] = {}
    with safe_open(SRC / "adapter_model.safetensors", framework="pt") as f:
        for key in f.keys():
            tensors[key] = f.get_tensor(key)

    # Sanity: the vision lora_B matrices must be exactly zero (otherwise
    # dropping the vision keys would lose a real delta).
    nonzero_vision_b = [
        k
        for k, v in tensors.items()
        if ".visual." in k and k.endswith("lora_B.weight") and v.abs().max().item() > 0
    ]
    if nonzero_vision_b:
        print(f"abort: {len(nonzero_vision_b)} nonzero vision lora_B tensors")
        return 1

    remapped: dict[str, object] = {}
    renamed = dropped = 0
    for key, value in tensors.items():
        if ".visual." in key:
            dropped += 1
            continue
        if ".language_model." in key:
            remapped[key.replace(".language_model.", ".")] = value
            renamed += 1
        else:
            remapped[key] = value

    if renamed == 0 and dropped == 0:
        print(
            "note: 0 keys remapped/dropped - input already in the current "
            "key layout (passthrough copy; expected when the input is the "
            "already-remapped adapter published on the HF repo's main)"
        )

    OUT.mkdir(parents=True, exist_ok=True)
    save_file(remapped, OUT / "adapter_model.safetensors", metadata={"format": "pt"})
    (OUT / "adapter_config.json").write_text(
        (SRC / "adapter_config.json").read_text(encoding="utf-8"), encoding="utf-8"
    )
    print(f"remapped {renamed} language tensors, dropped {dropped} vision tensors")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
