"""Local OpenAI-compatible judge server (M6, 2026-12-05; $0 judging).

The designated judge endpoint (api.runpod.ai/v2/qwen3-32b-awq, the exact
P1 endpoint) returned HTTP 402 "Insufficient Balance" mid-run on
2026-12-05 and the account balance was not topped up. Per the owner's
decision the judging is redone locally on the RTX 3090 with the same
judge model family: Qwen3-32B in 4-bit, served over localhost so the
harness `judge` CLI runs unchanged (it talks to any OpenAI-compatible
endpoint, see backends/openai_compat.py).

This server:

* loads Qwen/Qwen3-32B + bitsandbytes NF4 (the same load recipe the
  proven 3090 generation runs use; ~19 GB on the 24 GB card),
* serves POST /v1/chat/completions (the harness appends
  "/chat/completions" to the configured base_url),
* greedy decoding at temperature 0 (the judge configs all use
  temperature 0.0; sampling is accepted but unused),
* applies the model's own chat template with thinking disabled
  (Qwen3-32B is a thinking model; the API-served judge clearly ran in
  answer-only mode, and a thinking block would burn the judge's
  max_tokens budget),
* serializes requests (single model; the harness judge CLI processes
  batches sequentially anyway).

Point a run config's [judge.backend] at:

    kind = "api"
    base_url = "http://127.0.0.1:8787/v1"
    model = "Qwen/Qwen3-32B (local NF4)"

The model string is deliberately deployment-labelled: judge rows carry
``judge_model`` verbatim, so local-judged rows are never confusable
with API-judged rows (the archived API stores keep their original
judge_model value).

Usage (repo root; the GPU must be free - the 3090 hosts one model at a
time, and the judge weights need the whole card):

    .venv\\Scripts\\python.exe projects/llm-eval-harness/tools/local_judge_server.py
    .venv\\Scripts\\python.exe projects/llm-eval-harness/tools/local_judge_server.py \
        --model-dir projects/qwen-qlora/models/Qwen3-32B --port 8788

(M6's `*_localjudge.toml` configs point at port 8788: on the dev machine
8787 was occupied by an unrelated local process, so the M6 run pinned
`--port 8788`. Pick a free port with `--port` and match it in the
configs' `base_url`.)

Stdlib + torch/transformers/bitsandbytes only (no fastapi/uvicorn in
the venv). GET / and /health report the load state.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
DEFAULT_MODEL_DIR = REPO / "projects/qwen-qlora/models/Qwen3-32B"


def load_model(model_dir: Path):
    """Qwen3-32B in NF4 4-bit, bf16 compute - the proven 3090 recipe."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    print(f"loading {model_dir} (NF4 4-bit, bf16 compute) ...", flush=True)
    started = time.monotonic()
    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir),
        quantization_config=bnb,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    if torch.cuda.is_available():
        vram = torch.cuda.max_memory_allocated() / 1e9
        print(
            f"model loaded in {time.monotonic() - started:.0f}s, "
            f"peak VRAM {vram:.1f} GB",
            flush=True,
        )
    return model, tokenizer


class Handler(BaseHTTPRequestHandler):
    """OpenAI chat-completions endpoint over a locally loaded model."""

    model = None  # set in main()
    tokenizer = None
    lock = threading.Lock()
    max_len = 16384
    label = "local"

    def log_message(self, fmt, *args):  # noqa: A003 - stdlib signature
        print(
            f"[{time.strftime('%H:%M:%S')}] {self.address_string()} {fmt % args}",
            flush=True,
        )

    def _send(self, code: int, payload: dict) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):  # noqa: N802 - stdlib naming
        if self.path in ("/", "/health"):
            vram = None
            try:
                import torch

                if torch.cuda.is_available():
                    vram = round(torch.cuda.memory_allocated() / 1e9, 2)
            except Exception:  # noqa: BLE001 - health must never fail
                pass
            self._send(
                200,
                {
                    "ok": True,
                    "model": self.label,
                    "vram_gb": vram,
                    "max_len": self.max_len,
                },
            )
        else:
            self._send(404, {"error": f"unknown path {self.path}"})

    def do_POST(self):  # noqa: N802
        if self.path.rstrip("/") != "/v1/chat/completions":
            self._send(404, {"error": f"unknown path {self.path}"})
            return
        length = int(self.headers.get("Content-Length") or 0)
        try:
            req = json.loads(self.rfile.read(length).decode("utf-8"))
        except json.JSONDecodeError as exc:
            self._send(400, {"error": f"bad json: {exc}"})
            return
        messages = req.get("messages") or []
        if not messages:
            self._send(400, {"error": "empty messages"})
            return
        temperature = float(req.get("temperature") or 0.0)
        max_tokens = int(req.get("max_tokens") or 1024)
        max_tokens = max(1, min(max_tokens, 2048))

        started = time.monotonic()
        with self.lock:
            try:
                content, prompt_tokens, completion_tokens = self._complete(
                    messages, temperature, max_tokens
                )
            except Exception as exc:  # noqa: BLE001 - report, don't drop conn
                print(f"ERROR: {type(exc).__name__}: {exc}", flush=True)
                self._send(500, {"error": f"{type(exc).__name__}: {exc}"})
                return
        self._send(
            200,
            {
                "id": f"local-{int(started * 1000)}",
                "object": "chat.completion",
                "created": int(started),
                "model": str(req.get("model") or self.label),
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": content},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                },
            },
        )
        samples = sum(1 for m in messages if "### Sample" in str(m.get("content", "")))
        print(
            f"chat: samples={samples or 1} in={prompt_tokens} "
            f"out={completion_tokens} {time.monotonic() - started:.1f}s",
            flush=True,
        )

    def _complete(self, messages: list, temperature: float, max_tokens: int):
        """Chat-template + one generate; returns (content, in_tok, out_tok)."""
        try:
            text = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            # template without the enable_thinking kwarg (older repos)
            text = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        inputs = self.tokenizer(
            text, return_tensors="pt", truncation=True, max_length=self.max_len
        ).to(self.model.device)
        prompt_tokens = int(inputs["input_ids"].shape[1])
        if prompt_tokens == self.max_len:
            print(f"WARNING: prompt truncated at max_len {self.max_len}", flush=True)
        generation = self.model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            do_sample=temperature > 0.0,
            temperature=max(temperature, 1e-2) if temperature > 0.0 else 1.0,
            top_p=0.9 if temperature > 0.0 else None,
            pad_token_id=self.tokenizer.eos_token_id,
        )
        new_tokens = generation[0][prompt_tokens:]
        content = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
        return content, prompt_tokens, int(new_tokens.numel())


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--port", type=int, default=8787)
    parser.add_argument("--max-len", type=int, default=16384)
    args = parser.parse_args()

    if not args.model_dir.is_dir():
        print(f"error: model dir not found: {args.model_dir}", file=sys.stderr)
        print(
            "download it first (HF Qwen/Qwen3-32B) into the gitignored", file=sys.stderr
        )
        print("projects/qwen-qlora/models/ tree.", file=sys.stderr)
        return 2

    Handler.model, Handler.tokenizer = load_model(args.model_dir)
    Handler.max_len = args.max_len
    Handler.label = f"Qwen/Qwen3-32B (local, NF4, {args.model_dir.name})"

    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(
        f"judge server listening on http://127.0.0.1:{args.port}/v1 "
        f"(model: {Handler.label})",
        flush=True,
    )
    print(
        "point [judge.backend] base_url at "
        f"http://127.0.0.1:{args.port}/v1  -  Ctrl+C to stop",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
