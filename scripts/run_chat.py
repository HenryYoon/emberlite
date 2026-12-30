#!/usr/bin/env python3
"""
emberlite Python runner & OpenAI-compatible HTTP server.
Drives the native CUDA/C++ `emberlite_run` binary (via WSL2 on Windows or directly on Linux)
using Hugging Face `tokenizers` for Qwen2.5 ChatML encoding/decoding.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from tokenizers import Tokenizer

DEFAULT_TOKENIZER_URL = (
    "https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct/resolve/main/tokenizer.json"
)
DEFAULT_MODEL_WSL = "/mnt/d/coding/emberlite/models/qwen2.5-coder-1.5b-instruct-q4_0.gguf"
DEFAULT_BIN_WSL = "/home/yunihg/.cache/emberlite-build/emberlite_run"


def ensure_tokenizer(tok_path: Path) -> Tokenizer:
    if not tok_path.exists():
        tok_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"[emberlite] Downloading tokenizer.json to {tok_path} ...", file=sys.stderr)
        urllib.request.urlretrieve(DEFAULT_TOKENIZER_URL, str(tok_path))
    return Tokenizer.from_file(str(tok_path))


def format_prompt(messages: list[dict], template: str) -> str:
    if template == "gemma4":
        parts = ["<bos>"]
        for m in messages:
            role = m.get("role", "user")
            content = m.get("content", "")
            if isinstance(content, list):
                content = "\n".join(
                    c.get("text", "") for c in content if isinstance(c, dict) and c.get("type") == "text"
                )
            if role == "assistant":
                role = "model"
            parts.append(f"<|turn>{role}\n{content}<turn|>\n")
        parts.append("<|turn>model\n")
        return "".join(parts)

    if template == "olmoe":
        parts = ["<|endoftext|>"]
        for m in messages:
            role = m.get("role", "user")
            content = m.get("content", "")
            if isinstance(content, list):
                content = "\n".join(
                    c.get("text", "") for c in content if isinstance(c, dict) and c.get("type") == "text"
                )
            if role == "system":
                parts.append(f"<|user|>\n{content}\n")
            elif role == "user":
                parts.append(f"<|user|>\n{content}\n")
            elif role == "assistant":
                parts.append(f"<|assistant|>\n{content}<|endoftext|>\n")
        parts.append("<|assistant|>\n")
        return "".join(parts)

    # Default: Qwen2.5 / Qwen3 ChatML
    parts = []
    has_system = any(m.get("role") == "system" for m in messages)
    if not has_system:
        parts.append("<|im_start|>system\nYou are a helpful, concise coding assistant.<|im_end|>\n")
    for m in messages:
        role = m.get("role", "user")
        content = m.get("content", "")
        if isinstance(content, list):
            content = "\n".join(
                c.get("text", "") for c in content if isinstance(c, dict) and c.get("type") == "text"
            )
        parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
    parts.append("<|im_start|>assistant\n")
    return "".join(parts)


class EmberliteWorker:
    def __init__(self, bin_path: str, model_path: str, max_ctx: int, eos_csv: str,
                 vram_budget_mb: int, lru_cache_mb: int, no_cuda_graph: bool, kv_q8: bool,
                 draft_model: str, draft_k: int, spec_ngram: bool, use_wsl: bool):
        cmd = (
            ["wsl", "-d", "Ubuntu-22.04", "--", bin_path]
            if use_wsl
            else [bin_path]
        )
        cmd += [
            "--model", model_path,
            "--max-ctx", str(max_ctx),
            "--vram-budget-mb", str(vram_budget_mb),
            "--lru-cache-mb", str(lru_cache_mb),
            "--draft-k", str(draft_k),
            "--eos", eos_csv,
            "--serve-stdio",
        ]
        if draft_model:
            cmd += ["--draft-model", draft_model]
        if spec_ngram:
            cmd.append("--spec-ngram")
        if no_cuda_graph:
            cmd.append("--no-cuda-graph")
        if kv_q8:
            cmd.append("--kv-q8")
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=sys.stderr,
            text=True,
            bufsize=1,
        )
        ready = self.proc.stdout.readline().strip()
        if ready != "READY":
            raise RuntimeError(f"emberlite_run failed to start (got {ready!r})")
        self.lock = threading.Lock()

    def generate(self, prompt_ids: list[int], max_gen: int) -> tuple[list[int], dict]:
        with self.lock:
            csv = ",".join(str(i) for i in prompt_ids)
            self.proc.stdin.write(f"{max_gen}|{csv}\n")
            self.proc.stdin.flush()
            gen_line = self.proc.stdout.readline().strip()
            stats_line = self.proc.stdout.readline().strip()

        ids = []
        if gen_line.startswith("GEN:") and len(gen_line) > 4:
            ids = [int(x) for x in gen_line[4:].split(",") if x]
        stats = {}
        if stats_line.startswith("STATS:"):
            for kv in stats_line[6:].split(","):
                if "=" in kv:
                    k, v = kv.split("=", 1)
                    try:
                        stats[k] = float(v)
                    except ValueError:
                        stats[k] = v
        return ids, stats

    def close(self):
        if self.proc.poll() is None:
            try:
                self.proc.stdin.write("QUIT\n")
                self.proc.stdin.flush()
            except Exception:
                pass
            self.proc.terminate()


def clean_gemma4_output(raw: str, keep_thought_as_think: bool = True) -> str:
    # Gemma 4 emits: <|channel>thought\n...<channel|>Final answer<turn|>
    raw = re.sub(r"(?:<turn\|>|<eos>|<pad>)+$", "", raw)
    m = re.match(r"^\s*<\|channel>thought\s*(.*?)<channel\|>\s*", raw, flags=re.DOTALL)
    if m:
        thought = m.group(1).strip()
        answer = raw[m.end():]
        if thought and keep_thought_as_think:
            return f"<think>\n{thought}\n</think>\n{answer}"
        return answer
    # Fallback if special tokens were already stripped
    raw = re.sub(r"^thought\s*\n", "", raw)
    return raw


def run_openai_server(worker: EmberliteWorker, tok: Tokenizer, host: str, port: int, model_id: str, template: str):
    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, obj: dict):
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path.rstrip("/") == "/v1/models":
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": model_id,
                                "object": "model",
                                "created": int(time.time()),
                                "owned_by": "emberlite",
                            }
                        ],
                    },
                )
            elif self.path.rstrip("/") == "/health":
                self._send_json(200, {"status": "ok"})
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self):
            if self.path.rstrip("/") != "/v1/chat/completions":
                self._send_json(404, {"error": "not found"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            messages = req.get("messages", [])
            max_tokens = int(req.get("max_tokens") or 512)
            stream = bool(req.get("stream", False))

            prompt_str = format_prompt(messages, template)
            prompt_ids = tok.encode(prompt_str, add_special_tokens=False).ids
            gen_ids, stats = worker.generate(prompt_ids, max_tokens)
            if template == "gemma4":
                raw_text = tok.decode(gen_ids, skip_special_tokens=False)
                # Strip thought block on non-streaming requests (Open WebUI web-search query/title JSON)
                text = clean_gemma4_output(raw_text, keep_thought_as_think=stream)
            else:
                text = tok.decode(gen_ids, skip_special_tokens=True)
            print(
                f"[emberlite-srv] prompt={len(prompt_ids)} gen={len(gen_ids)} "
                f"stream={stream} decode={stats.get('decode_tps', 0):.2f} tok/s",
                file=sys.stderr,
            )

            created = int(time.time())
            cid = f"chatcmpl-emberlite-{created}"
            if stream:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                chunk1 = {
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_id,
                    "choices": [{"index": 0, "delta": {"role": "assistant", "content": text}, "finish_reason": None}],
                }
                chunk2 = {
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_id,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                }
                self.wfile.write(f"data: {json.dumps(chunk1)}\n\n".encode("utf-8"))
                self.wfile.write(f"data: {json.dumps(chunk2)}\n\n".encode("utf-8"))
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            else:
                self._send_json(
                    200,
                    {
                        "id": cid,
                        "object": "chat.completion",
                        "created": created,
                        "model": model_id,
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": text},
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {
                            "prompt_tokens": len(prompt_ids),
                            "completion_tokens": len(gen_ids),
                            "total_tokens": len(prompt_ids) + len(gen_ids),
                        },
                    },
                )

    srv = ThreadingHTTPServer((host, port), Handler)
    print(f"[emberlite] OpenAI server listening on http://{host}:{port}/v1 (model={model_id})", file=sys.stderr)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default=DEFAULT_BIN_WSL)
    ap.add_argument("--model", default=DEFAULT_MODEL_WSL)
    ap.add_argument("--tokenizer", default=r"D:\coding\emberlite\models\tokenizer.json")
    ap.add_argument("--max-ctx", type=int, default=2048)
    ap.add_argument("--max-gen", type=int, default=256)
    ap.add_argument("--prompt", default="Write a concise Python quicksort function with a brief docstring.")
    ap.add_argument("--serve", action="store_true")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=19125)
    ap.add_argument("--model-id", default="emberlite-qwen2.5-coder-1.5b-q4_0")
    ap.add_argument("--chat-template", default="chatml", choices=["chatml", "olmoe", "gemma4"])
    ap.add_argument("--eos", default="151645,151643")
    ap.add_argument("--vram-budget-mb", type=int, default=0)
    ap.add_argument("--lru-cache-mb", type=int, default=3072)
    ap.add_argument("--no-cuda-graph", action="store_true")
    ap.add_argument("--kv-q8", action="store_true")
    ap.add_argument("--draft-model", default="")
    ap.add_argument("--draft-k", type=int, default=4)
    ap.add_argument("--spec-ngram", action="store_true")
    args = ap.parse_args()

    use_wsl = os.name == "nt"
    tok = ensure_tokenizer(Path(args.tokenizer))
    worker = EmberliteWorker(args.bin, args.model, args.max_ctx, args.eos,
                             args.vram_budget_mb, args.lru_cache_mb, args.no_cuda_graph,
                             args.kv_q8, args.draft_model, args.draft_k, args.spec_ngram, use_wsl)
    try:
        if args.serve:
            run_openai_server(worker, tok, args.host, args.port, args.model_id, args.chat_template)
        else:
            prompt_str = format_prompt([{"role": "user", "content": args.prompt}], args.chat_template)
            prompt_ids = tok.encode(prompt_str, add_special_tokens=False).ids
            gen_ids, stats = worker.generate(prompt_ids, args.max_gen)
            if args.chat_template == "gemma4":
                text = clean_gemma4_output(tok.decode(gen_ids, skip_special_tokens=False), keep_thought_as_think=True)
            else:
                text = tok.decode(gen_ids, skip_special_tokens=True)
            print("=== Prompt ===")
            print(args.prompt)
            print("\n=== emberlite Output ===")
            print(text)
            print("\n=== Stats ===")
            extra = ""
            if stats.get("spec_drafted", 0) > 0:
                extra = (
                    f" | Spec Accept: {stats.get('spec_acc_pct', 0):.1f}% "
                    f"({int(stats.get('spec_accepted', 0))}/{int(stats.get('spec_drafted', 0))})"
                )
            print(
                f"Prefill: {int(stats.get('prefill_tok', 0))} tok in {stats.get('prefill_ms', 0):.2f} ms "
                f"({stats.get('prefill_tps', 0):.2f} tok/s) | "
                f"Decode: {int(stats.get('gen_tok', 0))} tok in {stats.get('decode_ms', 0):.2f} ms "
                f"({stats.get('decode_tps', 0):.2f} tok/s) | "
                f"LRU Hit: {stats.get('lru_hit_pct', 0):.1f}%{extra}"
            )
    finally:
        worker.close()


if __name__ == "__main__":
    main()
