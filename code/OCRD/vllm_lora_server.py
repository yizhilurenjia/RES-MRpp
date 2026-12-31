#!/usr/bin/env python3
"""Persistent localhost vLLM Continuous-Batching Dynamic-LoRA Server (`GPU 0`).

Accelerates Stage 1 (`Set-OPSD`) and Stage 2 (`Safety RL`) on-policy rollouts and
`val-100` / `val-790` evaluations by ~15-20x over HuggingFace static batching,
while keeping `GPU 1` 100% dedicated to PyTorch Learner & Privileged Self-Teacher.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
os.environ.setdefault("RORES_PROJECT_ROOT", str(PROJECT_ROOT))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt
from vllm.lora.request import LoRARequest


class VLLMEngineHolder:
    def __init__(
        self,
        model_path: str,
        max_model_len: int = 4096,
        gpu_memory_utilization: float = 0.72,
        max_lora_rank: int = 64,
        max_num_batched_tokens: int | None = None,
        max_num_seqs: int | None = None,
    ) -> None:
        self.lock = threading.Lock()
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        llm_kwargs: dict[str, Any] = dict(
            model=model_path,
            dtype="bfloat16",
            enable_lora=True,
            max_loras=2,
            max_lora_rank=max_lora_rank,
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization,
            enforce_eager=False,
            disable_log_stats=True,
            logits_processors=["src.format.vllm_trie_logits:DrugTrieV1AdapterLogitsProcessor"],
        )
        if max_num_batched_tokens is not None:
            llm_kwargs["max_num_batched_tokens"] = max_num_batched_tokens
        if max_num_seqs is not None:
            llm_kwargs["max_num_seqs"] = max_num_seqs
        self.llm = LLM(**llm_kwargs)

    def generate(self, payload: dict[str, Any]) -> dict[str, Any]:
        prompts: list[str] = payload["prompts"]
        temperature = float(payload.get("temperature", 0.0))
        top_p = float(payload.get("top_p", 0.95))
        n = int(payload.get("n", 1))
        max_tokens = int(payload.get("max_tokens", 2048))
        seed = payload.get("seed", None)
        stop_token_ids = payload.get("stop_token_ids", [128001, 128008, 128009])
        lora_path = payload.get("lora_path", None)
        lora_id = int(payload.get("lora_id", 1))
        enforce_drug_trie = bool(payload.get("enforce_drug_trie", False))

        sp_kwargs: dict[str, Any] = {
            "n": n,
            "temperature": temperature,
            "top_p": top_p if temperature > 0.0 else 1.0,
            "max_tokens": max_tokens,
            "stop_token_ids": stop_token_ids,
        }
        if enforce_drug_trie:
            sp_kwargs["extra_args"] = {"enforce_drug_trie": True}
        if seed is not None:
            sp_kwargs["seed"] = int(seed)
        sp = SamplingParams(**sp_kwargs)

        lora_req = (
            LoRARequest(f"lora_{lora_id}", lora_id, lora_path)
            if lora_path
            else None
        )

        # Prompts from `render_chat_prompt` already begin with `<|begin_of_text|>`;
        # only prepend BOS if not already present so vLLM and Learner match bit-for-bit.
        token_prompts = [
            TokensPrompt(
                prompt_token_ids=self.tokenizer.encode(
                    p, add_special_tokens=(not p.startswith("<|begin_of_text|>"))
                )
            )
            for p in prompts
        ]

        with self.lock:
            outputs = self.llm.generate(
                token_prompts,
                sp,
                lora_request=lora_req,
                use_tqdm=False,
            )

        if n == 1:
            texts = [o.outputs[0].text for o in outputs]
            token_ids = [[int(t) for t in o.outputs[0].token_ids] for o in outputs]
            return {"texts": texts, "token_ids": token_ids}

        # Group rollout support (`n > 1`) for Stage 2 Safe-GRPO!
        group_texts = [[cand.text for cand in o.outputs] for o in outputs]
        group_token_ids = [
            [[int(t) for t in cand.token_ids] for cand in o.outputs] for o in outputs
        ]
        return {"group_texts": group_texts, "group_token_ids": group_token_ids}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-path",
        type=str,
        default="/home/qluai/RORES-MR2_wc/models/Llama-3.2-3B-Instruct",
    )
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=29588)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--gpu-mem-util", type=float, default=0.72)
    args = parser.parse_args()

    print(f"[vllm-server] Initializing engine on CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')} ...", flush=True)
    holder = VLLMEngineHolder(
        model_path=args.model_path,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_mem_util,
    )

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *log_args: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path == "/health":
                body = json.dumps({"status": "ok"}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_error(404)

        def do_POST(self) -> None:
            if self.path != "/generate":
                self.send_error(404)
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            payload = json.loads(raw.decode("utf-8"))
            res = holder.generate(payload)
            body = json.dumps(res, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = HTTPServer((args.host, args.port), Handler)
    print(f"[vllm-server] READY on http://{args.host}:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
