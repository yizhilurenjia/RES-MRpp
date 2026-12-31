#!/usr/bin/env python3
"""Pure Single-Head Autoregressive Stage 2 Set-RAPO Trainer (`s2-v2.1.0+`).

Upgrades over `run_s2_v20_rapo_ar.py`:
  1. Self-managed GPU-0 `vllm_lora_server.py` lifecycle (clean `try...finally` teardown).
  2. Full Stage 1 `s1-v1.3.x` alignment: `structured_reconcile=True`, `max_prompt_tokens=3100`,
     `alpha_order_bonus=0.0`, and chunked vLLM requests (`chunk_size=256`).
  3. Stable Set-RAPO defaults from `docs/pure_ar_set_opsd_rapo_design.md`:
     `ppo_epochs=1`, `lr=5e-6`, `beta_kl=0.04`, `w_think=0.05`, `rollout_temp=0.75`.
  4. Evaluates `Raw-Greedy`, `Trie-Greedy`, and `MBR@8` (`val-100` mid-run + full `val-790`
     final audit on best feasible / best overall checkpoint).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import random
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Sequence

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.prompt_builder import build_student_messages, render_chat_prompt
import numpy as np
from src.eval.async_test_eval import AsyncTestEvaluator
from src.eval.metrics import aggregate_generation_metrics
from src.format.parser import parse_generation
from src.stage2.slot_credit_rapo import (
    SlotCreditConfig,
    balance_group_slot_advantages,
    build_fp_masked_sil_weights,
    build_slot_credit_token_advantages,
    select_online_safe_best_index,
)
from src.format.drug_trie import DrugTrieIndex
from src.format.parser import MedVocab
from src.format.vllm_trie_logits import select_trajectory_mbr
from src.stage2.rapo_reward import (
    DrugRiskVectorCache,
    RAPORewardConfig,
    score_group_rollouts,
)


def atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def cap_prompt_tokens(p_ids: list[int], max_prompt_tokens: int = 3100) -> list[int]:
    if len(p_ids) <= max_prompt_tokens:
        return p_ids
    keep_head = 320
    keep_tail = max_prompt_tokens - keep_head
    return p_ids[:keep_head] + p_ids[-keep_tail:]


def get_git_info(repo_dir: Path) -> dict[str, str]:
    info = {"git_sha": "unknown", "version": "unknown"}
    ver_file = repo_dir / "VERSION"
    if ver_file.exists():
        info["version"] = ver_file.read_text(encoding="utf-8").strip()
    head_file = repo_dir / ".git" / "HEAD"
    if head_file.exists():
        head_txt = head_file.read_text(encoding="utf-8").strip()
        if head_txt.startswith("ref: "):
            ref_path = repo_dir / ".git" / head_txt[5:].strip()
            if ref_path.exists():
                info["git_sha"] = ref_path.read_text(encoding="utf-8").strip()[:7]
        elif len(head_txt) >= 7:
            info["git_sha"] = head_txt[:7]
    return info


class VLLMGroupRolloutClient:
    def __init__(self, server_url: str, shm_lora_root: Path, eot_token_id: int = 128009) -> None:
        self.server_url = server_url.rstrip("/")
        self.shm_lora_root = shm_lora_root
        self.shm_lora_root.mkdir(parents=True, exist_ok=True)
        self.eot_token_id = int(eot_token_id)
        self._lora_counter = 50000
        self._recent_dirs: list[Path] = []

    def wait_ready(self, timeout_sec: float = 240.0) -> None:
        t0 = time.time()
        while time.time() - t0 < timeout_sec:
            try:
                with urllib.request.urlopen(f"{self.server_url}/health", timeout=3.0) as resp:
                    if resp.status == 200:
                        return
            except Exception:
                pass
            time.sleep(1.5)
        raise TimeoutError(f"vLLM server at {self.server_url} not ready after {timeout_sec}s")

    def sync_lora(self, peft_model: Any, adapter_name: str = "default") -> tuple[int, str]:
        self._lora_counter += 1
        lid = self._lora_counter
        target_dir = self.shm_lora_root / f"lora_{lid}"
        if target_dir.exists():
            shutil.rmtree(target_dir)
        peft_model.save_pretrained(str(target_dir), selected_adapters=[adapter_name])
        sub = target_dir / adapter_name
        actual_dir = sub if (sub / "adapter_config.json").exists() else target_dir
        self._recent_dirs.append(target_dir)
        while len(self._recent_dirs) > 2:
            old = self._recent_dirs.pop(0)
            if old.exists():
                shutil.rmtree(old, ignore_errors=True)
        return lid, str(actual_dir)

    def _clean_token_seq(
        self, seq: Sequence[int], stop_set: set[int], max_cap: int
    ) -> list[int]:
        s_list = [int(t) for t in seq[:max_cap]]
        if s_list and s_list[-1] in stop_set:
            return s_list[:-1] + [self.eot_token_id]
        return s_list

    def generate_greedy(
        self,
        prompts: Sequence[str],
        lora_id: int,
        lora_path: str,
        max_tokens: int = 1536,
        stop_token_ids: Sequence[int] = (128001, 128008, 128009),
        enforce_drug_trie: bool = False,
        chunk_size: int = 256,
    ) -> list[str]:
        all_texts: list[str] = []
        for start in range(0, len(prompts), chunk_size):
            payload = {
                "prompts": list(prompts[start : start + chunk_size]),
                "lora_id": int(lora_id),
                "lora_path": str(lora_path),
                "n": 1,
                "temperature": 0.0,
                "max_tokens": int(max_tokens),
                "stop_token_ids": list(stop_token_ids),
                "enforce_drug_trie": bool(enforce_drug_trie),
            }
            req = urllib.request.Request(
                f"{self.server_url}/generate",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=600.0) as resp:
                out = json.loads(resp.read().decode("utf-8"))
            all_texts.extend(out["texts"])
        return all_texts

    def generate_group(
        self,
        prompts: Sequence[str],
        lora_id: int,
        lora_path: str,
        group_size: int = 8,
        temperature: float = 0.75,
        top_p: float = 0.95,
        max_tokens: int = 1280,
        seed: int = 42,
        stop_token_ids: Sequence[int] = (128001, 128008, 128009),
        enforce_drug_trie: bool = False,
        chunk_size: int = 256,
    ) -> tuple[list[list[str]], list[list[list[int]]]]:
        all_group_texts: list[list[str]] = []
        all_clean_groups: list[list[list[int]]] = []
        stop_set = set(int(x) for x in stop_token_ids)
        eff_chunk = max(8, int(chunk_size) // max(1, int(group_size)))
        for start in range(0, len(prompts), eff_chunk):
            payload = {
                "prompts": list(prompts[start : start + eff_chunk]),
                "lora_id": int(lora_id),
                "lora_path": str(lora_path),
                "n": int(group_size),
                "temperature": float(temperature),
                "top_p": float(top_p),
                "max_tokens": int(max_tokens),
                "seed": int(seed),
                "stop_token_ids": list(stop_token_ids),
                "enforce_drug_trie": bool(enforce_drug_trie),
            }
            req = urllib.request.Request(
                f"{self.server_url}/generate",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=600.0) as resp:
                out = json.loads(resp.read().decode("utf-8"))
            all_group_texts.extend(out["group_texts"])
            for grp in out["group_token_ids"]:
                all_clean_groups.append(
                    [self._clean_token_seq(s, stop_set, max_tokens) for s in grp]
                )
        return all_group_texts, all_clean_groups


def build_span_token_weights(
    seq_ids: Sequence[int],
    trie_index: DrugTrieIndex,
    w_think: float = 0.05,
    c_think: float = 200.0,
    w_ans: float = 1.00,
    c_ans: float = 64.0,
) -> list[float]:
    """Dr. GRPO length-unbiased per-token weights focusing credit on `<answer>`."""
    r_len = len(seq_ids)
    if r_len == 0:
        return []
    span = trie_index.locate_tag_token_spans(seq_ids)
    if span.get("found") and span.get("content_start_tok") is not None:
        a_start = max(0, int(span["content_start_tok"]) - 2)
    else:
        a_start = 0

    wt_val = w_think / max(1.0, c_think)
    wa_val = w_ans / max(1.0, c_ans)
    return [wt_val if idx < a_start else wa_val for idx in range(r_len)]


def forward_seq_token_logprobs_subbatch(
    peft_model: Any,
    p_tensor: Any,
    sub_seqs: Sequence[Sequence[int]],
    pad_token_id: int,
    device: Any,
    torch_mod: Any,
    F_mod: Any,
) -> list[Any]:
    """Exact right-padded causal LM token log-probabilities for rollouts sharing `p_tensor`."""
    m = len(sub_seqs)
    p_len = int(p_tensor.numel())
    max_r = max(len(s) for s in sub_seqs)
    tot_len = p_len + max_r

    inp = torch_mod.full((m, tot_len), int(pad_token_id), dtype=torch_mod.long, device=device)
    attn = torch_mod.zeros((m, tot_len), dtype=torch_mod.long, device=device)
    for k, seq in enumerate(sub_seqs):
        rk = len(seq)
        inp[k, :p_len] = p_tensor
        inp[k, p_len : p_len + rk] = torch_mod.tensor(seq, dtype=torch_mod.long, device=device)
        attn[k, : p_len + rk] = 1

    logits = peft_model(
        input_ids=inp,
        attention_mask=attn,
        use_cache=False,
        logits_to_keep=max_r + 1,
    ).logits

    out_lps: list[Any] = []
    for k, seq in enumerate(sub_seqs):
        rk = len(seq)
        tgt = torch_mod.tensor(seq, dtype=torch_mod.long, device=device)
        step_log_p = F_mod.log_softmax(logits[k, :rk, :].float(), dim=-1)
        tok_lp = step_log_p.gather(1, tgt.unsqueeze(1)).squeeze(1)
        out_lps.append(tok_lp)
    return out_lps


def clipping_multiplier(value: str) -> float:
    multiplier = float(value)
    if not math.isfinite(multiplier) or multiplier < 0:
        raise argparse.ArgumentTypeError("expected a finite, non-negative clipping multiplier")
    return multiplier


def main() -> None:
    parser = argparse.ArgumentParser(description="Pure Autoregressive Stage 2 Set-RAPO Trainer")
    parser.add_argument("--version-tag", type=str, default="s2-v2.2.2")
    parser.add_argument("--project-root", type=Path, default=Path("/home/qluai/RORES-MR2_wc"))
    parser.add_argument(
        "--stage1-ckpt",
        type=Path,
        default=Path("/home/qluai/RORES-MR2_wc/runs/mimic-III/stage1/s1-v1.4.1_slot_think_opsd/best_ckpt"),
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--vllm-port", type=int, default=29596)
    parser.add_argument("--reward-mode", type=str, choices=["rapo_core", "formal_rapo"], default="formal_rapo")
    parser.add_argument("--drug-risk-cache", type=Path, default=Path("/home/qluai/RORES-MR2_wc/data/mimic3/meta/drug_dual_factor_cache.pt"))
    parser.add_argument("--include-rag-candidates", action="store_true")
    parser.add_argument("--structured-reconcile", action="store_true")
    parser.add_argument("--trie-train-rollouts", action="store_true")
    parser.add_argument("--max-steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--subbatch-size", type=int, default=4)
    parser.add_argument("--ppo-epochs", type=int, default=1)
    parser.add_argument("--clip-eps", type=float, default=0.20)
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--min-lr", type=float, default=1e-6)
    parser.add_argument("--lr-warmup-steps", type=int, default=15)
    parser.add_argument("--beta-kl", type=float, default=0.04)
    parser.add_argument("--w-think", type=float, default=0.05)
    parser.add_argument("--ddi-target", type=float, default=0.085)
    parser.add_argument("--lambda-ddi-hinge", type=float, default=1.25)
    parser.add_argument("--lambda-ddi-soft", type=float, default=0.08)
    parser.add_argument("--lambda-eff", type=float, default=0.20)
    parser.add_argument("--lambda-risk", type=float, default=0.35)
    clip_group = parser.add_argument_group("Eq. (19) asymmetric reward clipping (formal_rapo)")
    clip_group.add_argument("--lambda-su", type=clipping_multiplier, default=RAPORewardConfig.lambda_su,
                            help="Safe upper bound: mean + lambda_su * std (default: %(default)s)")
    clip_group.add_argument("--lambda-sd", type=clipping_multiplier, default=RAPORewardConfig.lambda_sd,
                            help="Safe lower bound: mean - lambda_sd * std (default: %(default)s)")
    clip_group.add_argument("--lambda-ou", type=clipping_multiplier, default=RAPORewardConfig.lambda_ou,
                            help="Otherwise upper bound: mean + lambda_ou * std (default: %(default)s)")
    clip_group.add_argument("--lambda-od", type=clipping_multiplier, default=RAPORewardConfig.lambda_od,
                            help="Otherwise lower bound: mean - lambda_od * std (default: %(default)s)")
    parser.add_argument("--alpha-order-bonus", type=float, default=0.0)
    parser.add_argument("--tau0", type=float, default=0.25)
    parser.add_argument("--tau1", type=float, default=0.29)
    parser.add_argument("--tau-warmup-steps", type=int, default=120)
    parser.add_argument("--rollout-temp", type=float, default=0.75)
    parser.add_argument("--max-rollout-tokens", type=int, default=1280)
    parser.add_argument("--max-eval-tokens", type=int, default=1536)
    parser.add_argument("--eval-fast-every", type=int, default=25)
    parser.add_argument("--eval-full-every", type=int, default=50)
    parser.add_argument("--save-every", type=int, default=200)
    parser.add_argument("--early-stop-patience", type=int, default=5)
    parser.add_argument("--early-stop-min-step", type=int, default=600)
    parser.add_argument("--early-stop-min-delta", type=float, default=0.002)
    parser.add_argument("--val-fast-size", type=int, default=100)
    parser.add_argument("--slot-weight", type=float, default=0.45)
    parser.add_argument("--fp-base-pen", type=float, default=0.35)
    parser.add_argument("--fp-ddi-mult", type=float, default=2.50)
    parser.add_argument("--tp-shield-bonus", type=float, default=0.30)
    parser.add_argument("--tp-ddi-scale", type=float, default=1.50)
    parser.add_argument("--stop-credit-scale", type=float, default=0.35)
    parser.add_argument("--sil-weight", type=float, default=0.08)
    parser.add_argument("--sil-ddi-cap", type=float, default=0.095)
    parser.add_argument("--sil-min-jaccard", type=float, default=0.20)
    parser.add_argument("--kl-w-think", type=float, default=0.80)
    parser.add_argument("--min-raw-parse", type=float, default=0.95)
    parser.add_argument("--min-trie-parse", type=float, default=0.98)
    parser.add_argument("--max-grad-norm", type=float, default=0.5)
    parser.add_argument("--feas-ddi-cap", type=float, default=0.096)
    parser.add_argument("--vllm-gpu", type=str, default="0")
    parser.add_argument("--train-gpu", type=str, default="1")
    parser.add_argument("--test-gpu", type=str, default="2")
    parser.add_argument("--test-eval-mode", type=str, choices=["inline", "async", "off"], default="inline")
    parser.add_argument("--test-vllm-port", type=int, default=29598)
    parser.add_argument("--auto-test-on-best", action="store_true", default=True)
    parser.add_argument("--no-auto-test", action="store_false", dest="auto_test_on_best")
    parser.add_argument("--seed", type=int, default=44)
    args = parser.parse_args()

    t_start = time.time()
    random.seed(args.seed)
    root = args.project_root.resolve()
    git_info = get_git_info(root)
    run_dir = args.run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)

    meta_dir = root / "data/mimic3/meta"
    data_dir = root / "data/mimic3/can0.2_ddi10"
    model_path = root / "models/Llama-3.2-3B-Instruct"

    # Start persistent GPU-0 vLLM 3B server
    vllm_url = f"http://127.0.0.1:{args.vllm_port}"
    vllm_log_path = run_dir / "vllm_gpu0.log"
    env_v0 = os.environ.copy()
    env_v0["CUDA_VISIBLE_DEVICES"] = str(args.vllm_gpu)
    env_v0["RORES_PROJECT_ROOT"] = str(root)
    vllm_log_fp = open(vllm_log_path, "w", encoding="utf-8")
    vllm_proc = subprocess.Popen(
        [
            sys.executable,
            str(root / "scripts/vllm_lora_server.py"),
            "--model-path",
            str(model_path),
            "--port",
            str(args.vllm_port),
            "--max-model-len",
            "4096",
            "--gpu-mem-util",
            "0.75",
        ],
        cwd=str(root),
        env=env_v0,
        stdout=vllm_log_fp,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    (run_dir / "vllm_gpu0.pid").write_text(str(vllm_proc.pid), encoding="utf-8")
    (run_dir / "train.pid").write_text(str(os.getpid()), encoding="utf-8")
    async_test_eval = AsyncTestEvaluator(
        version_tag=args.version_tag,
        run_dir=run_dir,
        project_root=root,
        gpu=args.test_gpu,
        vllm_port=args.test_vllm_port,
        seed=args.seed,
        enabled=(args.auto_test_on_best and args.test_eval_mode == "async"),
    )
    slot_cfg = SlotCreditConfig(
        slot_weight=args.slot_weight,
        fp_base_pen=args.fp_base_pen,
        fp_ddi_mult=args.fp_ddi_mult,
        tp_shield_bonus=args.tp_shield_bonus,
        tp_ddi_scale=args.tp_ddi_scale,
        ddi_target=args.ddi_target,
        stop_credit_scale=args.stop_credit_scale,
        w_think=args.w_think,
        kl_w_think=args.kl_w_think,
        sil_ddi_cap=args.sil_ddi_cap,
        sil_min_jaccard=args.sil_min_jaccard,
    )

    shm_dir = Path(f"/dev/shm/rores_rapo_{args.version_tag}")

    try:
        # Pin PyTorch learner strictly to GPU 1
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.train_gpu)
        import torch
        import torch.nn.functional as F
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        torch.manual_seed(args.seed)
        device = torch.device("cuda:0")

        vocab = MedVocab.from_files(meta_dir / "meds.txt", meta_dir / "med_name2idx.json")
        with open(meta_dir / "ddi_A_final.pkl", "rb") as f:
            ddi_matrix = pickle.load(f)

        with open(data_dir / "sft_training_data_train.jsonl", "r", encoding="utf-8") as f:
            train_records = [json.loads(line) for line in f if line.strip()]
        with open(data_dir / "sft_training_data_val.jsonl", "r", encoding="utf-8") as f:
            val_records = [json.loads(line) for line in f if line.strip()]
        with open(data_dir / "sft_training_data_test.jsonl", "r", encoding="utf-8") as f:
            test_records = [json.loads(line) for line in f if line.strip()]

        val_rng = random.Random(args.seed)
        val_fast_indices = sorted(
            val_rng.sample(range(len(val_records)), min(args.val_fast_size, len(val_records)))
        )

        tokenizer = AutoTokenizer.from_pretrained(str(model_path))
        trie_index = DrugTrieIndex(vocab.meds_list, tokenizer)
        eot_raw = tokenizer.convert_tokens_to_ids("<|eot_id|>")
        eot_token_id = (
            int(eot_raw) if isinstance(eot_raw, int) and eot_raw >= 0 else int(tokenizer.eos_token_id)
        )
        ft_pad = tokenizer.convert_tokens_to_ids("<|finetune_right_pad_id|>")
        pad_token_id = (
            int(ft_pad)
            if isinstance(ft_pad, int) and ft_pad >= 0 and ft_pad != tokenizer.unk_token_id
            else eot_token_id
        )

        val_full_prompts = [
            render_chat_prompt(
                tokenizer,
                build_student_messages(
                    r,
                    include_rag_soft_ref=args.include_rag_candidates,
                    structured_reconcile=args.structured_reconcile,
                ),
            )
            for r in val_records
        ]
        val_fast_prompts = [val_full_prompts[i] for i in val_fast_indices]
        val_full_golds = [r["target"] for r in val_records]
        val_fast_golds = [val_full_golds[i] for i in val_fast_indices]
        test_full_prompts = [
            render_chat_prompt(
                tokenizer,
                build_student_messages(
                    r,
                    include_rag_soft_ref=args.include_rag_candidates,
                    structured_reconcile=args.structured_reconcile,
                ),
            )
            for r in test_records
        ]
        test_full_golds = [r["target"] for r in test_records]
        test_eval_history_path = run_dir / "test_eval_history.jsonl"
        pass_cfg = RAPORewardConfig(mode="rapo_core")

        reward_cfg = RAPORewardConfig(
            mode=args.reward_mode,
            ddi_target=args.ddi_target,
            lambda_ddi_hinge=args.lambda_ddi_hinge,
            lambda_ddi_soft=args.lambda_ddi_soft,
            lambda_eff=args.lambda_eff,
            lambda_risk=args.lambda_risk,
            lambda_su=args.lambda_su,
            lambda_sd=args.lambda_sd,
            lambda_ou=args.lambda_ou,
            lambda_od=args.lambda_od,
            alpha_order_bonus=args.alpha_order_bonus,
            tau0=args.tau0,
            tau1=args.tau1,
            tau_warmup_steps=args.tau_warmup_steps,
        )
        risk_cache = (
            DrugRiskVectorCache(str(args.drug_risk_cache))
            if args.reward_mode == "formal_rapo" and args.drug_risk_cache.exists()
            else None
        )

        print(
            f"[{args.version_tag}] Loading Llama-3.2-3B + Stage-1 LoRA ({args.stage1_ckpt}) on GPU 1 ...",
            flush=True,
        )
        base_model = AutoModelForCausalLM.from_pretrained(
            str(model_path), dtype=torch.bfloat16, attn_implementation="sdpa"
        ).to(device)
        peft_model = PeftModel.from_pretrained(
            base_model, str(args.stage1_ckpt), adapter_name="default", is_trainable=True
        )
        peft_model.load_adapter(str(args.stage1_ckpt), adapter_name="s1_ref", is_trainable=False)
        peft_model.set_adapter("default")
        peft_model.enable_input_require_grads()
        peft_model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )

        trainable_params = [
            p for n, p in peft_model.named_parameters() if p.requires_grad and "s1_ref" not in n
        ]
        optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01)

        vllm_client = VLLMGroupRolloutClient(
            vllm_url, shm_lora_root=shm_dir, eot_token_id=eot_token_id
        )
        vllm_client.wait_ready(timeout_sec=240.0)
        print(f"[{args.version_tag}] GPU-0 vLLM 3B Engine READY at {vllm_url}!", flush=True)

        run_config = {
            "version_tag": args.version_tag,
            "git_version": git_info["version"],
            "git_sha": git_info["git_sha"],
            "architecture": "pure_single_head_autoregressive_llm",
            "reward_mode": args.reward_mode,
            "stage1_ckpt": str(args.stage1_ckpt),
            "structured_reconcile": args.structured_reconcile,
            "trie_train_rollouts": args.trie_train_rollouts,
            "max_steps": args.max_steps,
            "batch_size": args.batch_size,
            "group_size": args.group_size,
            "ppo_epochs": args.ppo_epochs,
            "clip_eps": args.clip_eps,
            "lr": args.lr,
            "min_lr": args.min_lr,
            "beta_kl": args.beta_kl,
            "w_think": args.w_think,
            "ddi_target": args.ddi_target,
            "lambda_ddi_hinge": args.lambda_ddi_hinge,
            "lambda_ddi_soft": args.lambda_ddi_soft,
            "lambda_risk": args.lambda_risk,
            "lambda_su": reward_cfg.lambda_su,
            "lambda_sd": reward_cfg.lambda_sd,
            "lambda_ou": reward_cfg.lambda_ou,
            "lambda_od": reward_cfg.lambda_od,
            "alpha_order_bonus": args.alpha_order_bonus,
            "tau0": args.tau0,
            "tau1": args.tau1,
            "tau_warmup_steps": args.tau_warmup_steps,
            "rollout_temp": args.rollout_temp,
            "seed": args.seed,
        }
        atomic_write_json(run_dir / "config.json", run_config)

        eval_log_path = run_dir / "eval_history.jsonl"
        step_log_path = run_dir / "train_steps.jsonl"
        live_status_path = run_dir / "live_status.json"
        best_feasible_dir = run_dir / "best_ckpt"
        best_overall_dir = run_dir / "best_overall_ckpt"

        best_feasible_jaccard = -1.0
        best_feasible_ddi = 1.0
        best_feasible_step = -1
        best_overall_score = -1e9
        best_overall_jaccard = -1.0
        best_overall_ddi = 1.0
        best_overall_step = 0
        eval_history: list[dict[str, Any]] = []

        def run_inline_test_eval(step_num: int, best_dir: Path, val_summary: dict[str, Any]) -> None:
            t_te = time.time()
            snap_dir = run_dir / "best_snapshots" / f"step_{int(step_num):04d}"
            snap_dir.parent.mkdir(parents=True, exist_ok=True)
            if snap_dir.exists():
                shutil.rmtree(snap_dir)
            shutil.copytree(best_dir, snap_dir)
            out_dir = run_dir / "test_evals" / f"step_{int(step_num):04d}"
            out_dir.mkdir(parents=True, exist_ok=True)

            lid_t = 70000 + int(step_num)
            lpath_t = str(snap_dir)
            print(
                f"[{args.version_tag}][InlineTestEval s={step_num}] New best ({val_summary.get('slot','')})! Running test-789 on GPU {args.vllm_gpu}...",
                flush=True,
            )
            raw_t = vllm_client.generate_greedy(
                test_full_prompts, lora_id=lid_t, lora_path=lpath_t,
                max_tokens=args.max_eval_tokens, enforce_drug_trie=False,
            )
            trie_t = vllm_client.generate_greedy(
                test_full_prompts, lora_id=lid_t, lora_path=lpath_t,
                max_tokens=args.max_eval_tokens, enforce_drug_trie=True,
            )
            grp16_t, _ = vllm_client.generate_group(
                test_full_prompts, lora_id=lid_t, lora_path=lpath_t,
                group_size=16, temperature=args.rollout_temp,
                max_tokens=args.max_rollout_tokens, seed=args.seed, enforce_drug_trie=True,
            )
            mbr8_t = [select_trajectory_mbr(g[:8], vocab=vocab)["selected_text"] for g in grp16_t]
            mbr16_t = [select_trajectory_mbr(g, vocab=vocab)["selected_text"] for g in grp16_t]

            m_raw_t = aggregate_generation_metrics(raw_t, test_full_golds, vocab=vocab, ddi_matrix=ddi_matrix)
            m_trie_t = aggregate_generation_metrics(trie_t, test_full_golds, vocab=vocab, ddi_matrix=ddi_matrix)
            m_m8_t = aggregate_generation_metrics(mbr8_t, test_full_golds, vocab=vocab, ddi_matrix=ddi_matrix)
            m_m16_t = aggregate_generation_metrics(mbr16_t, test_full_golds, vocab=vocab, ddi_matrix=ddi_matrix)

            b8_t = bs8_t = b16_t = bs16_t = 0.0
            for g, gm in zip(grp16_t, test_full_golds):
                sc8 = score_group_rollouts(g[:8], gm, vocab, ddi_matrix, pass_cfg)
                js8, ds8 = sc8["jaccards"], sc8["ddis"]
                b8_t += max(js8) if js8 else 0.0
                sjs8 = [j for j, d in zip(js8, ds8) if d <= 0.10]
                bs8_t += max(sjs8) if sjs8 else (max(js8) if js8 else 0.0)
                sc16 = score_group_rollouts(g, gm, vocab, ddi_matrix, pass_cfg)
                js16, ds16 = sc16["jaccards"], sc16["ddis"]
                b16_t += max(js16) if js16 else 0.0
                sjs16 = [j for j, d in zip(js16, ds16) if d <= 0.10]
                bs16_t += max(sjs16) if sjs16 else (max(js16) if js16 else 0.0)

            n_te = max(1, len(test_full_golds))
            p8_t, sp8_t = round(b8_t / n_te, 4), round(bs8_t / n_te, 4)
            p16_t, sp16_t = round(b16_t / n_te, 4), round(bs16_t / n_te, 4)
            el_m = round((time.time() - t_te) / 60.0, 2)

            rep = {
                "version_tag": f"{args.version_tag}-step{step_num}",
                "ckpt_dir": str(snap_dir),
                "split": f"test{len(test_full_golds)}",
                "seed": args.seed,
                "test789_raw_greedy": m_raw_t,
                "test789_trie_greedy": m_trie_t,
                "test789_mbr8": m_m8_t,
                "test789_mbr16": m_m16_t,
                "test789_oracle_pass_at_8": p8_t,
                "test789_oracle_safe_pass_at_8": sp8_t,
                "test789_oracle_pass_at_16": p16_t,
                "test789_oracle_safe_pass_at_16": sp16_t,
                "elapsed_min": el_m,
            }
            atomic_write_json(out_dir / "test789_ceiling_report.json", rep)
            for fname, txts in [
                ("test789_generations_raw.jsonl", raw_t),
                ("test789_generations_trie.jsonl", trie_t),
                ("test789_generations_mbr8.jsonl", mbr8_t),
                ("test789_generations_mbr16.jsonl", mbr16_t),
            ]:
                with open(out_dir / fname, "w", encoding="utf-8") as fp_g:
                    for i_g, (gt, gm) in enumerate(zip(txts, test_full_golds)):
                        fp_g.write(json.dumps({"idx": i_g, "generation": gt, "gold": gm}, ensure_ascii=False) + "\n")

            hist_rec = {
                "version_tag": args.version_tag,
                "step": int(step_num),
                "mode": "inline",
                "snapshot_dir": str(snap_dir),
                "report_path": str(out_dir / "test789_ceiling_report.json"),
                "returncode": 0,
                "elapsed_min": el_m,
                "val_summary": val_summary,
                "raw_jaccard": m_raw_t["jaccard"],
                "raw_f1": m_raw_t["f1"],
                "raw_ddi": m_raw_t["ddi_rate"],
                "raw_parse": m_raw_t["format_parse_rate"],
                "trie_jaccard": m_trie_t["jaccard"],
                "trie_f1": m_trie_t["f1"],
                "trie_ddi": m_trie_t["ddi_rate"],
                "trie_meds": m_trie_t["avg_pred_meds"],
                "mbr8_jaccard": m_m8_t["jaccard"],
                "mbr8_f1": m_m8_t["f1"],
                "mbr8_ddi": m_m8_t["ddi_rate"],
                "mbr16_jaccard": m_m16_t["jaccard"],
                "mbr16_f1": m_m16_t["f1"],
                "mbr16_ddi": m_m16_t["ddi_rate"],
                "mbr16_meds": m_m16_t["avg_pred_meds"],
                "oracle_pass8": p8_t,
                "oracle_safe_pass8": sp8_t,
                "oracle_pass16": p16_t,
                "oracle_safe_pass16": sp16_t,
                "completed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
            with open(test_eval_history_path, "a", encoding="utf-8") as f_th:
                f_th.write(json.dumps(hist_rec, ensure_ascii=False) + "\n")
            print(
                f"[{args.version_tag}][InlineTestEval DONE s={step_num} ({el_m:.1f}m)] "
                f"Raw J={m_raw_t['jaccard']*100:.2f}% (DDI {m_raw_t['ddi_rate']*100:.2f}%) | "
                f"Trie J={m_trie_t['jaccard']*100:.2f}% F1={m_trie_t['f1']*100:.2f}% "
                f"(DDI {m_trie_t['ddi_rate']*100:.2f}%, Meds {m_trie_t['avg_pred_meds']:.2f}) | "
                f"MBR@8 J={m_m8_t['jaccard']*100:.2f}% (DDI {m_m8_t['ddi_rate']*100:.2f}%) | "
                f"MBR@16 J={m_m16_t['jaccard']*100:.2f}% F1={m_m16_t['f1']*100:.2f}% "
                f"(DDI {m_m16_t['ddi_rate']*100:.2f}%) | "
                f"Pass@16={p16_t*100:.2f}%(Safe={sp16_t*100:.2f}%)",
                flush=True,
            )

        def run_pure_ar_eval(step_num: int, full: bool) -> dict[str, Any]:
            nonlocal best_feasible_jaccard, best_feasible_ddi, best_feasible_step
            nonlocal best_overall_score, best_overall_jaccard, best_overall_ddi, best_overall_step

            t_ev = time.time()
            peft_model.set_adapter("default")
            lid, lpath = vllm_client.sync_lora(peft_model, adapter_name="default")

            if full:
                raw_texts = vllm_client.generate_greedy(
                    val_full_prompts, lora_id=lid, lora_path=lpath,
                    max_tokens=args.max_eval_tokens, enforce_drug_trie=False
                )
                trie_texts = vllm_client.generate_greedy(
                    val_full_prompts, lora_id=lid, lora_path=lpath,
                    max_tokens=args.max_eval_tokens, enforce_drug_trie=True
                )
                grp_txts, _ = vllm_client.generate_group(
                    val_fast_prompts, lora_id=lid, lora_path=lpath,
                    group_size=8, temperature=args.rollout_temp,
                    max_tokens=args.max_rollout_tokens, seed=args.seed,
                    enforce_drug_trie=True
                )
                mbr8_texts = [select_trajectory_mbr(g, vocab=vocab)["selected_text"] for g in grp_txts]
                m_raw = aggregate_generation_metrics(raw_texts, val_full_golds, vocab=vocab, ddi_matrix=ddi_matrix)
                m_trie = aggregate_generation_metrics(trie_texts, val_full_golds, vocab=vocab, ddi_matrix=ddi_matrix)
                m_mbr8_fast = aggregate_generation_metrics(mbr8_texts, val_fast_golds, vocab=vocab, ddi_matrix=ddi_matrix)
                ev_sec = round(time.time() - t_ev, 2)

                entry = {
                    "step": step_num,
                    "split": f"val-{len(val_records)}",
                    "decoding": "pure_ar_raw_and_trie",
                    "elapsed_min": round((time.time() - t_start) / 60.0, 2),
                    "eval_seconds": ev_sec,
                    **m_raw,
                    "trie_greedy_jaccard": m_trie["jaccard"],
                    "trie_greedy_f1": m_trie["f1"],
                    "trie_greedy_precision": m_trie["precision"],
                    "trie_greedy_recall": m_trie["recall"],
                    "trie_greedy_avg_meds": m_trie["avg_pred_meds"],
                    "trie_greedy_ddi": m_trie["ddi_rate"],
                    "trie_greedy_parse": m_trie["format_parse_rate"],
                    "trie_greedy_oov": m_trie["oov_rate_slot_exact"],
                    "val100_mbr8_jaccard": m_mbr8_fast["jaccard"],
                    "val100_mbr8_f1": m_mbr8_fast["f1"],
                    "val100_mbr8_ddi": m_mbr8_fast["ddi_rate"],
                    "val100_mbr8_meds": m_mbr8_fast["avg_pred_meds"],
                }
                with open(eval_log_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(entry, ensure_ascii=False) + "\n")
                eval_history.append(entry)

                jacc = float(m_trie["jaccard"])
                ddi = float(m_trie["ddi_rate"])
                tag = ""
                parse_ok = (
                    float(m_raw["format_parse_rate"]) >= args.min_raw_parse
                    and float(m_trie["format_parse_rate"]) >= args.min_trie_parse
                )
                triggered_feas = False
                if parse_ok and ddi <= args.feas_ddi_cap and jacc > best_feasible_jaccard:
                    best_feasible_jaccard = jacc
                    best_feasible_ddi = ddi
                    best_feasible_step = step_num
                    triggered_feas = True
                    tag = f" *BEST_FEASIBLE(DDI<={args.feas_ddi_cap*100:.1f}%)*"
                    if best_feasible_dir.exists():
                        shutil.rmtree(best_feasible_dir)
                    best_feasible_dir.mkdir(parents=True, exist_ok=True)
                    peft_model.save_pretrained(str(best_feasible_dir), selected_adapters=["default"])
                    sub = best_feasible_dir / "default"
                    if (sub / "adapter_config.json").exists():
                        for fp in sub.iterdir():
                            shutil.move(str(fp), str(best_feasible_dir / fp.name))
                        sub.rmdir()
                    tokenizer.save_pretrained(str(best_feasible_dir))
                    atomic_write_json(best_feasible_dir / "best_metrics.json", entry)
                    if step_num > 0 and args.auto_test_on_best:
                        v_sum_f = {
                            "slot": "best_feasible",
                            "trie_jaccard": jacc,
                            "trie_f1": float(m_trie["f1"]),
                            "trie_ddi": ddi,
                        }
                        if args.test_eval_mode == "inline":
                            run_inline_test_eval(step_num, best_feasible_dir, v_sum_f)
                        elif args.test_eval_mode == "async":
                            async_test_eval.trigger_on_best_update(step_num, best_feasible_dir, v_sum_f)

                ov_score = jacc - 0.8 * max(0.0, ddi - args.feas_ddi_cap)
                if parse_ok and ov_score > best_overall_score:
                    best_overall_score = ov_score
                    best_overall_jaccard = jacc
                    best_overall_ddi = ddi
                    best_overall_step = step_num
                    if best_overall_dir.exists():
                        shutil.rmtree(best_overall_dir)
                    best_overall_dir.mkdir(parents=True, exist_ok=True)
                    peft_model.save_pretrained(str(best_overall_dir), selected_adapters=["default"])
                    sub = best_overall_dir / "default"
                    if (sub / "adapter_config.json").exists():
                        for fp in sub.iterdir():
                            shutil.move(str(fp), str(best_overall_dir / fp.name))
                        sub.rmdir()
                    tokenizer.save_pretrained(str(best_overall_dir))
                    atomic_write_json(best_overall_dir / "best_metrics.json", entry)
                    if step_num > 0 and (not triggered_feas) and best_feasible_step < 0 and args.auto_test_on_best:
                        v_sum_o = {
                            "slot": "best_overall_pre_feas",
                            "trie_jaccard": jacc,
                            "trie_f1": float(m_trie["f1"]),
                            "trie_ddi": ddi,
                        }
                        if args.test_eval_mode == "inline":
                            run_inline_test_eval(step_num, best_overall_dir, v_sum_o)
                        elif args.test_eval_mode == "async":
                            async_test_eval.trigger_on_best_update(step_num, best_overall_dir, v_sum_o)

                if step_num > 0 and (args.save_every <= 0 or step_num % args.save_every == 0 or step_num == args.max_steps):
                    s_ckpt = run_dir / f"ckpt_rapo_step_{step_num}"
                    if s_ckpt.exists():
                        shutil.rmtree(s_ckpt)
                    s_ckpt.mkdir(parents=True, exist_ok=True)
                    peft_model.save_pretrained(str(s_ckpt), selected_adapters=["default"])
                    sub = s_ckpt / "default"
                    if (sub / "adapter_config.json").exists():
                        for fp in sub.iterdir():
                            shutil.move(str(fp), str(s_ckpt / fp.name))
                        sub.rmdir()

                print(
                    f"[{args.version_tag}][EVAL s={step_num:3d} val-790]{tag} "
                    f"Raw-J={m_raw['jaccard']*100:.2f}% (DDI={m_raw['ddi_rate']*100:.2f}%) | "
                    f"Trie-J={jacc*100:.2f}% Trie-F1={m_trie['f1']*100:.2f}% "
                    f"(P={m_trie['precision']*100:.2f}%, R={m_trie['recall']*100:.2f}%) | "
                    f"DDI={ddi*100:.2f}% Meds={m_trie['avg_pred_meds']:.1f}/{m_trie['avg_gold_meds']:.1f} | "
                    f"Parse={m_raw['format_parse_rate']*100:.1f}%/{m_trie['format_parse_rate']*100:.1f}% | "
                    f"val100 MBR@8={m_mbr8_fast['jaccard']*100:.2f}% (DDI={m_mbr8_fast['ddi_rate']*100:.2f}%) ({ev_sec}s)",
                    flush=True,
                )
                return entry

            trie_texts = vllm_client.generate_greedy(
                val_fast_prompts, lora_id=lid, lora_path=lpath,
                max_tokens=args.max_eval_tokens, enforce_drug_trie=True
            )
            ev_sec = round(time.time() - t_ev, 2)
            m_fast = aggregate_generation_metrics(trie_texts, val_fast_golds, vocab=vocab, ddi_matrix=ddi_matrix)
            entry = {
                "step": step_num,
                "split": f"val-{len(val_fast_indices)}",
                "decoding": "pure_ar_trie_greedy",
                "elapsed_min": round((time.time() - t_start) / 60.0, 2),
                "eval_seconds": ev_sec,
                **m_fast,
            }
            with open(eval_log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
            eval_history.append(entry)
            print(
                f"[{args.version_tag}][EVAL s={step_num:3d} val-100] "
                f"Trie-J={m_fast['jaccard']*100:.2f}% Trie-F1={m_fast['f1']*100:.2f}% "
                f"(P={m_fast['precision']*100:.2f}%, R={m_fast['recall']*100:.2f}%) | "
                f"DDI={m_fast['ddi_rate']*100:.2f}% | Meds={m_fast['avg_pred_meds']:.1f} | "
                f"Parse={m_fast['format_parse_rate']*100:.1f}% ({ev_sec}s)",
                flush=True,
            )
            return entry

        print(f"[{args.version_tag}] Step 0: Running val-790 baseline...", flush=True)
        run_pure_ar_eval(step_num=0, full=True)

        atomic_write_json(
            live_status_path,
            {
                "state": "training",
                "version_tag": args.version_tag,
                "reward_mode": args.reward_mode,
                "current_step": 0,
                "max_steps": args.max_steps,
                "best_feasible_step": best_feasible_step,
                "best_feasible_jaccard": best_feasible_jaccard,
                "best_feasible_ddi": best_feasible_ddi,
                "best_overall_step": best_overall_step,
                "best_overall_jaccard": best_overall_jaccard,
                "best_overall_ddi": best_overall_ddi,
                "eval_history": eval_history,
            },
        )

        data_rng = random.Random(args.seed + 2026)
        sample_pool: list[int] = []
        es_ref_overall = best_overall_score
        es_ref_feas = best_feasible_jaccard
        es_bad_evals = 0
        collapse_bad_evals = 0
        early_stopped = False
        stop_reason = ""

        for step in range(1, args.max_steps + 1):
            t_step = time.time()
            while len(sample_pool) < args.batch_size:
                blk = list(range(len(train_records)))
                data_rng.shuffle(blk)
                sample_pool.extend(blk)
            b_idxs = sample_pool[: args.batch_size]
            sample_pool = sample_pool[args.batch_size :]
            b_recs = [train_records[i] for i in b_idxs]

            if step <= args.lr_warmup_steps:
                cur_lr = args.lr * (step / float(max(1, args.lr_warmup_steps)))
            else:
                prog = (step - args.lr_warmup_steps) / float(max(1, args.max_steps - args.lr_warmup_steps))
                cur_lr = args.min_lr + (args.lr - args.min_lr) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            peft_model.set_adapter("default")
            lid, lpath = vllm_client.sync_lora(peft_model, adapter_name="default")
            b_prompts = [
                render_chat_prompt(
                    tokenizer,
                    build_student_messages(
                        r,
                        include_rag_soft_ref=args.include_rag_candidates,
                        structured_reconcile=args.structured_reconcile,
                    ),
                )
                for r in b_recs
            ]
            group_texts, group_tids = vllm_client.generate_group(
                b_prompts,
                lora_id=lid,
                lora_path=lpath,
                group_size=args.group_size,
                temperature=args.rollout_temp,
                max_tokens=args.max_rollout_tokens,
                seed=args.seed + step * 13,
                enforce_drug_trie=args.trie_train_rollouts,
            )

            active_groups: list[dict[str, Any]] = []
            total_cands = max(1, len(b_recs) * args.group_size)
            step_r_sum = step_j_sum = step_f1_sum = step_eff_sum = step_ddi_sum = step_risk_sum = step_meds_sum = 0.0
            step_feas_sum = step_rho_sum = step_rexceed_sum = 0.0

            for rec, p_str, g_txts, g_seqs in zip(b_recs, b_prompts, group_texts, group_tids):
                sc = score_group_rollouts(
                    completions=g_txts,
                    gold_drugs=rec["target"],
                    vocab=vocab,
                    ddi_matrix=ddi_matrix,
                    cfg=reward_cfg,
                    step=step,
                    cond_vec=rec.get("cond_vec"),
                    risk_boundary=rec.get("risk_boundary"),
                    risk_cache=risk_cache,
                    rag_positive=rec.get("rag_positive"),
                    rag_negative=rec.get("rag_negative"),
                )
                step_r_sum += sum(sc["rewards"]) / total_cands
                step_j_sum += sum(sc["jaccards"]) / total_cands
                step_f1_sum += sum(sc["f1s"]) / total_cands
                step_eff_sum += sum(sc["eff_rewards"]) / total_cands
                step_ddi_sum += sum(sc["ddis"]) / total_cands
                step_risk_sum += sum(sc["risk_costs"]) / total_cands
                step_meds_sum += sum(sc["num_meds"]) / total_cands
                step_feas_sum += sc["feasible_rate"] / max(1, len(b_recs))
                step_rho_sum += sc["rho"] / max(1, len(b_recs))
                step_rexceed_sum += sc["risk_exceed_rate"] / max(1, len(b_recs))

                sil_best_idx = (
                    select_online_safe_best_index(g_txts, sc["jaccards"], sc["ddis"], vocab=vocab, cfg=slot_cfg)
                    if args.sil_weight > 0.0
                    else None
                )
                raw_items: list[tuple[list[int], list[float], list[float], list[float], bool, list[float]]] = []
                for cand_i, (seq_ids, adv_val, traj_ddi) in enumerate(
                    zip(g_seqs, sc["advantages"], sc["ddis"])
                ):
                    if len(seq_ids) == 0:
                        continue
                    is_sil = (sil_best_idx is not None and cand_i == sil_best_idx)
                    if abs(adv_val) < 1e-6 and not is_sil:
                        continue
                    w_list, tok_adv_list, kl_w_list, _slot_st = build_slot_credit_token_advantages(
                        seq_ids=seq_ids,
                        seq_adv=float(adv_val),
                        rho=float(sc["rho"]),
                        traj_ddi=float(traj_ddi),
                        gold_drugs=rec["target"],
                        vocab=vocab,
                        ddi_matrix=ddi_matrix,
                        trie_index=trie_index,
                        cfg=slot_cfg,
                    )
                    sil_w_list = (
                        build_fp_masked_sil_weights(seq_ids, w_list, rec["target"], vocab, trie_index)
                        if is_sil
                        else w_list
                    )
                    raw_items.append((list(seq_ids), tok_adv_list, w_list, kl_w_list, is_sil, sil_w_list))
                if not raw_items:
                    continue

                # Sign-preserving dual-side zero-mean balancing across group -> EXACT 0.0 mean bias!
                bal_advs, _bal_st = balance_group_slot_advantages(
                    [it[2] for it in raw_items],
                    [it[1] for it in raw_items],
                )
                valid_items: list[tuple[list[int], Any, Any, Any, bool, Any]] = []
                for (seq_ids, _raw_a, w_list, kl_w_list, is_sil, sil_w_list), bal_a in zip(raw_items, bal_advs):
                    valid_items.append(
                        (
                            seq_ids,
                            torch.tensor(bal_a, dtype=torch.float32, device=device),
                            torch.tensor(w_list, dtype=torch.float32, device=device),
                            torch.tensor(kl_w_list, dtype=torch.float32, device=device),
                            is_sil,
                            torch.tensor(sil_w_list, dtype=torch.float32, device=device),
                        )
                    )

                p_ids = cap_prompt_tokens(
                    tokenizer.encode(p_str, add_special_tokens=False), max_prompt_tokens=3100
                )
                p_tensor = torch.tensor(p_ids, dtype=torch.long, device=device)
                seqs_only = [it[0] for it in valid_items]
                old_lps: list[Any] = []
                ref_lps: list[Any] = []
                with torch.no_grad():
                    peft_model.eval()
                    for sb0 in range(0, len(seqs_only), args.subbatch_size):
                        sb_seqs = seqs_only[sb0 : sb0 + args.subbatch_size]
                        peft_model.set_adapter("default")
                        old_lps.extend(
                            [
                                t.detach()
                                for t in forward_seq_token_logprobs_subbatch(
                                    peft_model, p_tensor, sb_seqs, pad_token_id, device, torch, F
                                )
                            ]
                        )
                        peft_model.set_adapter("s1_ref")
                        ref_lps.extend(
                            [
                                t.detach()
                                for t in forward_seq_token_logprobs_subbatch(
                                    peft_model, p_tensor, sb_seqs, pad_token_id, device, torch, F
                                )
                            ]
                        )

                active_groups.append(
                    {
                        "p_tensor": p_tensor,
                        "seqs": seqs_only,
                        "tok_advs": [it[1] for it in valid_items],
                        "weights": [it[2] for it in valid_items],
                        "kl_weights": [it[3] for it in valid_items],
                        "is_sil": [it[4] for it in valid_items],
                        "sil_weights": [it[5] for it in valid_items],
                        "old_lps": old_lps,
                        "ref_lps": ref_lps,
                    }
                )

            total_active_seqs = sum(len(g["seqs"]) for g in active_groups)
            pg_loss_val = kl_val = grad_norm = 0.0

            if total_active_seqs > 0:
                peft_model.set_adapter("default")
                peft_model.train()
                for _ in range(args.ppo_epochs):
                    optimizer.zero_grad(set_to_none=True)
                    ep_pg = ep_kl = 0.0
                    for grp in active_groups:
                        p_tensor = grp["p_tensor"]
                        n_g = len(grp["seqs"])
                        for sb0 in range(0, n_g, args.subbatch_size):
                            sb1 = min(n_g, sb0 + args.subbatch_size)
                            sb_seqs = grp["seqs"][sb0:sb1]
                            pol_lps = forward_seq_token_logprobs_subbatch(
                                peft_model, p_tensor, sb_seqs, pad_token_id, device, torch, F
                            )
                            sb_loss = pol_lps[0].sum() * 0.0
                            total_sil = max(1, sum(sum(1 for f in g["is_sil"] if f) for g in active_groups))
                            for k_idx, pol_lp in enumerate(pol_lps):
                                idx_in_g = sb0 + k_idx
                                old_lp = grp["old_lps"][idx_in_g]
                                ref_lp = grp["ref_lps"][idx_in_g]
                                w_t = grp["weights"][idx_in_g]
                                kl_w_t = grp["kl_weights"][idx_in_g]
                                tok_adv = grp["tok_advs"][idx_in_g]
                                is_sil = grp["is_sil"][idx_in_g]

                                log_ratio = torch.clamp(pol_lp - old_lp, min=-8.0, max=8.0)
                                ratio = torch.exp(log_ratio)
                                surr1 = ratio * tok_adv
                                surr2 = torch.clamp(ratio, 1.0 - args.clip_eps, 1.0 + args.clip_eps) * tok_adv
                                seq_pg = -(torch.minimum(surr1, surr2) * w_t).sum()

                                log_ref_ratio = torch.clamp(ref_lp - pol_lp, min=-10.0, max=10.0)
                                kl_per_tok = torch.exp(log_ref_ratio) - log_ref_ratio - 1.0
                                # Commensurate token-weighted KL (answer-focused + light think anchor)
                                seq_kl = (kl_per_tok * kl_w_t).sum()

                                seq_total = (seq_pg + args.beta_kl * seq_kl) / float(total_active_seqs)
                                if is_sil and args.sil_weight > 0.0:
                                    # FP-Masked Online Safe-Best Self-Imitation (never reinforces FP drugs!)
                                    sil_w_t = grp["sil_weights"][idx_in_g]
                                    if float(sil_w_t.sum().item()) > 1e-4:
                                        sil_nll = -(pol_lp * sil_w_t).sum() / torch.clamp(sil_w_t.sum(), min=1e-4)
                                        seq_total = seq_total + (args.sil_weight * sil_nll) / float(total_sil)

                                sb_loss = sb_loss + seq_total
                                ep_pg += float(seq_pg.detach().item()) / float(total_active_seqs)
                                ep_kl += float(seq_kl.detach().item()) / float(total_active_seqs)
                            sb_loss.backward()

                    grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, args.max_grad_norm).item())
                    optimizer.step()
                    pg_loss_val = ep_pg
                    kl_val = ep_kl

            step_sec = time.time() - t_step
            peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
            step_rec = {
                "step": step,
                "max_steps": args.max_steps,
                "reward_mean": round(step_r_sum, 4),
                "onp_jaccard": round(step_j_sum, 4),
                "onp_f1": round(step_f1_sum, 4),
                "onp_eff": round(step_eff_sum, 4),
                "onp_ddi": round(step_ddi_sum, 4),
                "onp_risk": round(step_risk_sum, 4),
                "onp_risk_exceed": round(step_rexceed_sum, 4),
                "onp_meds": round(step_meds_sum, 2),
                "feasible_rate": round(step_feas_sum, 4),
                "rho_mean": round(step_rho_sum, 4),
                "pg_loss": round(pg_loss_val, 4),
                "kl_ref": round(kl_val, 4),
                "grad_norm": round(grad_norm, 4),
                "lr": cur_lr,
                "active_seqs": total_active_seqs,
                "step_sec": round(step_sec, 2),
                "peak_vram_gb": round(peak_gb, 2),
                "elapsed_min": round((time.time() - t_start) / 60.0, 2),
            }
            with open(step_log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(step_rec, ensure_ascii=False) + "\n")

            if step == 1 or step % 5 == 0 or step == args.max_steps:
                eta_m = ((args.max_steps - step) * step_sec) / 60.0
                print(
                    f"[{args.version_tag}] step {step:3d}/{args.max_steps} | "
                    f"R={step_rec['reward_mean']:.3f} rho={step_rec['rho_mean']:.2f} | "
                    f"onp_J={step_rec['onp_jaccard']*100:.2f}% eff={step_rec['onp_eff']:+.3f} DDI={step_rec['onp_ddi']*100:.2f}% risk={step_rec['onp_risk']:.3f}({step_rec['onp_risk_exceed']*100:.0f}%) "
                    f"meds={step_rec['onp_meds']:.1f} feas={step_rec['feasible_rate']*100:.0f}% | "
                    f"KL={step_rec['kl_ref']:.4f} gnorm={step_rec['grad_norm']:.2f} | "
                    f"{step_sec:.1f}s/it | ETA={eta_m:.1f}m",
                    flush=True,
                )

            do_full = (step % args.eval_full_every == 0) or (step == args.max_steps)
            do_fast = (step % args.eval_fast_every == 0) and not do_full
            if do_full:
                ev_res = run_pure_ar_eval(step_num=step, full=True)
                # Collapse guard: stop if format or Jaccard severely collapses twice in a row
                step0_j = float(eval_history[0].get("trie_greedy_jaccard", 0.21)) if eval_history else 0.21
                collapse_j_floor = min(0.21, 0.70 * step0_j)
                if ev_res["trie_greedy_parse"] < 0.75 or ev_res["trie_greedy_jaccard"] < collapse_j_floor:
                    collapse_bad_evals += 1
                else:
                    collapse_bad_evals = 0
                if collapse_bad_evals >= 2 and step < args.max_steps:
                    early_stopped = True
                    stop_reason = "collapse_guard"
                    print(f"[{args.version_tag}] Collapse guard triggered at step {step}; stopping early to preserve best_ckpt.", flush=True)
                elif args.early_stop_patience > 0 and step >= args.early_stop_min_step and step < args.max_steps:
                    improved = (
                        best_feasible_jaccard >= es_ref_feas + args.early_stop_min_delta
                        or best_overall_score >= es_ref_overall + args.early_stop_min_delta
                    )
                    if improved:
                        es_ref_feas = max(es_ref_feas, best_feasible_jaccard)
                        es_ref_overall = max(es_ref_overall, best_overall_score)
                        es_bad_evals = 0
                    else:
                        es_bad_evals += 1
                    print(
                        f"[{args.version_tag}][EarlyStop s={step}] best_feas_J={best_feasible_jaccard*100:.2f}% "
                        f"(DDI={best_feasible_ddi*100:.2f}%) best_ov_score={best_overall_score:.4f} "
                        f"no-gain={es_bad_evals}/{args.early_stop_patience}",
                        flush=True,
                    )
                    if es_bad_evals >= args.early_stop_patience:
                        early_stopped = True
                        stop_reason = "converged"
                        print(f"[{args.version_tag}] Converged early at step {step}/{args.max_steps}.", flush=True)
            elif do_fast:
                run_pure_ar_eval(step_num=step, full=False)

            if step == 1 or step % 5 == 0 or do_full or do_fast or early_stopped:
                eta_m = ((args.max_steps - step) * step_sec) / 60.0
                run_state = "early_stopped" if early_stopped else ("completed" if step == args.max_steps else "training")
                atomic_write_json(
                    live_status_path,
                    {
                        "state": run_state,
                        "stop_reason": stop_reason,
                        "version_tag": args.version_tag,
                        "architecture": "pure_single_head_autoregressive_llm",
                        "reward_mode": args.reward_mode,
                        "current_step": step,
                        "max_steps": args.max_steps,
                        "elapsed_min": round((time.time() - t_start) / 60.0, 2),
                        "eta_min": round(eta_m, 1),
                        "last_step_metrics": step_rec,
                        "best_feasible_step": best_feasible_step,
                        "best_feasible_jaccard": best_feasible_jaccard,
                        "best_feasible_ddi": best_feasible_ddi,
                        "best_overall_step": best_overall_step,
                        "best_overall_jaccard": best_overall_jaccard,
                        "best_overall_ddi": best_overall_ddi,
                        "eval_history": eval_history,
                    },
                )
            if early_stopped:
                break

        # Final full val-790 audit (Raw-Greedy, Trie-Greedy, MBR@8, MBR@16) on best checkpoint
        if (best_feasible_dir / "adapter_config.json").exists():
            audit_dir, audit_tag = best_feasible_dir, f"best_feasible_step{best_feasible_step}"
        elif (best_overall_dir / "adapter_config.json").exists():
            audit_dir, audit_tag = best_overall_dir, f"best_overall_step{best_overall_step}"
        else:
            audit_dir, audit_tag = args.stage1_ckpt, "stage1_fallback"
        print(f"[{args.version_tag}] Running final full val-790 Audit on {audit_tag} ({audit_dir})...", flush=True)
        lid_a = 99998
        raw_a = vllm_client.generate_greedy(val_full_prompts, lora_id=lid_a, lora_path=str(audit_dir), max_tokens=args.max_eval_tokens, enforce_drug_trie=False)
        trie_a = vllm_client.generate_greedy(val_full_prompts, lora_id=lid_a, lora_path=str(audit_dir), max_tokens=args.max_eval_tokens, enforce_drug_trie=True)
        grp16_a, _ = vllm_client.generate_group(val_full_prompts, lora_id=lid_a, lora_path=str(audit_dir), group_size=16, temperature=args.rollout_temp, max_tokens=args.max_rollout_tokens, seed=args.seed, enforce_drug_trie=True)
        mbr8_a = [select_trajectory_mbr(g[:8], vocab=vocab)["selected_text"] for g in grp16_a]
        mbr16_a = [select_trajectory_mbr(g, vocab=vocab)["selected_text"] for g in grp16_a]
        audit_report = {
            "version_tag": args.version_tag,
            "audit_ckpt": str(audit_dir),
            "audit_tag": audit_tag,
            "val790_raw_greedy": aggregate_generation_metrics(raw_a, val_full_golds, vocab=vocab, ddi_matrix=ddi_matrix),
            "val790_trie_greedy": aggregate_generation_metrics(trie_a, val_full_golds, vocab=vocab, ddi_matrix=ddi_matrix),
            "val790_mbr8": aggregate_generation_metrics(mbr8_a, val_full_golds, vocab=vocab, ddi_matrix=ddi_matrix),
            "val790_mbr16": aggregate_generation_metrics(mbr16_a, val_full_golds, vocab=vocab, ddi_matrix=ddi_matrix),
        }
        atomic_write_json(run_dir / "stage2_val790_audit.json", audit_report)
        print(
            f"[{args.version_tag}] FINAL VAL-790 AUDIT ({audit_tag}):\n"
            f"  Raw-Greedy : J={audit_report['val790_raw_greedy']['jaccard']*100:.2f}% F1={audit_report['val790_raw_greedy']['f1']*100:.2f}% DDI={audit_report['val790_raw_greedy']['ddi_rate']*100:.2f}%\n"
            f"  Trie-Greedy: J={audit_report['val790_trie_greedy']['jaccard']*100:.2f}% F1={audit_report['val790_trie_greedy']['f1']*100:.2f}% DDI={audit_report['val790_trie_greedy']['ddi_rate']*100:.2f}%\n"
            f"  MBR@8      : J={audit_report['val790_mbr8']['jaccard']*100:.2f}% F1={audit_report['val790_mbr8']['f1']*100:.2f}% DDI={audit_report['val790_mbr8']['ddi_rate']*100:.2f}%\n"
            f"  MBR@16     : J={audit_report['val790_mbr16']['jaccard']*100:.2f}% F1={audit_report['val790_mbr16']['f1']*100:.2f}% DDI={audit_report['val790_mbr16']['ddi_rate']*100:.2f}%",
            flush=True,
        )
        async_test_eval.shutdown(wait_pending=True, timeout_sec=3600.0)
        print(f"[{args.version_tag}] Done in {(time.time() - t_start)/60.0:.2f}m.", flush=True)
    finally:
        shutil.rmtree(shm_dir, ignore_errors=True)
        try:
            os.killpg(os.getpgid(vllm_proc.pid), signal.SIGTERM)
        except Exception:
            vllm_proc.terminate()
        vllm_log_fp.close()


if __name__ == "__main__":
    main()
