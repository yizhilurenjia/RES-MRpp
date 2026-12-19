#!/usr/bin/env python3
"""Stage 1 Canonical Self-Distillation Trainer (`s1-v1.1.0` .. `s1-v1.4.0`, `Canon-Set-OPSD`).

The weights listed below are the original `s1-v1.1.0` design values. The argparse defaults
and each run's launch command are authoritative (e.g. `s1-v1.3.0` ran alpha=0.15, beta=0.60,
gamma=0.25, w_stop_decision=0.80, 400 OPSD steps). `s1-v1.4.0` adds `--stop-at-slot-cap`
(Term A teaches `</answer>` once |Y*| slots are emitted); see `docs/s1-v1.4.0_slot_cap_stop.md`.

Strictly 100% Pure Single-Head `Llama-3.2-3B-Instruct` Autoregressive Generation:
  - ZERO extra heads, ZERO external TF-IDF/RKHS predictors, ZERO Stage 1 DDI access,
    ZERO `<think>` template overwriting, and ZERO legacy `input/output/rag_*` leakage.
  - Uses EHR Canonicalization (`structured_reconcile=True`: longitudinal visit recurrence,
    persistent vs. new acute diagnoses, and static meds.txt-verified `[INN]` inline tags).
  - Full-cohort (`3,158` train) leak-free 3B Privileged Self-Teacher Anchor Cache
    `(z_T, sigma_0(Y*))` synthesized on GPU-0 `vLLM` (`temperature=0.0` + retries at `0.5`).
  - Phase 1 (`200` steps): Full-cohort Warmup with `w_think=0.35`, `w_stop_decision=0.42`.
  - Phase 2 (`600` steps): Asymmetric Triple `Canon-Set-OPSD`:
      * Term A (`alpha=0.25`): On-policy Set-OPSD Reverse-KL (`sigma*(a_hat, Y*)` +
        593-Drug BPE Prefix-Trie frontier calibration, `penalize_premature_stop=False`).
      * Term B (`beta=0.45`): On-policy `<think>` + strictly canonical alphabetical
        `<answer> sort_lex(Y*)</answer><|eot_id|>` Forward-CE (`w_stop=0.42`).
      * Term C (`gamma=0.30`): Microbatched Privileged Self-Teacher Think-Anchor
        anchor `(z_T, sigma_0(Y*))` (`w_think=0.35`, `w_stop=0.42`) to prevent `<think>`
        collapse and maximize 3,158-patient pharmacological grounding.
  - Evaluates `Pure-AR Greedy`, `Greedy + 593-Trie`, `val-100 K=8` (`MBR@8`, `Pass@8`,
    `SafePass@8`), and runs a complete `val-790` Upper-Bound Ceiling Audit at completion.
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

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from src.eval.async_test_eval import AsyncTestEvaluator
from src.data.prompt_builder import (
    build_student_messages,
    build_teacher_messages,
    parse_list_field,
    render_chat_prompt,
)
from src.eval.metrics import aggregate_generation_metrics
from src.format.drug_trie import DrugTrieIndex
from src.format.parser import MedVocab, check_privileged_leakage, parse_generation
from src.format.vllm_trie_logits import select_trajectory_mbr
from src.opsd.loss import compute_sequence_opsd_loss
from src.opsd.set_projection import project_nearest_permutation, static_lex_permutation
from src.stage2.rapo_reward import RAPORewardConfig, score_group_rollouts


def atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def cap_prompt_tokens(p_ids: list[int], max_prompt_tokens: int = 3100) -> list[int]:
    if len(p_ids) <= max_prompt_tokens:
        return p_ids
    keep_head = 768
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


def record_key(rec: Mapping[str, Any]) -> str:
    return f"{rec.get('subject_id')}_{rec.get('hadm_id')}"


def build_fallback_clean_think(rec: dict[str, Any]) -> str:
    diags = parse_list_field(rec.get("curr_diagnosis"))[:8]
    procs = parse_list_field(rec.get("curr_procedures"))[:4]
    hdrugs = parse_list_field(rec.get("history_drugs"))[:10]
    d_txt = ", ".join(diags) if diags else "active inpatient conditions"
    p_txt = f" and procedures ({', '.join(procs)})" if procs else ""
    h_txt = ", ".join(hdrugs) if hdrugs else "home baseline regimen"
    return (
        f"1. Home & Prior Regimen Reconciliation: Reconcile prior medications ({h_txt}) against current clinical status and documented allergies.\n"
        f"2. Acute Inpatient Therapy: Address active diagnoses ({d_txt}){p_txt} with targeted inpatient pharmacotherapy and organ support.\n"
        "3. Final Regimen Check: Confirmed indication coverage and canonical alphabetical ordering."
    )


class VLLMClient3B:
    def __init__(self, server_url: str, shm_lora_root: Path, eot_token_id: int = 128009) -> None:
        self.server_url = server_url.rstrip("/")
        self.shm_lora_root = shm_lora_root
        self.shm_lora_root.mkdir(parents=True, exist_ok=True)
        self.eot_token_id = int(eot_token_id)
        self._lora_counter = 40000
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

    def sync_lora(self, peft_model: Any) -> tuple[int, str]:
        self._lora_counter += 1
        lid = self._lora_counter
        target_dir = self.shm_lora_root / f"lora_{lid}"
        if target_dir.exists():
            shutil.rmtree(target_dir)
        peft_model.save_pretrained(str(target_dir))
        self._recent_dirs.append(target_dir)
        while len(self._recent_dirs) > 2:
            old = self._recent_dirs.pop(0)
            if old.exists():
                shutil.rmtree(old, ignore_errors=True)
        return lid, str(target_dir)

    def generate(
        self,
        prompts: Sequence[str],
        lora_id: int = 0,
        lora_path: str | None = None,
        temperature: float = 0.0,
        top_p: float = 0.95,
        n: int = 1,
        max_tokens: int = 1536,
        seed: int | None = None,
        stop_token_ids: Sequence[int] = (128001, 128008, 128009),
        enforce_drug_trie: bool = False,
        chunk_size: int = 256,
    ) -> Any:
        all_texts: list[str] = []
        all_seqs: list[list[int]] = []
        all_group_texts: list[list[str]] = []
        stop_set = set(int(x) for x in stop_token_ids)

        eff_chunk = max(16, int(chunk_size) // max(1, int(n)))
        for start in range(0, len(prompts), eff_chunk):
            batch_prompts = list(prompts[start : start + eff_chunk])
            payload: dict[str, Any] = {
                "prompts": batch_prompts,
                "lora_id": int(lora_id),
                "lora_path": lora_path,
                "n": int(n),
                "temperature": float(temperature),
                "top_p": float(top_p),
                "max_tokens": int(max_tokens),
                "stop_token_ids": list(stop_token_ids),
                "enforce_drug_trie": bool(enforce_drug_trie),
            }
            if seed is not None:
                payload["seed"] = int(seed)
            req = urllib.request.Request(
                f"{self.server_url}/generate",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=600.0) as resp:
                out = json.loads(resp.read().decode("utf-8"))
            if n > 1:
                all_group_texts.extend(out["group_texts"])
            else:
                all_texts.extend(out["texts"])
                for seq in out["token_ids"]:
                    s_list = [int(t) for t in seq]
                    if s_list and s_list[-1] in stop_set:
                        all_seqs.append(s_list[:-1] + [self.eot_token_id])
                    else:
                        all_seqs.append(s_list)

        if n > 1:
            return all_group_texts
        return all_texts, all_seqs


def build_full_self_teacher_anchor_cache(
    vllm_client: VLLMClient3B,
    tokenizer: Any,
    vocab: MedVocab,
    train_records: list[dict[str, Any]],
    cache_path: Path,
    seed: int = 42,
) -> dict[str, dict[str, Any]]:
    if cache_path.exists() and cache_path.stat().st_size > 100_000:
        rows = [json.loads(l) for l in cache_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        if len(rows) >= int(0.85 * len(train_records)):
            print(
                f"[s1-v1.1.0] Reusing {len(rows)}/{len(train_records)} cached 3B Self-Teacher anchors -> {cache_path}",
                flush=True,
            )
            return {record_key(r): r for r in rows}

    t0 = time.time()
    anchors_by_key: dict[str, dict[str, Any]] = {}
    pending_indices = list(range(len(train_records)))
    rounds = [(0.0, None), (0.5, seed + 11), (0.65, seed + 29)]

    for r_idx, (temp, r_seed) in enumerate(rounds):
        if not pending_indices:
            break
        sub_recs = [train_records[i] for i in pending_indices]
        t_prompts = [
            render_chat_prompt(
                tokenizer,
                build_teacher_messages(
                    r,
                    static_lex_permutation(r["target"]),
                    include_rag_soft_ref=False,
                    structured_reconcile=True,
                ),
            )
            for r in sub_recs
        ]
        print(
            f"[s1-v1.1.0] Anchor round {r_idx+1}: generating {len(sub_recs)} 3B Self-Teacher trajectories (temp={temp})...",
            flush=True,
        )
        texts, _ = vllm_client.generate(
            t_prompts,
            lora_id=0,
            lora_path=None,
            temperature=temp,
            max_tokens=1024,
            seed=r_seed,
        )
        still_pending: list[int] = []
        for idx_orig, rec, raw_txt in zip(pending_indices, sub_recs, texts):
            parsed = parse_generation(raw_txt, vocab=vocab)
            gold_lex = static_lex_permutation(rec["target"])
            if (
                parsed.format_ok
                and parsed.exact_valid_seq == gold_lex
                and not check_privileged_leakage(parsed.think_text)
            ):
                s_prompt = render_chat_prompt(
                    tokenizer,
                    build_student_messages(rec, include_rag_soft_ref=False, structured_reconcile=True),
                )
                ans_str = "; ".join(gold_lex)
                canon_resp = (
                    f"<think>\n{parsed.think_text.strip()}\n</think><answer> {ans_str}</answer>"
                )
                anchors_by_key[record_key(rec)] = {
                    "subject_id": rec["subject_id"],
                    "hadm_id": rec["hadm_id"],
                    "student_prompt": s_prompt,
                    "target_response": canon_resp,
                }
            else:
                still_pending.append(idx_orig)
        pending_indices = still_pending

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "w", encoding="utf-8") as f:
        for rec in train_records:
            row = anchors_by_key.get(record_key(rec))
            if row is not None:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(
        f"[s1-v1.1.0] Built {len(anchors_by_key)}/{len(train_records)} strict leak-free 3B Self-Teacher anchors in {time.time()-t0:.1f}s!",
        flush=True,
    )
    return anchors_by_key


def build_response_loss_weights(
    resp_ids: Sequence[int],
    trie_index: DrugTrieIndex,
    w_think: float,
    w_stop_decision: float,
) -> list[float]:
    r_len = len(resp_ids)
    span = trie_index.locate_tag_token_spans(resp_ids)
    if not span.get("found"):
        return [1.0] * r_len

    c_start = int(span["content_start_tok"])
    close_start = int(span["close_start_tok"])
    weights = [1.0] * r_len
    for idx in range(min(c_start, r_len)):
        weights[idx] = float(w_think)
    if 0 <= close_start < r_len:
        weights[close_start] = float(w_stop_decision)
    return weights


def run_ce_microbatches(
    peft_model: Any,
    items: list[tuple[list[int], list[int], list[float]]],
    subbatch: int,
    pad_token_id: int,
    device: Any,
    loss_scale: float,
    F_mod: Any,
    torch_mod: Any,
) -> float:
    """Compute microbatched padded weighted CE and call `.backward()` incrementally."""
    total_loss_val = 0.0
    n_items = len(items)
    if n_items == 0:
        return 0.0

    for sb0 in range(0, n_items, subbatch):
        sub_items = items[sb0 : sb0 + subbatch]
        m_sb = len(sub_items)
        max_p = max(len(x[0]) for x in sub_items)
        max_r = max(len(x[1]) for x in sub_items)
        tot_aligned = max_p + max_r

        inp = torch_mod.full((m_sb, tot_aligned), pad_token_id, dtype=torch_mod.long, device=device)
        attn = torch_mod.zeros((m_sb, tot_aligned), dtype=torch_mod.long, device=device)
        for k_i, (p_ids, r_ids, _) in enumerate(sub_items):
            p_l = len(p_ids)
            r_l = len(r_ids)
            start_p = max_p - p_l
            inp[k_i, start_p:max_p] = torch_mod.tensor(p_ids, dtype=torch_mod.long, device=device)
            inp[k_i, max_p : max_p + r_l] = torch_mod.tensor(r_ids, dtype=torch_mod.long, device=device)
            attn[k_i, start_p : max_p + r_l] = 1

        pos_ids = (attn.cumsum(dim=-1) - 1).clamp(min=0)
        logits = peft_model(
            input_ids=inp,
            attention_mask=attn,
            position_ids=pos_ids,
            use_cache=False,
            logits_to_keep=max_r + 1,
        ).logits

        sb_loss = logits.sum() * 0.0
        for k_i, (_, r_ids, w_ids) in enumerate(sub_items):
            r_l = len(r_ids)
            tgt = torch_mod.tensor(r_ids, dtype=torch_mod.long, device=device)
            wt = torch_mod.tensor(w_ids, dtype=torch_mod.float32, device=device)
            per_tok_ce = F_mod.cross_entropy(logits[k_i, :r_l, :].float(), tgt, reduction="none")
            seq_ce = (per_tok_ce * wt).sum() / wt.sum().clamp(min=1.0)
            sb_loss = sb_loss + (seq_ce * loss_scale) / float(n_items)
            total_loss_val += float(seq_ce.detach().item()) / float(n_items)

        sb_loss.backward()

    return total_loss_val


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1 Canon-Set-OPSD (`s1-v1.3.0`)")
    parser.add_argument("--version-tag", type=str, default="s1-v1.3.2-mimic4")
    parser.add_argument("--project-root", type=Path, default=Path("/home/qluai/RORES-MR2_wc"))
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--anchor-cache", type=Path, default=None)
    parser.add_argument("--init-adapter", type=Path, default=None)
    parser.add_argument("--vllm-port", type=int, default=29589)
    parser.add_argument("--lora-r", type=int, default=64)
    parser.add_argument("--lora-alpha", type=int, default=128)
    parser.add_argument("--warmup-steps", type=int, default=400)
    parser.add_argument("--warmup-batch-size", type=int, default=16)
    parser.add_argument("--warmup-subbatch", type=int, default=4)
    parser.add_argument("--warmup-lr", type=float, default=1e-4)
    parser.add_argument("--w-think-warmup", type=float, default=1.0)
    parser.add_argument("--w-stop-warmup", type=float, default=1.0)
    parser.add_argument("--w-stop-decision", type=float, default=0.80)
    parser.add_argument("--opsd-steps", type=int, default=1600)
    parser.add_argument("--opsd-batch-size", type=int, default=16)
    parser.add_argument("--opsd-lr", type=float, default=4.5e-5)
    parser.add_argument("--opsd-min-lr", type=float, default=3e-6)
    parser.add_argument("--alpha-onpolicy-kl", type=float, default=0.15)
    parser.add_argument("--think-kl-weight", type=float, default=0.0)
    parser.add_argument("--beta-canon-comp", type=float, default=0.60)
    parser.add_argument("--proj-target", type=str, choices=["sigma_star", "gold_lex"], default="sigma_star")
    parser.add_argument("--stop-at-slot-cap", action="store_true", default=False)
    parser.add_argument("--no-stop-at-slot-cap", action="store_false", dest="stop_at_slot_cap")
    parser.add_argument("--slot-cap-ratio", type=float, default=1.0)
    parser.add_argument("--early-stop-min-step", type=int, default=600)
    parser.add_argument("--early-stop-patience", type=int, default=5)
    parser.add_argument("--early-stop-min-delta", type=float, default=0.0015)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--vllm-gpu", type=str, default="0")
    parser.add_argument("--train-gpu", type=str, default="1")
    parser.add_argument("--test-gpu", type=str, default="2")
    parser.add_argument("--test-vllm-port", type=int, default=29598)
    parser.add_argument("--test-eval-mode", type=str, choices=["inline", "async", "off"], default="off")
    parser.add_argument("--auto-test-on-best", action="store_true", default=False)
    parser.add_argument("--val-eval-size", type=int, default=1000, help="Fixed-seed val subset size for periodic selection (0 = full val).")
    parser.add_argument("--skip-final-audit", action="store_true", default=False, help="Skip K=16 final val ceiling audit inside trainer.")
    parser.add_argument("--no-auto-test", action="store_false", dest="auto_test_on_best")
    parser.add_argument("--gamma-think-anchor", type=float, default=0.25)
    parser.add_argument("--w-think-anchor", type=float, default=1.0)
    parser.add_argument("--anchor-subbatch", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t_start = time.time()
    random.seed(args.seed)
    root = args.project_root.resolve()
    git_info = get_git_info(root)
    run_dir = args.run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)

    meta_dir = root/"data/mimic4/mimic4"
    data_dir = root/"data/mimic4/can0.2_ddi10"
    llama3_path = root / "models/Llama-3.2-3B-Instruct"

    with open(data_dir / "sft_training_data_train.jsonl", "r", encoding="utf-8") as f:
        train_records = [json.loads(line) for line in f if line.strip()]
    with open(data_dir / "sft_training_data_val.jsonl", "r", encoding="utf-8") as f:
        val_records = [json.loads(line) for line in f if line.strip()]
    with open(data_dir / "sft_training_data_test.jsonl", "r", encoding="utf-8") as f:
        test_records = [json.loads(line) for line in f if line.strip()]

    # Start persistent vLLM 3B server on --vllm-gpu (supports `enforce_drug_trie` via V1 AdapterLogitsProcessor)
    vllm_url = f"http://127.0.0.1:{args.vllm_port}"
    vllm_log_path = run_dir / "vllm_server.log"
    env_v0 = os.environ.copy()
    env_v0["CUDA_VISIBLE_DEVICES"] = str(args.vllm_gpu)
    env_v0["RORES_PROJECT_ROOT"] = str(root)
    vllm_proc = subprocess.Popen(
        [
            sys.executable,
            str(root / "scripts/vllm_lora_server.py"),
            "--model-path",
            str(llama3_path),
            "--port",
            str(args.vllm_port),
            "--max-model-len",
            "4096",
            "--gpu-mem-util",
            "0.75",
        ],
        cwd=str(root),
        env=env_v0,
        stdout=open(vllm_log_path, "w", encoding="utf-8"),
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    (run_dir / "vllm_gpu0.pid").write_text(str(vllm_proc.pid), encoding="utf-8")
    (run_dir / "train.pid").write_text(str(os.getpid()), encoding="utf-8")
    shm_dir = Path(f"/dev/shm/rores_{args.version_tag}")
    try:
        async_test_eval = AsyncTestEvaluator(
            version_tag=args.version_tag,
            run_dir=run_dir,
            project_root=root,
            gpu=args.test_gpu,
            vllm_port=args.test_vllm_port,
            seed=args.seed,
            enabled=(args.auto_test_on_best and args.test_eval_mode == "async"),
        )

        # Pin PyTorch learner strictly to GPU 1
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.train_gpu)
        import torch
        import torch.nn.functional as F
        from peft import LoraConfig, PeftModel, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer

        torch.manual_seed(args.seed)
        device = torch.device("cuda:0")

        vocab = MedVocab.from_files(meta_dir / "meds.txt", meta_dir / "med_name2idx.json")
        with open(meta_dir / "ddi_A_final.pkl", "rb") as f:
            ddi_matrix_eval_only = pickle.load(f)

        tokenizer = AutoTokenizer.from_pretrained(str(llama3_path))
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

        vllm_client = VLLMClient3B(vllm_url, shm_lora_root=shm_dir, eot_token_id=eot_token_id)

        base_model = AutoModelForCausalLM.from_pretrained(
            str(llama3_path), dtype=torch.bfloat16, attn_implementation="sdpa"
        ).to(device)
        if args.init_adapter and (args.init_adapter / "adapter_config.json").exists():
            print(
                f"[{args.version_tag}] Loading Warmup Adapter from {args.init_adapter} on GPU 1...",
                flush=True,
            )
            peft_model = PeftModel.from_pretrained(base_model, str(args.init_adapter), is_trainable=True)
        else:
            print(
                f"[{args.version_tag}] Loading fresh Llama-3.2-3B-Instruct + LoRA(r={args.lora_r}) on GPU 1...",
                flush=True,
            )
            lora_cfg = LoraConfig(
                r=args.lora_r,
                lora_alpha=args.lora_alpha,
                lora_dropout=0.05,
                bias="none",
                task_type="CAUSAL_LM",
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            )
            peft_model = get_peft_model(base_model, lora_cfg)
        peft_model.enable_input_require_grads()
        peft_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

        vllm_client.wait_ready(timeout_sec=240.0)
        print(f"[{args.version_tag}] GPU-0 vLLM 3B Engine READY!", flush=True)

        # Full 3,158-patient 3B Self-Teacher Anchor Cache
        anchor_cache_path = args.anchor_cache or (root / "runs/stage1/cache_self3b_canon_anchors_v12.jsonl")
        anchors_by_key = build_full_self_teacher_anchor_cache(
            vllm_client=vllm_client,
            tokenizer=tokenizer,
            vocab=vocab,
            train_records=train_records,
            cache_path=anchor_cache_path,
            seed=args.seed,
        )

        # Pre-tokenize anchors once: full-weight Warmup (`w_think=1.0, w_stop=1.0`) vs Phase 2 Anchor
        tokenized_anchors_by_key: dict[str, tuple[list[int], list[int], list[float]]] = {}
        tokenized_warmup: list[tuple[list[int], list[int], list[float]]] = []
        for k, row in anchors_by_key.items():
            p_ids = cap_prompt_tokens(
                tokenizer.encode(row["student_prompt"], add_special_tokens=False),
                max_prompt_tokens=3100,
            )
            r_ids = [
                int(t) for t in tokenizer.encode(row["target_response"], add_special_tokens=False)
            ] + [int(eot_token_id)]
            w_warmup = build_response_loss_weights(
                r_ids,
                trie_index=trie_index,
                w_think=args.w_think_warmup,
                w_stop_decision=args.w_stop_warmup,
            )
            w_anchor = build_response_loss_weights(
                r_ids,
                trie_index=trie_index,
                w_think=args.w_think_anchor,
                w_stop_decision=args.w_stop_decision,
            )
            tokenized_warmup.append((p_ids, r_ids, w_warmup))
            tokenized_anchors_by_key[k] = (p_ids, r_ids, w_anchor)

        val_rng = random.Random(args.seed)
        if args.val_eval_size > 0 and args.val_eval_size < len(val_records):
            val_eval_rng = random.Random(args.seed + 777)
            val_eval_indices = sorted(val_eval_rng.sample(range(len(val_records)), args.val_eval_size))
            val_eval_records = [val_records[i] for i in val_eval_indices]
        else:
            val_eval_records = val_records
        val_eval_tag = f"val-{len(val_eval_records)}"
        val_fast_indices = sorted(val_rng.sample(range(len(val_eval_records)), min(100, len(val_eval_records))))
        val_full_prompts = [
            render_chat_prompt(
                tokenizer,
                build_student_messages(r, include_rag_soft_ref=False, structured_reconcile=True),
            )
            for r in val_eval_records
        ]
        val_fast_prompts = [val_full_prompts[i] for i in val_fast_indices]
        val_full_golds = [r["target"] for r in val_eval_records]
        val_fast_golds = [val_full_golds[i] for i in val_fast_indices]
        print(
            f"[{args.version_tag}] MIMIC-IV val protocol: periodic selection on {val_eval_tag} "
            f"(out of {len(val_records)}), fast monitor on val-{len(val_fast_golds)}.",
            flush=True,
        )
        test_full_prompts = (
            [
                render_chat_prompt(
                    tokenizer,
                    build_student_messages(r, include_rag_soft_ref=False, structured_reconcile=True),
                )
                for r in test_records
            ]
            if args.auto_test_on_best and args.test_eval_mode == "inline"
            else []
        )
        test_full_golds = [r["target"] for r in test_records]
        test_eval_history_path = run_dir / "test_eval_history.jsonl"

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
                f"[{args.version_tag}][InlineTestEval s={step_num}] New best_ckpt! Running test-789 on GPU {args.vllm_gpu}...",
                flush=True,
            )
            raw_t, _ = vllm_client.generate(
                test_full_prompts, lora_id=lid_t, lora_path=lpath_t, temperature=0.0,
                max_tokens=1536, enforce_drug_trie=False,
            )
            trie_t, _ = vllm_client.generate(
                test_full_prompts, lora_id=lid_t, lora_path=lpath_t, temperature=0.0,
                max_tokens=1536, enforce_drug_trie=True,
            )
            grp16_t = vllm_client.generate(
                test_full_prompts, lora_id=lid_t, lora_path=lpath_t, temperature=0.75,
                top_p=0.95, n=16, max_tokens=1280, seed=args.seed, enforce_drug_trie=True,
            )
            mbr8_t = [select_trajectory_mbr(g[:8], vocab=vocab)["selected_text"] for g in grp16_t]
            mbr16_t = [select_trajectory_mbr(g, vocab=vocab)["selected_text"] for g in grp16_t]

            m_raw_t = aggregate_generation_metrics(raw_t, test_full_golds, vocab=vocab, ddi_matrix=ddi_matrix_eval_only)
            m_trie_t = aggregate_generation_metrics(trie_t, test_full_golds, vocab=vocab, ddi_matrix=ddi_matrix_eval_only)
            m_m8_t = aggregate_generation_metrics(mbr8_t, test_full_golds, vocab=vocab, ddi_matrix=ddi_matrix_eval_only)
            m_m16_t = aggregate_generation_metrics(mbr16_t, test_full_golds, vocab=vocab, ddi_matrix=ddi_matrix_eval_only)

            b8_t = bs8_t = b16_t = bs16_t = 0.0
            for g, gm in zip(grp16_t, test_full_golds):
                sc8 = score_group_rollouts(g[:8], gm, vocab, ddi_matrix_eval_only, pass8_cfg)
                js8, ds8 = sc8["jaccards"], sc8["ddis"]
                b8_t += max(js8) if js8 else 0.0
                sjs8 = [j for j, d in zip(js8, ds8) if d <= 0.10]
                bs8_t += max(sjs8) if sjs8 else (max(js8) if js8 else 0.0)
                sc16 = score_group_rollouts(g, gm, vocab, ddi_matrix_eval_only, pass8_cfg)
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
                f"MBR@8 J={m_m8_t['jaccard']*100:.2f}% | MBR@16 J={m_m16_t['jaccard']*100:.2f}% "
                f"F1={m_m16_t['f1']*100:.2f}% (DDI {m_m16_t['ddi_rate']*100:.2f}%) | "
                f"Pass@16={p16_t*100:.2f}%(Safe={sp16_t*100:.2f}%)",
                flush=True,
            )

        eval_log_path = run_dir / "eval_history.jsonl"
        step_log_path = run_dir / "train_steps.jsonl"
        live_status_path = run_dir / "live_status.json"
        best_ckpt_dir = run_dir / "best_ckpt"
        warmup_ckpt_dir = run_dir / "warmup_200_ckpt"

        best_val_jaccard = -1.0
        best_val_f1 = -1.0
        best_phase_tag = "none"
        eval_history: list[dict[str, Any]] = []
        pass8_cfg = RAPORewardConfig(mode="rapo_core")

        def evaluate_pure_ar(
            phase_label: str,
            step_num: int,
            full: bool,
            check_pass8: bool = False,
            full_mbr: bool = False,
        ) -> dict[str, Any]:
            nonlocal best_val_jaccard, best_val_f1, best_phase_tag
            t_ev = time.time()
            lid, lpath = vllm_client.sync_lora(peft_model)

            if full:
                texts_raw, _ = vllm_client.generate(
                    val_full_prompts,
                    lora_id=lid,
                    lora_path=lpath,
                    temperature=0.0,
                    max_tokens=1536,
                    enforce_drug_trie=False,
                )
                texts_trie, _ = vllm_client.generate(
                    val_full_prompts,
                    lora_id=lid,
                    lora_path=lpath,
                    temperature=0.0,
                    max_tokens=1536,
                    enforce_drug_trie=True,
                )
                ev_sec = round(time.time() - t_ev, 2)
                m_raw = aggregate_generation_metrics(
                    texts_raw, val_full_golds, vocab=vocab, ddi_matrix=ddi_matrix_eval_only
                )
                m_trie = aggregate_generation_metrics(
                    texts_trie, val_full_golds, vocab=vocab, ddi_matrix=ddi_matrix_eval_only
                )
                extra_summary: dict[str, Any] = {
                    "trie_greedy_jaccard": m_trie["jaccard"],
                    "trie_greedy_f1": m_trie["f1"],
                    "trie_greedy_precision": m_trie["precision"],
                    "trie_greedy_recall": m_trie["recall"],
                    "trie_greedy_avg_meds": m_trie["avg_pred_meds"],
                    "trie_greedy_ddi": m_trie["ddi_rate"],
                    "trie_greedy_oov": m_trie["oov_rate_slot_exact"],
                    "trie_greedy_parse": m_trie["format_parse_rate"],
                    "trie_len_corr": round(
                        float(
                            np.corrcoef(
                                [len(parse_generation(t, vocab).exact_unique_drugs) for t in texts_trie],
                                [len(g) for g in val_full_golds],
                            )[0, 1]
                        ),
                        4,
                    ) if len(texts_trie) > 2 else 0.0,
                    "think_sec2_rate": round(
                        sum("2. Medication Plan" in (parse_generation(t, vocab).think_text or "") for t in texts_trie)
                        / float(max(1, len(texts_trie))),
                        4,
                    ),
                    "think_sec3_rate": round(
                        sum("3. Quick Check" in (parse_generation(t, vocab).think_text or "") for t in texts_trie)
                        / float(max(1, len(texts_trie))),
                        4,
                    ),
                }

                if check_pass8 or full_mbr:
                    grp_prompts = val_full_prompts if full_mbr else val_fast_prompts
                    grp_golds = val_full_golds if full_mbr else val_fast_golds
                    grp_txts = vllm_client.generate(
                        grp_prompts,
                        lora_id=lid,
                        lora_path=lpath,
                        temperature=0.75,
                        top_p=0.95,
                        n=8,
                        max_tokens=1280,
                        seed=args.seed,
                        enforce_drug_trie=True,
                    )
                    b8 = 0.0
                    bs8 = 0.0
                    mbr_texts: list[str] = []
                    for gt, gm in zip(grp_txts, grp_golds):
                        sc = score_group_rollouts(gt, gm, vocab, ddi_matrix_eval_only, pass8_cfg)
                        js, ds = sc["jaccards"], sc["ddis"]
                        b8 += max(js) if js else 0.0
                        sjs = [j for j, d in zip(js, ds) if d <= 0.10]
                        bs8 += max(sjs) if sjs else (max(js) if js else 0.0)
                        mbr_res = select_trajectory_mbr(gt, vocab=vocab)
                        mbr_texts.append(mbr_res["selected_text"])
                    m_mbr = aggregate_generation_metrics(
                        mbr_texts, grp_golds, vocab=vocab, ddi_matrix=ddi_matrix_eval_only
                    )
                    prefix = "val790" if full_mbr else "val100"
                    extra_summary[f"{prefix}_mbr8_jaccard"] = m_mbr["jaccard"]
                    extra_summary[f"{prefix}_mbr8_f1"] = m_mbr["f1"]
                    extra_summary[f"{prefix}_mbr8_precision"] = m_mbr["precision"]
                    extra_summary[f"{prefix}_mbr8_recall"] = m_mbr["recall"]
                    extra_summary[f"{prefix}_mbr8_avg_meds"] = m_mbr["avg_pred_meds"]
                    extra_summary[f"{prefix}_mbr8_ddi"] = m_mbr["ddi_rate"]
                    extra_summary[f"{prefix}_pass_at_8"] = round(b8 / len(grp_prompts), 4)
                    extra_summary[f"{prefix}_safe_pass_at_8"] = round(bs8 / len(grp_prompts), 4)

                entry = {
                    "phase": phase_label,
                    "step": step_num,
                    "split": val_eval_tag,
                    "decoding": "pure_autoregressive_greedy_and_trie",
                    "elapsed_min": round((time.time() - t_start) / 60.0, 2),
                    "eval_seconds": round(time.time() - t_ev, 2),
                    **m_raw,
                    **extra_summary,
                }
                with open(eval_log_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(entry, ensure_ascii=False) + "\n")
                eval_history.append(entry)

                # Checkpoint selection uses Trie-Constrained Pure-AR Greedy (same single LM head!)
                sel_j = float(m_trie["jaccard"])
                sel_f1 = float(m_trie["f1"])
                tag = ""
                if sel_j > best_val_jaccard + 1e-6 or (
                    abs(sel_j - best_val_jaccard) <= 1e-6 and sel_f1 > best_val_f1
                ):
                    best_val_jaccard = sel_j
                    best_val_f1 = sel_f1
                    best_phase_tag = f"{phase_label}_step{step_num}"
                    tag = " *BEST*"
                    if best_ckpt_dir.exists():
                        shutil.rmtree(best_ckpt_dir)
                    best_ckpt_dir.mkdir(parents=True, exist_ok=True)
                    peft_model.save_pretrained(str(best_ckpt_dir))
                    tokenizer.save_pretrained(str(best_ckpt_dir))
                    atomic_write_json(
                        best_ckpt_dir / "best_metrics.json",
                        {"best_phase": best_phase_tag, **entry},
                    )
                    if step_num > 0 and args.auto_test_on_best:
                        v_sum = {
                            "phase": phase_label,
                            "trie_jaccard": sel_j,
                            "trie_f1": sel_f1,
                            "trie_ddi": float(m_trie["ddi_rate"]),
                            "trie_len_corr": extra_summary["trie_len_corr"],
                            "think_sec2_rate": extra_summary["think_sec2_rate"],
                        }
                        if args.test_eval_mode == "inline":
                            run_inline_test_eval(step_num, best_ckpt_dir, v_sum)
                        elif args.test_eval_mode == "async":
                            async_test_eval.trigger_on_best_update(
                                step=step_num,
                                best_ckpt_dir=best_ckpt_dir,
                                val_summary=v_sum,
                            )
                    with open(run_dir / "val790_generations_raw.jsonl", "w", encoding="utf-8") as f:
                        for idx_r, (g_txt, g_meds) in enumerate(zip(texts_raw, val_full_golds)):
                            f.write(
                                json.dumps({"idx": idx_r, "generation": g_txt, "gold": g_meds}, ensure_ascii=False)
                                + "\n"
                            )
                    with open(run_dir / "val790_generations_trie.jsonl", "w", encoding="utf-8") as f:
                        for idx_r, (g_txt, g_meds) in enumerate(zip(texts_trie, val_full_golds)):
                            f.write(
                                json.dumps({"idx": idx_r, "generation": g_txt, "gold": g_meds}, ensure_ascii=False)
                                + "\n"
                            )

                if phase_label == "canon_set_opsd" and step_num > 0 and args.save_every > 0 and (step_num % args.save_every == 0):
                    s_ckpt = run_dir / f"ckpt_opsd_step_{step_num}"
                    s_ckpt.mkdir(parents=True, exist_ok=True)
                    peft_model.save_pretrained(str(s_ckpt))
                    tokenizer.save_pretrained(str(s_ckpt))

                mbr_str = ""
                if "val790_mbr8_jaccard" in extra_summary:
                    mbr_str = (
                        f" | val790 MBR@8={extra_summary['val790_mbr8_jaccard']*100:.2f}% "
                        f"(DDI={extra_summary['val790_mbr8_ddi']*100:.2f}%) "
                        f"Pass@8={extra_summary['val790_pass_at_8']*100:.2f}% "
                        f"Safe@8={extra_summary['val790_safe_pass_at_8']*100:.2f}%"
                    )
                elif "val100_mbr8_jaccard" in extra_summary:
                    mbr_str = (
                        f" | val100 MBR@8={extra_summary['val100_mbr8_jaccard']*100:.2f}% "
                        f"Pass@8={extra_summary['val100_pass_at_8']*100:.2f}% "
                        f"Safe@8={extra_summary['val100_safe_pass_at_8']*100:.2f}%"
                    )
                print(
                    f"[{args.version_tag}][EVAL {phase_label} s={step_num} {val_eval_tag}]{tag} "
                    f"Raw-J={m_raw['jaccard']*100:.2f}% | Trie-J={m_trie['jaccard']*100:.2f}% "
                    f"Trie-F1={m_trie['f1']*100:.2f}% (P={m_trie['precision']*100:.2f}%, R={m_trie['recall']*100:.2f}%) | "
                    f"Meds={m_trie['avg_pred_meds']:.1f}/{m_trie['avg_gold_meds']:.1f} | "
                    f"DDI(obs)={m_trie['ddi_rate']*100:.2f}% | RawParse={m_raw['format_parse_rate']*100:.1f}% "
                    f"RawOOV={m_raw['oov_rate_slot_exact']*100:.2f}% LenCorr={extra_summary['trie_len_corr']:.2f} "
                    f"Sec2/3={extra_summary['think_sec2_rate']*100:.0f}%/{extra_summary['think_sec3_rate']*100:.0f}% "f"Faith={m_trie['mention_faithfulness']*100:.1f}%"
                    f"{mbr_str} ({entry['eval_seconds']}s)",
                    flush=True,
                )
                return entry

            # Fast val-100 check with Trie-Greedy
            texts_trie, _ = vllm_client.generate(
                val_fast_prompts,
                lora_id=lid,
                lora_path=lpath,
                temperature=0.0,
                max_tokens=1536,
                enforce_drug_trie=True,
            )
            ev_sec = round(time.time() - t_ev, 2)
            m_fast = aggregate_generation_metrics(
                texts_trie, val_fast_golds, vocab=vocab, ddi_matrix=ddi_matrix_eval_only
            )
            m_fast["eval_seconds"] = ev_sec
            entry = {
                "phase": phase_label,
                "step": step_num,
                "split": "val-100",
                "decoding": "pure_ar_trie_greedy",
                "elapsed_min": round((time.time() - t_start) / 60.0, 2),
                **m_fast,
            }
            with open(eval_log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
            eval_history.append(entry)
            print(
                f"[{args.version_tag}][EVAL {phase_label} s={step_num} val-100] "
                f"Trie-J={m_fast['jaccard']*100:.2f}% | Trie-F1={m_fast['f1']*100:.2f}% "
                f"(P={m_fast['precision']*100:.2f}%, R={m_fast['recall']*100:.2f}%) | "
                f"Meds={m_fast['avg_pred_meds']:.1f} | DDI(obs)={m_fast['ddi_rate']*100:.2f}% | "
                f"Alpha={m_fast['alphabetical_order_rate']*100:.1f}% ({ev_sec}s)",
                flush=True,
            )
            return entry

        # ==================== PHASE 1: FULL-COHORT 3B SELF-TEACHER WARMUP ====================
        trainable_params = [p for p in peft_model.parameters() if p.requires_grad]
        if args.init_adapter and (args.init_adapter / "adapter_config.json").exists():
            print(
                f"[{args.version_tag}] Skipping Phase 1 Warmup (initialized from {args.init_adapter}). Evaluating Step 0 baseline...",
                flush=True,
            )
            evaluate_pure_ar(phase_label="warmup_done", step_num=0, full=True, check_pass8=True, full_mbr=False)
        else:
            opt_w = torch.optim.AdamW(trainable_params, lr=args.warmup_lr, weight_decay=0.01)
            w_rng = random.Random(args.seed + 101)
            w_pool: list[int] = []

            print(
                f"[{args.version_tag}] Phase 1: Running {args.warmup_steps}-step Full-Cohort Warmup "
                f"({len(tokenized_warmup)} anchors, w_think={args.w_think_warmup}, w_stop={args.w_stop_warmup})...",
                flush=True,
            )
            t_w0 = time.time()
            for w_step in range(1, args.warmup_steps + 1):
                while len(w_pool) < args.warmup_batch_size:
                    blk = list(range(len(tokenized_warmup)))
                    w_rng.shuffle(blk)
                    w_pool.extend(blk)
                b_slice = w_pool[: args.warmup_batch_size]
                w_pool = w_pool[args.warmup_batch_size :]

                if w_step <= 20:
                    cur_lr = args.warmup_lr * (w_step / 20.0)
                else:
                    prog = (w_step - 20) / float(max(1, args.warmup_steps - 20))
                    cur_lr = 2e-5 + (args.warmup_lr - 2e-5) * 0.5 * (1.0 + math.cos(math.pi * prog))
                for pg in opt_w.param_groups:
                    pg["lr"] = cur_lr

                peft_model.train()
                opt_w.zero_grad(set_to_none=True)
                items = [tokenized_warmup[i] for i in b_slice]
                step_l = run_ce_microbatches(
                    peft_model=peft_model,
                    items=items,
                    subbatch=args.warmup_subbatch,
                    pad_token_id=pad_token_id,
                    device=device,
                    loss_scale=1.0,
                    F_mod=F,
                    torch_mod=torch,
                )
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                opt_w.step()

                if w_step == 1 or w_step % 50 == 0:
                    print(
                        f"[{args.version_tag}][Warmup {w_step:3d}/{args.warmup_steps}] loss={step_l:.4f} lr={cur_lr:.2e}",
                        flush=True,
                    )

            warmup_ckpt_dir.mkdir(parents=True, exist_ok=True)
            peft_model.save_pretrained(str(warmup_ckpt_dir))
            print(
                f"[{args.version_tag}] Phase 1 Warmup finished in {(time.time()-t_w0)/60.0:.2f}m! Evaluating Step 0 baseline...",
                flush=True,
            )
            evaluate_pure_ar(phase_label="warmup_done", step_num=0, full=True, check_pass8=True, full_mbr=False)

        # ==================== PHASE 2: ASYMMETRIC TRIPLE `Canon-Set-OPSD` ====================
        opt_o = torch.optim.AdamW(trainable_params, lr=args.opsd_lr, weight_decay=0.01)
        o_rng = random.Random(args.seed + 2026)
        pool: list[int] = []
        # Early-stop reference: best val-790 Trie-J at the last significant improvement
        # (starts from the Step 0 baseline, i.e. the init adapter's score when resuming).
        es_ref_j = best_val_jaccard
        es_bad_evals = 0
        early_stopped = False

        print(
            f"[{args.version_tag}] Phase 2: Starting Canon-Set-OPSD ({args.opsd_steps} steps | "
            f"lr={args.opsd_lr:g}->{min(args.opsd_min_lr, args.opsd_lr):g}, "
            f"alpha={args.alpha_onpolicy_kl}, beta={args.beta_canon_comp}, gamma={args.gamma_think_anchor}, "
            f"proj={args.proj_target}, w_stop={args.w_stop_decision}, "
            f"stop_at_slot_cap={args.stop_at_slot_cap}, slot_cap_ratio={args.slot_cap_ratio})...",
            flush=True,
        )

        for step in range(1, args.opsd_steps + 1):
            t_st = time.time()
            while len(pool) < args.opsd_batch_size:
                blk = list(range(len(train_records)))
                o_rng.shuffle(blk)
                pool.extend(blk)
            b_idxs = pool[: args.opsd_batch_size]
            pool = pool[args.opsd_batch_size :]
            b_recs = [train_records[i] for i in b_idxs]

            if step <= 25:
                cur_lr = args.opsd_lr * (step / 25.0)
            else:
                prog = (step - 25) / float(max(1, args.opsd_steps - 25))
                min_lr = min(args.opsd_min_lr, args.opsd_lr)
                cur_lr = min_lr + (args.opsd_lr - min_lr) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
            for pg in opt_o.param_groups:
                pg["lr"] = cur_lr

            lid, lpath = vllm_client.sync_lora(peft_model)
            stu_prompts = [
                render_chat_prompt(
                    tokenizer,
                    build_student_messages(r, include_rag_soft_ref=False, structured_reconcile=True),
                )
                for r in b_recs
            ]
            # Keep training rollouts unconstrained so Set-OPSD directly penalizes/suppresses raw OOV & dups
            rollout_texts, rollout_seqs = vllm_client.generate(
                stu_prompts,
                lora_id=lid,
                lora_path=lpath,
                temperature=0.75,
                top_p=0.95,
                max_tokens=1280,
                seed=args.seed + step,
                enforce_drug_trie=False,
            )

            peft_model.train()
            opt_o.zero_grad(set_to_none=True)
            bs = len(b_recs)
            kl_acc = 0.0
            ce_acc = 0.0
            anc_acc = 0.0

            # Term C (Microbatched): Privileged 3B Self-Teacher Think-Anchor Distillation
            if args.gamma_think_anchor > 0.0:
                anchor_items = [
                    tokenized_anchors_by_key[record_key(r)]
                    for r in b_recs
                    if record_key(r) in tokenized_anchors_by_key
                ]
                if anchor_items:
                    anc_acc = run_ce_microbatches(
                        peft_model=peft_model,
                        items=anchor_items,
                        subbatch=args.anchor_subbatch,
                        pad_token_id=pad_token_id,
                        device=device,
                        loss_scale=args.gamma_think_anchor * (len(anchor_items) / float(bs)),
                        F_mod=F,
                        torch_mod=torch,
                    )

            # Terms A + B: Term A (`alpha`, `<answer>` Set-OPSD Reverse-KL only when `think_kl_weight=0`) +
            # Term B (`beta`, microbatched completion on `sigma_star` or `gold_lex` with `w_stop_decision`)
            term_b_items: list[tuple[list[int], list[int], list[float]]] = []
            for rec, s_prompt, r_txt, r_ids in zip(b_recs, stu_prompts, rollout_texts, rollout_seqs):
                gold = rec["target"]
                gold_lex = static_lex_permutation(gold)
                parsed_r = parse_generation(r_txt, vocab=vocab)
                proj = project_nearest_permutation(parsed_r.exact_valid_seq, gold)
                sigma_star = proj.sigma_star

                s_p_ids = cap_prompt_tokens(
                    tokenizer.encode(s_prompt, add_special_tokens=False), max_prompt_tokens=3100
                )

                if args.alpha_onpolicy_kl > 0.0 and len(r_ids) > 0 and parsed_r.format_ok:
                    r_cap = list(r_ids[:1280])
                    lr_len = len(r_cap)
                    t_prompt = render_chat_prompt(
                        tokenizer,
                        build_teacher_messages(
                            rec, sigma_star, include_rag_soft_ref=False, structured_reconcile=True
                        ),
                    )
                    t_p_ids = cap_prompt_tokens(
                        tokenizer.encode(t_prompt, add_special_tokens=False), max_prompt_tokens=3100
                    )
                    with torch.no_grad(), peft_model.disable_adapter():
                        peft_model.eval()
                        full_t = torch.tensor([t_p_ids + r_cap], dtype=torch.long, device=device)
                        tea_logits = peft_model(
                            input_ids=full_t, use_cache=False, logits_to_keep=lr_len + 1
                        ).logits[0, :lr_len, :].detach()
                    peft_model.train()

                    full_s = torch.tensor([s_p_ids + r_cap], dtype=torch.long, device=device)
                    stu_logits = peft_model(
                        input_ids=full_s, use_cache=False, logits_to_keep=lr_len + 1
                    ).logits[0, :lr_len, :]

                    opsd_out = compute_sequence_opsd_loss(
                        student_resp_logits=stu_logits,
                        teacher_resp_logits=tea_logits,
                        response_token_ids=r_cap,
                        gold_drugs=gold,
                        trie_index=trie_index,
                        use_trie_calibration=True,
                        lambda_think=args.think_kl_weight,
                        lambda_ans=1.0,
                        kl_clip_max=10.0,
                        eot_token_id=eot_token_id,
                        penalize_premature_stop=False,
                        stop_at_slot_cap=args.stop_at_slot_cap,
                        slot_cap_ratio=args.slot_cap_ratio,
                    )
                    onp_loss_t = opsd_out.loss
                    kl_acc += float(onp_loss_t.detach().item()) / bs
                    ((args.alpha_onpolicy_kl * onp_loss_t) / float(bs)).backward()

                target_seq = sigma_star if args.proj_target == "sigma_star" else gold_lex
                if args.beta_canon_comp > 0.0 and len(target_seq) > 0:
                    thk_str = (
                        f"<think>\n{parsed_r.think_text.strip()[:1600]}\n</think>"
                        if parsed_r.think_text.strip()
                        else f"<think>\n{build_fallback_clean_think(rec)}\n</think>"
                    )
                    canon_str = f"{thk_str}<answer> {'; '.join(target_seq)}</answer>"
                    c_ids = [
                        int(t) for t in tokenizer.encode(canon_str, add_special_tokens=False)
                    ] + [int(eot_token_id)]
                    c_span = trie_index.locate_tag_token_spans(c_ids)
                    if c_span.get("found") and c_span.get("think_range") is not None:
                        sup_start = max(0, int(c_span["think_range"][1]))
                    else:
                        sup_start = 0
                    sup_targets = c_ids[sup_start:]
                    if sup_targets:
                        c_weights_full = build_response_loss_weights(
                            c_ids, trie_index, w_think=0.0, w_stop_decision=args.w_stop_decision
                        )
                        sup_w = list(c_weights_full[sup_start:])
                        c_content_s = int(c_span.get("content_start_tok", sup_start))
                        for pos_w in range(0, max(0, min(len(sup_w), c_content_s - sup_start))):
                            sup_w[pos_w] = 1.0
                        term_b_items.append((s_p_ids + c_ids[:sup_start], sup_targets, sup_w))

            if term_b_items:
                ce_acc = run_ce_microbatches(
                    peft_model=peft_model,
                    items=term_b_items,
                    subbatch=args.anchor_subbatch,
                    pad_token_id=pad_token_id,
                    device=device,
                    loss_scale=args.beta_canon_comp * (len(term_b_items) / float(bs)),
                    F_mod=F,
                    torch_mod=torch,
                )

            grad_n = float(torch.nn.utils.clip_grad_norm_(trainable_params, 1.0).item())
            opt_o.step()

            total_loss_val = (
                args.alpha_onpolicy_kl * kl_acc
                + args.beta_canon_comp * ce_acc
                + args.gamma_think_anchor * anc_acc
            )
            roll_m = aggregate_generation_metrics(
                rollout_texts, [r["target"] for r in b_recs], vocab=vocab, ddi_matrix=None
            )
            step_sec = time.time() - t_st
            s_rec = {
                "phase": "canon_set_opsd",
                "step": step,
                "max_steps": args.opsd_steps,
                "loss": round(total_loss_val, 4),
                "set_kl": round(kl_acc, 4),
                "canon_ce": round(ce_acc, 4),
                "think_anc_ce": round(anc_acc, 4),
                "onp_jaccard": round(float(roll_m["jaccard"]), 4),
                "onp_f1": round(float(roll_m["f1"]), 4),
                "onp_alpha_rate": round(float(roll_m["alphabetical_order_rate"]), 4),
                "onp_parse_rate": round(float(roll_m["format_parse_rate"]), 4),
                "onp_avg_meds": round(float(roll_m["avg_pred_meds"]), 2),
                "grad_norm": round(grad_n, 4),
                "lr": cur_lr,
                "step_sec": round(step_sec, 2),
                "elapsed_min": round((time.time() - t_start) / 60.0, 2),
            }
            with open(step_log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(s_rec, ensure_ascii=False) + "\n")

            if step == 1 or step % 10 == 0 or step == args.opsd_steps:
                eta_m = ((args.opsd_steps - step) * step_sec) / 60.0
                print(
                    f"[{args.version_tag}][Canon-OPSD {step:3d}/{args.opsd_steps}] "
                    f"loss={s_rec['loss']:.3f} (KL={s_rec['set_kl']:.3f}, CE={s_rec['canon_ce']:.3f}, Anc={s_rec['think_anc_ce']:.3f}) | "
                    f"onp_J={s_rec['onp_jaccard']*100:.1f}% meds={s_rec['onp_avg_meds']:.1f} "
                    f"alpha={s_rec['onp_alpha_rate']*100:.0f}% parse={s_rec['onp_parse_rate']*100:.0f}% | "
                    f"{step_sec:.1f}s/it | ETA={eta_m:.1f}m",
                    flush=True,
                )

            do_full = (step % 100 == 0) or (step == args.opsd_steps)
            do_fast = (step % 50 == 0) and not do_full
            if do_full:
                evaluate_pure_ar(
                    "canon_set_opsd",
                    step,
                    full=True,
                    check_pass8=True,
                    full_mbr=(step == args.opsd_steps),
                )
                if args.early_stop_patience > 0 and step >= args.early_stop_min_step:
                    if best_val_jaccard >= es_ref_j + args.early_stop_min_delta:
                        es_ref_j = best_val_jaccard
                        es_bad_evals = 0
                    else:
                        es_bad_evals += 1
                    print(
                        f"[{args.version_tag}][EarlyStop s={step}] best={best_val_jaccard*100:.2f}% "
                        f"ref={es_ref_j*100:.2f}% no-gain evals={es_bad_evals}/{args.early_stop_patience} "
                        f"(min_delta={args.early_stop_min_delta*100:.2f}pt)",
                        flush=True,
                    )
                    if es_bad_evals >= args.early_stop_patience and step < args.opsd_steps:
                        early_stopped = True
                        print(
                            f"[{args.version_tag}] Converged: stopping Phase 2 early at step {step}/{args.opsd_steps}.",
                            flush=True,
                        )
            elif do_fast:
                evaluate_pure_ar("canon_set_opsd", step, full=False, check_pass8=False, full_mbr=False)

            if step == 1 or step % 5 == 0 or do_full or do_fast or early_stopped:
                if early_stopped:
                    run_state = "early_stopped"
                elif step == args.opsd_steps:
                    run_state = "completed"
                else:
                    run_state = "phase2_canon_set_opsd"
                atomic_write_json(
                    live_status_path,
                    {
                        "state": run_state,
                        "version_tag": args.version_tag,
                        "git_version": git_info["version"],
                        "git_sha": git_info["git_sha"],
                        "opsd_step": step,
                        "opsd_max_steps": args.opsd_steps,
                        "best_phase": best_phase_tag,
                        "best_val_jaccard": best_val_jaccard,
                        "best_val_f1": best_val_f1,
                        "last_step": s_rec,
                        "elapsed_min": round((time.time() - t_start) / 60.0, 2),
                        "eval_history": eval_history,
                    },
                )
            if early_stopped:
                break

        if not best_ckpt_dir.exists():
            best_ckpt_dir.mkdir(parents=True, exist_ok=True)
            peft_model.save_pretrained(str(best_ckpt_dir))
            tokenizer.save_pretrained(str(best_ckpt_dir))

        if not args.skip_final_audit:
            # Stage 1 Upper-Bound Audit on the BEST checkpoint (Greedy, Trie-Greedy, MBR@8, MBR@16, Pass@8, Pass@16)
            print(
                f"[{args.version_tag}] Running {val_eval_tag} Stage 1 Upper-Bound Audit on BEST ckpt ({best_phase_tag})...",
                flush=True,
            )
            lid_b = 99999
            lpath_b = str(best_ckpt_dir)

            texts_b_raw, _ = vllm_client.generate(
                val_full_prompts, lora_id=lid_b, lora_path=lpath_b, temperature=0.0, max_tokens=1536, enforce_drug_trie=False
            )
            texts_b_trie, _ = vllm_client.generate(
                val_full_prompts, lora_id=lid_b, lora_path=lpath_b, temperature=0.0, max_tokens=1536, enforce_drug_trie=True
            )
            grp16 = vllm_client.generate(
                val_full_prompts,
                lora_id=lid_b,
                lora_path=lpath_b,
                temperature=0.75,
                top_p=0.95,
                n=16,
                max_tokens=1280,
                seed=args.seed,
                enforce_drug_trie=True,
            )
            mbr8_texts = [select_trajectory_mbr(g[:8], vocab=vocab)["selected_text"] for g in grp16]
            mbr16_texts = [select_trajectory_mbr(g, vocab=vocab)["selected_text"] for g in grp16]

            b8, bs8, b16, bs16 = 0.0, 0.0, 0.0, 0.0
            for g, gm in zip(grp16, val_full_golds):
                sc8 = score_group_rollouts(g[:8], gm, vocab, ddi_matrix_eval_only, pass8_cfg)
                js8, ds8 = sc8["jaccards"], sc8["ddis"]
                b8 += max(js8)
                sjs8 = [j for j, d in zip(js8, ds8) if d <= 0.10]
                bs8 += max(sjs8) if sjs8 else max(js8)

                sc16 = score_group_rollouts(g, gm, vocab, ddi_matrix_eval_only, pass8_cfg)
                js16, ds16 = sc16["jaccards"], sc16["ddis"]
                b16 += max(js16)
                sjs16 = [j for j, d in zip(js16, ds16) if d <= 0.10]
                bs16 += max(sjs16) if sjs16 else max(js16)

            ceiling_report = {
                "version_tag": args.version_tag,
                "best_phase": best_phase_tag,
                "val790_raw_greedy": aggregate_generation_metrics(texts_b_raw, val_full_golds, vocab, ddi_matrix_eval_only),
                "val790_trie_greedy": aggregate_generation_metrics(texts_b_trie, val_full_golds, vocab, ddi_matrix_eval_only),
                "val790_mbr8": aggregate_generation_metrics(mbr8_texts, val_full_golds, vocab, ddi_matrix_eval_only),
                "val790_mbr16": aggregate_generation_metrics(mbr16_texts, val_full_golds, vocab, ddi_matrix_eval_only),
                "val790_oracle_pass_at_8": round(b8 / len(val_full_golds), 4),
                "val790_oracle_safe_pass_at_8": round(bs8 / len(val_full_golds), 4),
                "val790_oracle_pass_at_16": round(b16 / len(val_full_golds), 4),
                "val790_oracle_safe_pass_at_16": round(bs16 / len(val_full_golds), 4),
            }
            atomic_write_json(run_dir / "stage1_ceiling_report.json", ceiling_report)
            print(
                f"[{args.version_tag}] STAGE 1 CEILING AUDIT ({best_phase_tag}):\n"
                f"  Raw-Greedy : J={ceiling_report['val790_raw_greedy']['jaccard']*100:.2f}% F1={ceiling_report['val790_raw_greedy']['f1']*100:.2f}% DDI={ceiling_report['val790_raw_greedy']['ddi_rate']*100:.2f}%\n"
                f"  Trie-Greedy: J={ceiling_report['val790_trie_greedy']['jaccard']*100:.2f}% F1={ceiling_report['val790_trie_greedy']['f1']*100:.2f}% DDI={ceiling_report['val790_trie_greedy']['ddi_rate']*100:.2f}%\n"
                f"  MBR@8      : J={ceiling_report['val790_mbr8']['jaccard']*100:.2f}% F1={ceiling_report['val790_mbr8']['f1']*100:.2f}% DDI={ceiling_report['val790_mbr8']['ddi_rate']*100:.2f}%\n"
                f"  MBR@16     : J={ceiling_report['val790_mbr16']['jaccard']*100:.2f}% F1={ceiling_report['val790_mbr16']['f1']*100:.2f}% DDI={ceiling_report['val790_mbr16']['ddi_rate']*100:.2f}%\n"
                f"  Oracle Upper Bounds: Pass@8={ceiling_report['val790_oracle_pass_at_8']*100:.2f}% (Safe={ceiling_report['val790_oracle_safe_pass_at_8']*100:.2f}%) | "
                f"Pass@16={ceiling_report['val790_oracle_pass_at_16']*100:.2f}% (Safe={ceiling_report['val790_oracle_safe_pass_at_16']*100:.2f}%)",
                flush=True,
            )


        async_test_eval.shutdown(wait_pending=True, timeout_sec=3600.0)
        print(f"[{args.version_tag}] Done in {(time.time()-t_start)/60.0:.2f}m.", flush=True)
    finally:
        shutil.rmtree(shm_dir, ignore_errors=True)
        try:
            os.killpg(os.getpgid(vllm_proc.pid), signal.SIGTERM)
        except Exception:
            vllm_proc.terminate()


if __name__ == "__main__":
    main()
