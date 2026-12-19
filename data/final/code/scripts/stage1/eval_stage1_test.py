#!/usr/bin/env python3
"""Standalone Stage 1 test-789 evaluation matching the exact val-790 Ceiling Audit protocol."""

from __future__ import annotations

import argparse
import json
import os
import pickle
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Sequence

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from transformers import AutoTokenizer

from src.data.prompt_builder import build_student_messages, render_chat_prompt
from src.eval.metrics import aggregate_generation_metrics
from src.format.parser import MedVocab
from src.format.vllm_trie_logits import select_trajectory_mbr
from src.stage2.rapo_reward import RAPORewardConfig, score_group_rollouts


def wait_ready(server_url: str, timeout_sec: float = 240.0) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout_sec:
        try:
            with urllib.request.urlopen(f"{server_url}/health", timeout=3.0) as resp:
                if resp.status == 200:
                    return
        except Exception:
            pass
        time.sleep(1.5)
    raise TimeoutError(f"vLLM server at {server_url} not ready after {timeout_sec}s")


def vllm_generate(
    server_url: str,
    prompts: Sequence[str],
    lora_id: int,
    lora_path: str,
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
    all_group_texts: list[list[str]] = []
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
            f"{server_url}/generate",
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
    return all_group_texts if n > 1 else all_texts


def write_jsonl(path: Path, texts: Sequence[str], golds: Sequence[list[str]]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for i, (t, g) in enumerate(zip(texts, golds)):
            f.write(json.dumps({"idx": i, "generation": t, "gold": g}, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--version-tag", type=str, required=True)
    parser.add_argument("--ckpt-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--project-root", type=Path, default=Path("/home/qluai/RORES-MR2_wc"))
    parser.add_argument("--split", type=str, default="test", choices=["test", "val"])
    parser.add_argument("--gpu", type=str, default="0")
    parser.add_argument("--vllm-port", type=int, default=29595)
    parser.add_argument("--seed", type=int, default=44)
    args = parser.parse_args()

    t0 = time.time()
    root = args.project_root.resolve()
    ckpt_dir = args.ckpt_dir.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    assert (ckpt_dir / "adapter_config.json").exists(), f"Missing adapter in {ckpt_dir}"

    meta_dir = root / "data/mimic4/mimic4"
    data_file = root / f"data/mimic4/can0.2_ddi10/sft_training_data_{args.split}.jsonl"
    llama3_path = root / "models/Llama-3.2-3B-Instruct"

    with open(data_file, "r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    vocab = MedVocab.from_files(meta_dir / "meds.txt", meta_dir / "med_name2idx.json")
    with open(meta_dir / "ddi_A_final.pkl", "rb") as f:
        ddi_matrix = pickle.load(f)
    tokenizer = AutoTokenizer.from_pretrained(str(llama3_path))

    prompts = [
        render_chat_prompt(
            tokenizer,
            build_student_messages(r, include_rag_soft_ref=False, structured_reconcile=True),
        )
        for r in records
    ]
    golds = [r["target"] for r in records]
    split_tag = f"{args.split}{len(records)}"
    print(f"[{args.version_tag}] Loaded {len(records)} {split_tag} samples. Starting vLLM on GPU {args.gpu}...", flush=True)

    server_url = f"http://127.0.0.1:{args.vllm_port}"
    vllm_log = out_dir / f"vllm_{split_tag}.log"
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    env["RORES_PROJECT_ROOT"] = str(root)
    log_fp = open(vllm_log, "w", encoding="utf-8")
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
        env=env,
        stdout=log_fp,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )

    try:
        wait_ready(server_url)
        print(f"[{args.version_tag}] vLLM READY in {time.time()-t0:.1f}s! Evaluating {split_tag}...", flush=True)

        t1 = time.time()
        raw_texts = vllm_generate(
            server_url, prompts, lora_id=88888, lora_path=str(ckpt_dir),
            temperature=0.0, max_tokens=1536, enforce_drug_trie=False
        )
        m_raw = aggregate_generation_metrics(raw_texts, golds, vocab, ddi_matrix)
        print(
            f"[{args.version_tag}][{split_tag}] Raw-Greedy  ({time.time()-t1:.1f}s): "
            f"J={m_raw['jaccard']*100:.2f}% F1={m_raw['f1']*100:.2f}% "
            f"P={m_raw['precision']*100:.2f}% R={m_raw['recall']*100:.2f}% "
            f"Meds={m_raw['avg_pred_meds']:.2f}/{m_raw['avg_gold_meds']:.2f} "
            f"DDI={m_raw['ddi_rate']*100:.2f}% Parse={m_raw['format_parse_rate']*100:.2f}% "
            f"OOV={m_raw['oov_rate_slot_exact']*100:.2f}%",
            flush=True,
        )

        t2 = time.time()
        trie_texts = vllm_generate(
            server_url, prompts, lora_id=88888, lora_path=str(ckpt_dir),
            temperature=0.0, max_tokens=1536, enforce_drug_trie=True
        )
        m_trie = aggregate_generation_metrics(trie_texts, golds, vocab, ddi_matrix)
        print(
            f"[{args.version_tag}][{split_tag}] Trie-Greedy ({time.time()-t2:.1f}s): "
            f"J={m_trie['jaccard']*100:.2f}% F1={m_trie['f1']*100:.2f}% "
            f"P={m_trie['precision']*100:.2f}% R={m_trie['recall']*100:.2f}% "
            f"Meds={m_trie['avg_pred_meds']:.2f}/{m_trie['avg_gold_meds']:.2f} "
            f"DDI={m_trie['ddi_rate']*100:.2f}% Parse={m_trie['format_parse_rate']*100:.2f}% "
            f"OOV={m_trie['oov_rate_slot_exact']*100:.2f}%",
            flush=True,
        )

        t3 = time.time()
        grp16 = vllm_generate(
            server_url, prompts, lora_id=88888, lora_path=str(ckpt_dir),
            temperature=0.75, top_p=0.95, n=16, max_tokens=1280, seed=args.seed, enforce_drug_trie=True
        )
        mbr8_texts = [select_trajectory_mbr(g[:8], vocab=vocab)["selected_text"] for g in grp16]
        mbr16_texts = [select_trajectory_mbr(g, vocab=vocab)["selected_text"] for g in grp16]
        m_mbr8 = aggregate_generation_metrics(mbr8_texts, golds, vocab, ddi_matrix)
        m_mbr16 = aggregate_generation_metrics(mbr16_texts, golds, vocab, ddi_matrix)

        pass_cfg = RAPORewardConfig(mode="rapo_core")
        b8 = bs8 = b16 = bs16 = 0.0
        for g, gm in zip(grp16, golds):
            sc8 = score_group_rollouts(g[:8], gm, vocab, ddi_matrix, pass_cfg)
            js8, ds8 = sc8["jaccards"], sc8["ddis"]
            b8 += max(js8)
            sjs8 = [j for j, d in zip(js8, ds8) if d <= 0.10]
            bs8 += max(sjs8) if sjs8 else max(js8)

            sc16 = score_group_rollouts(g, gm, vocab, ddi_matrix, pass_cfg)
            js16, ds16 = sc16["jaccards"], sc16["ddis"]
            b16 += max(js16)
            sjs16 = [j for j, d in zip(js16, ds16) if d <= 0.10]
            bs16 += max(sjs16) if sjs16 else max(js16)

        p8 = round(b8 / len(golds), 4)
        sp8 = round(bs8 / len(golds), 4)
        p16 = round(b16 / len(golds), 4)
        sp16 = round(bs16 / len(golds), 4)

        report = {
            "version_tag": args.version_tag,
            "ckpt_dir": str(ckpt_dir),
            "split": split_tag,
            "seed": args.seed,
            f"{split_tag}_raw_greedy": m_raw,
            f"{split_tag}_trie_greedy": m_trie,
            f"{split_tag}_mbr8": m_mbr8,
            f"{split_tag}_mbr16": m_mbr16,
            f"{split_tag}_oracle_pass_at_8": p8,
            f"{split_tag}_oracle_safe_pass_at_8": sp8,
            f"{split_tag}_oracle_pass_at_16": p16,
            f"{split_tag}_oracle_safe_pass_at_16": sp16,
            "elapsed_min": round((time.time() - t0) / 60.0, 2),
        }
        (out_dir / f"{split_tag}_ceiling_report.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        write_jsonl(out_dir / f"{split_tag}_generations_raw.jsonl", raw_texts, golds)
        write_jsonl(out_dir / f"{split_tag}_generations_trie.jsonl", trie_texts, golds)
        write_jsonl(out_dir / f"{split_tag}_generations_mbr8.jsonl", mbr8_texts, golds)
        write_jsonl(out_dir / f"{split_tag}_generations_mbr16.jsonl", mbr16_texts, golds)

        print(f"[{args.version_tag}][{split_tag}] K=16+MBR ({time.time()-t3:.1f}s):", flush=True)
        print(
            f"  MBR@8      : J={m_mbr8['jaccard']*100:.2f}% F1={m_mbr8['f1']*100:.2f}% "
            f"P={m_mbr8['precision']*100:.2f}% R={m_mbr8['recall']*100:.2f}% "
            f"Meds={m_mbr8['avg_pred_meds']:.2f} DDI={m_mbr8['ddi_rate']*100:.2f}%",
            flush=True,
        )
        print(
            f"  MBR@16     : J={m_mbr16['jaccard']*100:.2f}% F1={m_mbr16['f1']*100:.2f}% "
            f"P={m_mbr16['precision']*100:.2f}% R={m_mbr16['recall']*100:.2f}% "
            f"Meds={m_mbr16['avg_pred_meds']:.2f} DDI={m_mbr16['ddi_rate']*100:.2f}%",
            flush=True,
        )
        print(
            f"  Oracle     : Pass@8={p8*100:.2f}% (Safe={sp8*100:.2f}%) | "
            f"Pass@16={p16*100:.2f}% (Safe={sp16*100:.2f}%)",
            flush=True,
        )
        print(f"[{args.version_tag}] DONE in {(time.time()-t0)/60.0:.2f}m.", flush=True)
    finally:
        try:
            os.killpg(os.getpgid(vllm_proc.pid), signal.SIGTERM)
        except Exception:
            vllm_proc.terminate()
        log_fp.close()


if __name__ == "__main__":
    main()
