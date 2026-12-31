#!/usr/bin/env python3
"""Greedy reasoning and duplicate-free Trie-Greedy inference for RES-MR++.

Example from the project root:
    python scripts/infer.py --checkpoint runs/stage2/slot-0.25/best_ckpt \
        --limit 1 --output predictions.jsonl

Use --output-dir DIR in place of --output FILE for one Trie-Greedy pass and
Jaccard, F1, DDI and F_AS evaluation. Set --seed N to choose the seed (default 42).
Input: MIMIC-format JSONL or one JSON object. Only structured student fields are used.
Output: one JSON object per visit. Check valid before consuming medications.
GPU uses the same local vLLM engine as Stage 2, without opening an HTTP port.
CPU uses Transformers with the same tokenizer and incremental trie constraints.
"""
from __future__ import annotations

import argparse
import hashlib
import random
import subprocess
import json
import os
import sys
from itertools import islice
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.prompt_builder import build_student_messages, render_chat_prompt
from src.format.parser import MedVocab, parse_generation

TEST = ROOT / "data/mimic3/can0.2_ddi10/sft_training_data_test.jsonl"
META = ROOT / "data/mimic3/meta"
FIELDS = ("curr_demographics", "curr_diagnosis", "curr_procedures", "curr_note",
          "history_drugs", "history_text")
STOP_IDS = [128001, 128008, 128009]  # Llama 3 end-of-text, end-of-message, end-of-turn


def read_visits(path):
    with path.open(encoding="utf-8-sig") as stream:
        if path.suffix.lower() == ".json":
            obj = json.load(stream)
            records = obj if isinstance(obj, list) else [obj]
        else:
            records = (json.loads(line) for line in stream if line.strip())
        for index, rec in enumerate(records):
            if not isinstance(rec, dict) or not any(rec.get(k) for k in FIELDS):
                raise ValueError(f"Visit {index} has no supported patient context. Expected {FIELDS}")
            yield index, rec


def student_prompt(tokenizer, rec, structured):
    # Do not pass targets, reference rationales or reward-side features to the model.
    context = {name: rec.get(name) for name in FIELDS}
    messages = build_student_messages(context, include_rag_soft_ref=False,
                                      structured_reconcile=structured)
    return render_chat_prompt(tokenizer, messages)


def result(index, rec, text, vocab):
    parsed = parse_generation(text, vocab=vocab)
    error = None
    if not parsed.format_ok:
        error = "invalid_or_incomplete_trajectory"
    elif not parsed.raw_items or any(not s.strip() for s in parsed.answer_text.split(";")):
        error = "empty_medication_slot"
    elif parsed.exact_oov_items:
        error = "unknown_medication"
    elif parsed.exact_duplicate_count:
        error = "duplicate_medication"
    return {
        "index": index, "subject_id": rec.get("subject_id"), "hadm_id": rec.get("hadm_id"),
        "valid": error is None, "error": error, "generation": text,
        "rationale": parsed.think_text,
        "medications": parsed.exact_valid_seq if error is None else None,
    }


def gpu_backend(args, model_path, rank):
    from scripts.vllm_lora_server import VLLMEngineHolder

    holder = VLLMEngineHolder(
        model_path=str(model_path), max_model_len=args.max_model_len,
        max_lora_rank=max(64, rank), gpu_memory_utilization=args.gpu_memory_utilization,
        max_num_batched_tokens=args.max_model_len, max_num_seqs=args.batch_size,
    )

    def generate(prompts, seed):
        response = holder.generate({
            "prompts": prompts, "lora_id": 1, "lora_path": str(args.checkpoint),
            "n": 1, "temperature": 0.0, "top_p": 1.0, "seed": seed,
            "max_tokens": args.max_new_tokens, "stop_token_ids": STOP_IDS,
            "enforce_drug_trie": True,
        })
        return response["texts"]

    return holder.tokenizer, generate


def cpu_backend(args, model_path, vocab):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
    from src.format.drug_trie import DrugTrieIndex
    from src.format.vllm_trie_logits import DrugTrieRequestConstraint, apply_allowed_token_mask

    tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    trie = DrugTrieIndex(vocab.meds_list, tokenizer)
    eot = tokenizer.convert_tokens_to_ids("<|eot_id|>")
    base = AutoModelForCausalLM.from_pretrained(
        str(model_path), local_files_only=True, dtype=torch.float32, attn_implementation="sdpa"
    )
    model = PeftModel.from_pretrained(base, str(args.checkpoint), is_trainable=False)
    model = model.merge_and_unload().eval()
    config = GenerationConfig(
        max_new_tokens=args.max_new_tokens, do_sample=False, num_beams=1, temperature=1.0, top_p=1.0,
        use_cache=True, eos_token_id=STOP_IDS, pad_token_id=tokenizer.pad_token_id,
    )

    @torch.inference_mode()
    def generate(prompts, seed):
        inputs = tokenizer(prompts, add_special_tokens=False, padding=True, return_tensors="pt")
        width = inputs.input_ids.shape[1]
        states = [DrugTrieRequestConstraint(trie, eot_token_id=eot) for _ in prompts]

        def mask(input_ids, scores):
            for k, state in enumerate(states):
                # Only generated tokens affect the trie, never examples in the prompt.
                allowed = state.get_allowed_token_ids(input_ids[k, width:].tolist())
                if allowed is not None:
                    apply_allowed_token_mask(scores[k], allowed)
            return scores

        output = model.generate(**inputs, generation_config=config, logits_processor=[mask])
        texts = []
        for row in output[:, width:].tolist():
            stop = next((i for i, token in enumerate(row) if token in STOP_IDS), len(row))
            texts.append(tokenizer.decode(row[:stop], skip_special_tokens=False,
                                          clean_up_tokenization_spaces=False))
        return texts

    return tokenizer, generate


def main():
    parser = argparse.ArgumentParser(description="RES-MR++ greedy rationale + constrained prescription")
    parser.add_argument("--checkpoint", "--ckpt", type=Path, required=True,
                        help="LoRA checkpoint with explicit reasoning, e.g. a Stage 2 best_ckpt")
    parser.add_argument("--input", type=Path, default=TEST, help="JSONL or JSON, default MIMIC-III test")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path, help="Single-pass prediction JSONL (no references required)")
    mode.add_argument("--output-dir", type=Path, help="One seeded pass and four metrics on labeled data")
    parser.add_argument("--seed", type=int, default=42, help="Seed for this run (default 42)")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--limit", type=int, help="Number of visits, default all")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.72)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=1536)
    parser.add_argument("--max-model-len", type=int, default=5120)
    parser.add_argument("--structured-reconcile", action=argparse.BooleanOptionalAction,
                        default=None, help="Defaults to the training run's setting when available")
    args = parser.parse_args()
    if args.offset < 0 or (args.limit is not None and args.limit <= 0) or args.batch_size <= 0:
        parser.error("Use a nonnegative offset and positive limit and batch size.")
    if not 0 < args.max_new_tokens < args.max_model_len or not 0 < args.gpu_memory_utilization <= 1:
        parser.error("Check max-new-tokens, max-model-len and gpu-memory-utilization.")
    if not 0 <= args.seed < 2**31:
        parser.error("--seed must be an integer from 0 to 2147483647.")
    if args.output_dir and args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error("Choose a fresh --output-dir for this run.")
    if args.output and args.output.exists():
        parser.error(f"Output exists. Choose a new path: {args.output}")
    args.checkpoint = args.checkpoint.resolve()
    ckpt = args.checkpoint
    if (ckpt / "answer_only.json").exists():
        parser.error("This inference method requires an explicit-reasoning checkpoint.")
    if not (ckpt / "adapter_config.json").is_file() or not any(
            (ckpt / name).is_file() for name in ("adapter_model.safetensors", "adapter_model.bin")):
        parser.error(f"Missing LoRA configuration or weights in {ckpt}")
    adapter = json.loads((ckpt / "adapter_config.json").read_text())
    model_path = ROOT / "models/Llama-3.2-3B-Instruct"
    if Path(adapter["base_model_name_or_path"]).name != model_path.name:
        parser.error(f"Expected a LoRA adapter for {model_path.name}")
    structured = args.structured_reconcile
    if structured is None:
        run_config = ckpt.parent / "config.json"
        structured = (json.loads(run_config.read_text()).get("structured_reconcile", False)
                      if run_config.is_file() else False)

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu) if args.device == "cuda" else ""
    os.environ["RORES_PROJECT_ROOT"] = str(ROOT)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("VLLM_USE_V2_MODEL_RUNNER", "0")
    vocab = MedVocab.from_files(META / "meds.txt", META / "med_name2idx.json")
    stop = None if args.limit is None else args.offset + args.limit
    visits = list(islice(read_visits(args.input), args.offset, stop))
    if not visits:
        parser.error("No visits in the selected input range.")
    if args.output_dir:
        for idx, rec in visits:
            if not isinstance(rec.get("target"), list):
                parser.error(f"Visit {idx}: evaluation requires a reference medication list in target.")
    import numpy as np
    import torch
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    print(f"One Trie-Greedy run, seed={args.seed}.", flush=True)
    print(f"Loading {model_path.name} and {ckpt}, device={args.device}, "
          f"structured_reconcile={structured}, vocabulary={len(vocab)}", file=sys.stderr)
    if args.device == "cuda":
        tokenizer, generate = gpu_backend(args, model_path, int(adapter["r"]))
    else:
        tokenizer, generate = cpu_backend(args, model_path, vocab)
    if args.output_dir:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        manifest = {
            "input": str(args.input.resolve()), "input_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
            "count": len(visits), "offset": args.offset, "checkpoint": str(ckpt), "seed": args.seed,
            "model": str(model_path), "device": args.device, "decoding": "trie_greedy",
            "temperature": 0.0, "structured_reconcile": structured, "batch_size": args.batch_size,
            "max_model_len": args.max_model_len, "max_new_tokens": args.max_new_tokens,
            "safety": "1-DDI",
        }
        with (args.output_dir / "experiment.json").open("x", encoding="utf-8") as fp:
            json.dump(manifest, fp, indent=2)
    prompts = []
    for index, rec in visits:
        prompt = student_prompt(tokenizer, rec, structured)
        size = len(tokenizer.encode(prompt, add_special_tokens=False))
        if size + args.max_new_tokens > args.max_model_len:
            raise ValueError(f"Visit {index} needs --max-model-len >= {size + args.max_new_tokens}")
        prompts.append(prompt)
    path = args.output if args.output else args.output_dir / f"seed_{args.seed}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    invalid = total = 0
    with path.open("x", encoding="utf-8") as out:
        for start in range(0, len(visits), args.batch_size):
            block = slice(start, start + args.batch_size)
            texts = generate(prompts[block], args.seed)
            for (index, rec), text in zip(visits[block], texts, strict=True):
                row = result(index, rec, text, vocab)
                row["seed"] = args.seed
                invalid += int(not row["valid"])
                total += 1
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
            print(f"{path.name} {total}/{len(visits)}, invalid={invalid}", file=sys.stderr, flush=True)
    if args.output_dir:
        subprocess.run([
            sys.executable, "-B", str(Path(__file__).with_name("evaluate_predictions.py")),
            "--output-dir", str(args.output_dir),
        ], check=True)


if __name__ == "__main__":
    main()
