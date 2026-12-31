#!/usr/bin/env python3
"""Lightweight 150-step Stage 1 Self-Teacher Format & Vocab Warmup (`s1-warmup`).

Follows Stage 1 Design Doc §5 Gate 1:
- Uses ONLY `Llama-3.2-3B-Instruct` privileged self-teacher on a small seeded slice
  (`320` records) of `train` (`sft_training_data_train.jsonl`) — zero external teacher,
  zero legacy 15-step XML `output`, zero `val`/`test` data in training!
- Reuses cached `warmup_samples.jsonl` if already generated.
- Keeps the original training algorithm and all training argument defaults unchanged.
- Evaluates a fixed seeded subset of 100 validation samples using student-only greedy
  generation every `--eval-every` updates and at the final update; step 0 is skipped.
  Validation never backpropagates;
  model training mode and Python/PyTorch RNG states are restored afterwards.
- Saves only `best_adapter/` on higher validation Jaccard (F1 breaks exact ties),
  overwriting the previous best; no separate final checkpoint is saved.
  The saved weights have completed `best_step` optimizer updates.
- Writes `loss_history.csv`, `loss_curve.svg`, `best_metrics.json`, and
  `val_history.csv/json`. The loss curve still shows training loss.
  Plotting uses matplotlib when available, otherwise a dependency-free SVG.
- Prints the resolved output directory and stage/batch progress immediately;
  `warmup_progress.json` is updated from startup, before validation finishes.
- Uses `gradient_checkpointing(use_reentrant=False)` + `logits_to_keep` so peak VRAM
  stays < 9 GB / 32 GB on `2 x RTX 5090`.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import sys
import time
from datetime import timedelta
from pathlib import Path
from typing import Any, Sequence

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0,1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

VALIDATION_SAMPLE_LIMIT = 100

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.distributed as dist
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from torch.nn.parallel import DistributedDataParallel as DDP
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.data.prompt_builder import (
    build_student_messages,
    build_teacher_messages,
    render_chat_prompt,
)
from src.eval.metrics import aggregate_generation_metrics
from src.format.parser import MedVocab, check_privileged_leakage, parse_generation
from src.opsd.set_projection import static_lex_permutation


def write_progress(path: Path, stage: str, **details: Any) -> None:
    """Publish the current stage atomically; only the main rank writes this file."""
    payload = {
        "stage": stage,
        "updated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "pid": os.getpid(),
        **details,
    }
    temp_path = path.with_suffix(".json.tmp")
    temp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temp_path.replace(path)


class _NullContext:
    def __enter__(self) -> None:
        return None

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        return None


def cap_prompt_tokens(p_ids: list[int], max_prompt_tokens: int = 3072) -> list[int]:
    if len(p_ids) <= max_prompt_tokens:
        return p_ids
    keep_head = 256
    keep_tail = max_prompt_tokens - keep_head
    return p_ids[:keep_head] + p_ids[-keep_tail:]


def get_llama3_stop_ids(tokenizer: Any) -> list[int]:
    stop_ids: set[int] = set()
    if tokenizer.eos_token_id is not None:
        if isinstance(tokenizer.eos_token_id, list):
            stop_ids.update(int(x) for x in tokenizer.eos_token_id)
        else:
            stop_ids.add(int(tokenizer.eos_token_id))
    for tok_str in ("<|eot_id|>", "<|end_of_text|>", "<|eom_id|>"):
        tid = tokenizer.convert_tokens_to_ids(tok_str)
        if isinstance(tid, int) and tid >= 0 and tid != tokenizer.unk_token_id:
            stop_ids.add(tid)
    return sorted(stop_ids)


def setup_tokenizer(model_path: Path) -> Any:
    tok = AutoTokenizer.from_pretrained(str(model_path))
    tok.padding_side = "left"
    ft_pad = tok.convert_tokens_to_ids("<|finetune_right_pad_id|>")
    if isinstance(ft_pad, int) and ft_pad >= 0 and ft_pad != tok.unk_token_id:
        tok.pad_token_id = ft_pad
    elif tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    return tok


@torch.no_grad()
def generate_privileged_targets(
    model: Any,
    tokenizer: Any,
    records: Sequence[dict[str, Any]],
    vocab: MedVocab,
    device: torch.device,
    batch_size: int = 20,
    max_new_tokens: int = 640,
) -> list[dict[str, Any]]:
    stop_ids = get_llama3_stop_ids(tokenizer)
    stop_set = set(stop_ids)
    pad_id = int(tokenizer.pad_token_id)
    eot_id = tokenizer.convert_tokens_to_ids("<|eot_id|>")
    if not isinstance(eot_id, int) or eot_id < 0:
        eot_id = int(stop_ids[0])

    prompts = [
        render_chat_prompt(
            tokenizer,
            build_teacher_messages(r, static_lex_permutation(r["target"]), include_rag_soft_ref=False),
        )
        for r in records
    ]

    valid_pairs: list[dict[str, Any]] = []
    for s in range(0, len(records), batch_size):
        b_recs = records[s : s + batch_size]
        b_prompts = prompts[s : s + batch_size]
        enc = tokenizer(b_prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        in_len = enc["input_ids"].shape[1]
        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=pad_id,
            eos_token_id=stop_ids,
            use_cache=True,
        )
        for rec, row in zip(b_recs, out[:, in_len:]):
            clean_ids: list[int] = []
            for tid in row.tolist():
                t_int = int(tid)
                if t_int == pad_id or t_int in stop_set:
                    break
                clean_ids.append(t_int)
            text = tokenizer.decode(clean_ids, skip_special_tokens=False)
            parsed = parse_generation(text, vocab=vocab)
            gold_lex = static_lex_permutation(rec["target"])
            if (
                parsed.format_ok
                and parsed.exact_valid_seq == gold_lex
                and not check_privileged_leakage(parsed.think_text)
            ):
                stu_prompt = render_chat_prompt(
                    tokenizer, build_student_messages(rec, include_rag_soft_ref=False)
                )
                valid_pairs.append(
                    {
                        "subject_id": rec["subject_id"],
                        "hadm_id": rec["hadm_id"],
                        "student_prompt": stu_prompt,
                        "target_response": text.strip(),
                        "resp_ids_with_eos": clean_ids + [eot_id],
                    }
                )
    return valid_pairs


def evaluate_validation(
    model: Any,
    tokenizer: Any,
    examples: Sequence[tuple[list[int], list[str]]],
    vocab: MedVocab,
    device: torch.device,
    batch_size: int,
    max_new_tokens: int,
    rank: int = 0,
    world_size: int = 1,
    progress_path: Path | None = None,
    step_num: int | None = None,
) -> dict[str, Any]:
    """Evaluate raw student generations, preserving training mode and RNG streams."""
    if not examples:
        raise ValueError("The validation split must contain at least one sample.")
    if batch_size < 1 or max_new_tokens < 1:
        raise ValueError("Validation batch size and max_new_tokens must be positive.")
    started = time.time()
    label = f"[s1-warmup][Val step {step_num}][rank {rank}]"

    def report(stage: str, message: str, *, emit: bool = True, **details: Any) -> None:
        if emit:
            print(f"{label} {message}", flush=True)
        if progress_path is not None and rank == 0:
            write_progress(
                progress_path, stage, step=step_num, rank=rank,
                global_samples=len(examples), **details,
            )

    was_training = model.training
    python_rng_state = random.getstate()
    cuda_devices = (
        [device.index if device.index is not None else torch.cuda.current_device()]
        if device.type == "cuda"
        else []
    )
    try:
        with torch.random.fork_rng(devices=cuda_devices), torch.no_grad():
            model.eval()
            stop_ids = get_llama3_stop_ids(tokenizer)
            stop_set = set(stop_ids)
            pad_id = int(tokenizer.pad_token_id)
            indices = list(range(rank, len(examples), world_size))
            local_results: list[tuple[int, str]] = []
            total_batches = (len(indices) + batch_size - 1) // batch_size
            report(
                "validation_started",
                f"START: {len(examples)} global samples, {len(indices)} on this rank; "
                f"batch_size={batch_size}, max_new_tokens={max_new_tokens}.",
                local_samples=len(indices), completed_samples=0, total_batches=total_batches,
            )
            for start in range(0, len(indices), batch_size):
                batch_indices = indices[start : start + batch_size]
                prompts = [examples[idx][0] for idx in batch_indices]
                prompt_width = max(len(ids) for ids in prompts)
                input_ids = torch.full(
                    (len(prompts), prompt_width), pad_id, dtype=torch.long, device=device
                )
                attention_mask = torch.zeros_like(input_ids)
                for row_idx, ids in enumerate(prompts):
                    input_ids[row_idx, -len(ids) :] = torch.tensor(
                        ids, dtype=torch.long, device=device
                    )
                    attention_mask[row_idx, -len(ids) :] = 1
                batch_num = start // batch_size + 1
                log_batch = batch_num == 1 or batch_num % 10 == 0 or batch_num == total_batches
                report(
                    "validation_generating",
                    f"Generating batch {batch_num}/{total_batches}; "
                    f"completed {len(local_results)}/{len(indices)} samples; "
                    f"prompt_width={prompt_width}.",
                    emit=log_batch, batch=batch_num, total_batches=total_batches,
                    completed_samples=len(local_results), local_samples=len(indices),
                    prompt_width=prompt_width,
                )
                # Use the unwrapped PEFT model: ranks can have unequal shard sizes,
                # so generation must not invoke DDP forward collectives.
                generated = model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    num_beams=1,
                    pad_token_id=pad_id,
                    eos_token_id=stop_ids,
                    use_cache=True,
                    synced_gpus=False,
                    return_dict_in_generate=False,
                    output_scores=False,
                )
                for idx, row in zip(batch_indices, generated[:, prompt_width:]):
                    clean_ids: list[int] = []
                    for tid in row.tolist():
                        if int(tid) == pad_id or int(tid) in stop_set:
                            break
                        clean_ids.append(int(tid))
                    text = tokenizer.decode(clean_ids, skip_special_tokens=False)
                    local_results.append((idx, text))
                elapsed = time.time() - started
                eta = elapsed * (len(indices) - len(local_results)) / max(1, len(local_results))
                report(
                    "validation_batch_completed",
                    f"Completed {len(local_results)}/{len(indices)} samples "
                    f"({batch_num}/{total_batches} batches); elapsed={elapsed / 60:.1f}m, "
                    f"ETA={eta / 60:.1f}m.",
                    emit=log_batch, batch=batch_num, total_batches=total_batches,
                    completed_samples=len(local_results), local_samples=len(indices),
                    elapsed_seconds=round(elapsed, 2), eta_seconds=round(eta, 2),
                )

            if world_size > 1:
                report(
                    "validation_waiting_for_ranks",
                    "Local generation complete; waiting for validation results from all ranks.",
                    completed_samples=len(local_results), local_samples=len(indices),
                )
                gathered: list[Any] = [None for _ in range(world_size)]
                dist.all_gather_object(gathered, local_results)
                results = [item for shard in gathered for item in shard]
            else:
                results = local_results
            results.sort(key=lambda item: item[0])
            if [idx for idx, _ in results] != list(range(len(examples))):
                raise RuntimeError("Validation results contain missing or repeated samples.")
            report(
                "validation_scoring",
                f"Generation complete; computing metrics for {len(results)} samples.",
                completed_samples=len(results),
            )
            metrics = aggregate_generation_metrics(
                [text for _, text in results],
                [gold for _, gold in examples],
                vocab=vocab,
                ddi_matrix=None,
            )
            metrics["eval_seconds"] = round(time.time() - started, 2)
            report(
                "validation_scored",
                f"Metrics ready: Jaccard={metrics['jaccard']:.4f}, F1={metrics['f1']:.4f}.",
                completed_samples=len(results), jaccard=metrics["jaccard"], f1=metrics["f1"],
            )
            return metrics
    finally:
        random.setstate(python_rng_state)
        model.train(was_training)


def save_loss_curve(
    history: Sequence[dict[str, Any]],
    path: Path,
    best_step: int,
    best_loss: float,
) -> None:
    """Plot recorded training losses without another forward pass or RNG changes."""
    points = [
        (int(row["step"]), float(row["train_loss"]))
        for row in history
        if math.isfinite(float(row["train_loss"]))
    ]
    try:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
    except ImportError:
        # Keep loss plotting available without adding a required dependency.
        _save_svg_loss_curve(points, path, best_step, best_loss)
        return

    fig = Figure(figsize=(9, 5), dpi=150)
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    if points:
        ax.plot(
            [step for step, _ in points],
            [loss for _, loss in points],
            color="#2563eb",
            linewidth=1.5,
            label="Global mean training-batch loss",
        )
    if best_step and math.isfinite(best_loss):
        ax.scatter([best_step], [best_loss], color="#dc2626", zorder=3)
        ax.annotate(
            f"Lowest train loss: {best_loss:.4f} at step {best_step}",
            xy=(best_step, best_loss),
            xytext=(8, 12),
            textcoords="offset points",
        )
    ax.set_title("Warmup training loss (before optimizer update)")
    ax.set_xlabel("Training step")
    ax.set_ylabel("Mean response cross-entropy")
    ax.grid(alpha=0.25)
    if points:
        ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(str(path), format="svg")
    fig.clear()


def _save_svg_loss_curve(
    points: Sequence[tuple[int, float]],
    path: Path,
    best_step: int,
    best_loss: float,
) -> None:
    """Render the same unsmoothed curve using only the standard library."""
    width, height = 900, 500
    left, right, top, bottom = 90, 860, 75, 425
    x_max = max(2, max((step for step, _ in points), default=2))
    y_min = min((loss for _, loss in points), default=0.0)
    y_max = max((loss for _, loss in points), default=1.0)
    margin = max((y_max - y_min) * 0.1, 0.01)
    y_min, y_max = y_min - margin, y_max + margin

    def x_pos(step: float) -> float:
        return left + (step - 1) / (x_max - 1) * (right - left)

    def y_pos(loss: float) -> float:
        return bottom - (loss - y_min) / (y_max - y_min) * (bottom - top)

    elements = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<g font-family="sans-serif" fill="#111827" font-size="13">',
        '<text x="450" y="30" text-anchor="middle" font-size="19">Warmup training loss</text>',
        '<text x="450" y="52" text-anchor="middle" fill="#4b5563">Global mean training-batch loss, before optimizer update</text>',
    ]
    for i in range(6):
        frac = i / 5
        tick_loss = y_min + frac * (y_max - y_min)
        y = y_pos(tick_loss)
        tick_step = 1 + frac * (x_max - 1)
        x = x_pos(tick_step)
        elements.extend([
            f'<line x1="{left}" y1="{y:.2f}" x2="{right}" y2="{y:.2f}" stroke="#e5e7eb"/>',
            f'<text x="{left - 10}" y="{y + 4:.2f}" text-anchor="end">{tick_loss:.3f}</text>',
            f'<text x="{x:.2f}" y="{bottom + 22}" text-anchor="middle">{tick_step:.0f}</text>',
        ])
    elements.extend([
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{bottom}" stroke="#374151"/>',
        f'<line x1="{left}" y1="{bottom}" x2="{right}" y2="{bottom}" stroke="#374151"/>',
        '<text x="475" y="480" text-anchor="middle">Training step</text>',
        '<text x="23" y="250" text-anchor="middle" transform="rotate(-90 23 250)">Mean response cross-entropy</text>',
    ])
    if points:
        coords = " ".join(f"{x_pos(step):.2f},{y_pos(loss):.2f}" for step, loss in points)
        elements.append(f'<polyline points="{coords}" fill="none" stroke="#2563eb" stroke-width="2"/>')
        if len(points) == 1:
            elements.append(f'<circle cx="{x_pos(points[0][0]):.2f}" cy="{y_pos(points[0][1]):.2f}" r="3" fill="#2563eb"/>')
    if best_step and math.isfinite(best_loss):
        elements.extend([
            f'<circle cx="{x_pos(best_step):.2f}" cy="{y_pos(best_loss):.2f}" r="4" fill="#dc2626"/>',
            f'<text x="{right}" y="{top - 8}" text-anchor="end" fill="#dc2626">Lowest train loss: {best_loss:.4f} at step {best_step}</text>',
        ])
    elements.append("</g></svg>")
    path.write_text("\n".join(elements), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1 401-step lightweight self-warmup")
    parser.add_argument("--project-root", type=Path, default=Path("/home/qluai/RORES-MR2_wc"))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/home/qluai/RORES-MR2_wc/runs/mimic-IV/s1-warmup_400steps"),
    )
    parser.add_argument("--num-train-candidates", type=int, default=600)
    parser.add_argument("--warmup-steps", type=int, default=400)
    parser.add_argument("--per-gpu-batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--eval-every", type=int, default=10,
        help="Evaluate the fixed 100-sample validation subset every N updates and at the final step; skip step 0.",
    )
    parser.add_argument(
        "--eval-batch-size", type=int, default=5,
        help="Per-process generation batch size for validation only.",
    )
    parser.add_argument(
        "--eval-max-new-tokens", type=int, default=1024,
        help="Maximum generated response length for validation only.",
    )
    args = parser.parse_args()
    if args.eval_every < 1 or args.eval_batch_size < 1 or args.eval_max_new_tokens < 1:
        parser.error("--eval-every, --eval-batch-size and --eval-max-new-tokens must be positive.")

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    is_ddp = world_size > 1
    progress_path = args.output_dir / "warmup_progress.json"
    if local_rank == 0:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        print(f"[s1-warmup] Output directory: {args.output_dir.resolve()}", flush=True)
        print(f"[s1-warmup] Live progress file: {progress_path.resolve()}", flush=True)
        write_progress(
            progress_path, "initializing", world_size=world_size,
            output_dir=str(args.output_dir.resolve()),
        )
    if is_ddp:
        print(
            f"[s1-warmup][rank {local_rank}] Initializing distributed process group "
            f"(world_size={world_size})...",
            flush=True,
        )
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl", timeout=timedelta(minutes=30))
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    is_main = local_rank == 0

    def log_stage(stage: str, message: str, **details: Any) -> None:
        print(f"[s1-warmup][rank {local_rank}] {message}", flush=True)
        if is_main:
            write_progress(progress_path, stage, rank=local_rank, **details)

    best_adapter_dir = args.output_dir / "best_adapter"
    best_metrics_path = args.output_dir / "best_metrics.json"
    loss_history_path = args.output_dir / "loss_history.csv"
    loss_curve_path = args.output_dir / "loss_curve.svg"
    val_history_path = args.output_dir / "val_history.csv"
    val_history_json_path = args.output_dir / "val_history.json"
    done_flag = args.output_dir / "WARMUP_DONE.json"
    cached_samples_path = args.output_dir / "warmup_samples.jsonl"

    previous_selection = {}
    if best_metrics_path.exists():
        try:
            previous_selection = json.loads(best_metrics_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
    if (
        done_flag.exists()
        and (best_adapter_dir / "adapter_config.json").exists()
        and best_metrics_path.exists()
        and loss_history_path.exists()
        and loss_curve_path.exists()
        and val_history_path.exists()
        and val_history_json_path.exists()
        and previous_selection.get("selection_metric") == "validation_jaccard"
        and (previous_selection.get("best_step") or 0) > 0
        and previous_selection.get("validation_sample_limit") == VALIDATION_SAMPLE_LIMIT
        and previous_selection.get("validation_seed") == args.seed
        and not args.force
    ):
        log_stage(
            "completed_skipped",
            f"Existing completed warmup found at {best_adapter_dir.resolve()}; skipping.",
        )
        if is_ddp:
            dist.destroy_process_group()
        return

    t0 = time.time()
    torch.manual_seed(args.seed + local_rank)
    random.seed(args.seed + local_rank)

    root = args.project_root.resolve()
    model_path = "/home/qluai/RORES-MR2_wc/models/Llama-3.2-3B-Instruct"
    train_path = root / "data/mimic4/can0.2_ddi10/sft_training_data_train.jsonl"
    val_path = "/home/qluai/RORES-MR2_wc/data/mimic4/can0.2_ddi10/sft_training_data_val.jsonl"
    log_stage("loading_validation_data", f"Loading validation data: {val_path}")
    with open(val_path, "r", encoding="utf-8") as f:
        val_records = [json.loads(line) for line in f if line.strip()]
    if not val_records:
        raise ValueError(f"Validation split is empty: {val_path}")
    validation_total_samples = len(val_records)
    validation_indices = sorted(
        random.Random(args.seed).sample(
            range(validation_total_samples),
            min(VALIDATION_SAMPLE_LIMIT, validation_total_samples),
        )
    )
    val_records = [val_records[idx] for idx in validation_indices]
    log_stage(
        "validation_subset_ready",
        f"Selected {len(val_records)}/{validation_total_samples} validation samples "
        f"with seed={args.seed}; the same subset is used at every evaluation.",
        num_validation_samples=len(val_records), validation_seed=args.seed,
    )
    meta_dir = root / "data/mimic3/meta"

    if is_main:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        print(f"[s1-warmup] Starting 150-step lightweight self-warmup on {world_size} GPUs ...", flush=True)
    if is_ddp:
        dist.barrier()

    vocab = MedVocab.from_files(meta_dir / "meds.txt", meta_dir / "med_name2idx.json")
    tokenizer = setup_tokenizer(model_path)

    log_stage("loading_model", f"Loading base model: {model_path}")
    base_model = AutoModelForCausalLM.from_pretrained(
        str(model_path),
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).to(device)
    base_model.eval()

    if cached_samples_path.exists() and cached_samples_path.stat().st_size > 0 and not args.force:
        log_stage("loading_teacher_cache", f"Loading teacher cache: {cached_samples_path.resolve()}")
        with open(cached_samples_path, "r", encoding="utf-8") as f:
            all_pairs = [json.loads(line) for line in f if line.strip()]
        if is_main:
            print(f"[s1-warmup] Reusing {len(all_pairs)} cached clean self-teacher trajectories from {cached_samples_path}.", flush=True)
    else:
        with open(train_path, "r", encoding="utf-8") as f:
            all_train = [json.loads(line) for line in f if line.strip()]
        rng = random.Random(args.seed)
        cand_indices = sorted(rng.sample(range(len(all_train)), min(args.num_train_candidates, len(all_train))))
        cand_records = [all_train[i] for i in cand_indices]
        local_cands = cand_records[local_rank::world_size]

        log_stage(
            "generating_teacher_targets",
            f"Generating clean self-teacher targets from {len(cand_records)} train records "
            f"({len(local_cands)} on this rank)...",
            candidate_samples=len(cand_records), local_samples=len(local_cands),
        )
        local_pairs = generate_privileged_targets(
            base_model, tokenizer, local_cands, vocab=vocab, device=device, batch_size=20
        )

        if is_ddp:
            gathered_lists: list[list[dict[str, Any]]] = [[] for _ in range(world_size)]
            dist.all_gather_object(gathered_lists, local_pairs)
            all_pairs = [item for sub in gathered_lists for item in sub]
        else:
            all_pairs = local_pairs

        all_pairs.sort(key=lambda x: (x["subject_id"], str(x["hadm_id"])))
        if is_main:
            print(
                f"[s1-warmup] Collected {len(all_pairs)}/{len(cand_records)} strict clean trajectories.",
                flush=True,
            )
            with open(cached_samples_path, "w", encoding="utf-8") as f:
                for row in all_pairs:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"[s1-warmup] Teacher cache saved: {cached_samples_path.resolve()}", flush=True)
        if is_ddp:
            log_stage("waiting_for_teacher_cache", "Teacher cache ready; synchronizing ranks...")
            dist.barrier()

    log_stage(
        "initializing_adapter",
        f"Teacher data ready: {len(all_pairs)} clean trajectories. Initializing LoRA...",
        num_clean_trajectories=len(all_pairs),
    )
    torch.cuda.empty_cache()

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )
    peft_model = get_peft_model(base_model, lora_cfg)
    peft_model.enable_input_require_grads()
    peft_model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    peft_model.train()
    log_stage(
        "initializing_learner",
        "LoRA initialized. Wrapping learner in DDP..." if is_ddp
        else "LoRA initialized. Preparing optimizer and tokenization...",
    )
    ddp_model: Any = DDP(peft_model, device_ids=[local_rank]) if is_ddp else peft_model

    trainable_params = [p for p in ddp_model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01)

    log_stage("tokenizing_training", f"Tokenizing {len(all_pairs)} training trajectories...")
    tokenized_examples: list[tuple[list[int], list[int]]] = []
    for item in all_pairs:
        p_ids = cap_prompt_tokens(
            tokenizer.encode(item["student_prompt"], add_special_tokens=False),
            max_prompt_tokens=3072,
        )
        r_ids = list(item["resp_ids_with_eos"])
        tokenized_examples.append((p_ids, r_ids))

    # Gold drugs are stored separately and never included in validation model inputs.
    log_stage("tokenizing_validation", f"Tokenizing {len(val_records)} validation prompts...")
    validation_examples: list[tuple[list[int], list[str]]] = []
    for rec in val_records:
        val_prompt = render_chat_prompt(
            tokenizer, build_student_messages(rec, include_rag_soft_ref=False)
        )
        val_ids = cap_prompt_tokens(
            tokenizer.encode(val_prompt, add_special_tokens=False), max_prompt_tokens=3072
        )
        validation_examples.append((val_ids, list(rec["target"])))

    eff_bs = world_size * args.per_gpu_batch_size
    step_rng = random.Random(args.seed + 100)
    pool_order: list[int] = []

    best_loss = float("inf")
    lowest_train_loss_step = 0
    best_step: int | None = None
    best_score: tuple[float, float] | None = None
    loss_history: list[dict[str, Any]] = []
    validation_history: list[dict[str, Any]] = []
    loss_columns = [
        "step", "train_loss", "lr", "best_train_loss", "lowest_train_loss_step", "elapsed_seconds"
    ]
    val_columns = [
        "step", "jaccard", "f1", "precision", "recall", "format_parse_rate",
        "empty_rate", "oov_rate_slot_exact", "duplicate_rate_sample",
        "alphabetical_order_rate", "num_samples", "eval_seconds",
        "is_best", "best_step", "best_val_jaccard", "best_val_f1",
    ]
    if is_main:
        with open(loss_history_path, "w", encoding="utf-8", newline="") as f:
            csv.DictWriter(f, fieldnames=loss_columns).writeheader()
        with open(val_history_path, "w", encoding="utf-8", newline="") as f:
            csv.DictWriter(f, fieldnames=val_columns).writeheader()

    def run_validation(step_num: int) -> None:
        nonlocal best_score, best_step
        log_stage(
            "validation_preparing",
            f"Starting {'initial ' if step_num == 0 else ''}validation at step {step_num}: "
            f"{len(validation_examples)} samples, batch_size={args.eval_batch_size}, "
            f"max_new_tokens={args.eval_max_new_tokens}.",
            step=step_num, global_samples=len(validation_examples),
        )
        metrics = evaluate_validation(
            peft_model,
            tokenizer,
            validation_examples,
            vocab,
            device,
            batch_size=args.eval_batch_size,
            max_new_tokens=args.eval_max_new_tokens,
            rank=dist.get_rank() if is_ddp else 0,
            world_size=world_size,
            progress_path=progress_path,
            step_num=step_num,
        )
        score = (float(metrics["jaccard"]), float(metrics["f1"]))
        if not all(math.isfinite(value) for value in score):
            raise RuntimeError(f"Non-finite validation scores at step {step_num}: {score}")
        improved = best_score is None or score > best_score
        if improved:
            best_score, best_step = score, step_num
        if is_main:
            if improved:
                log_stage(
                    "saving_best_adapter",
                    f"Validation improved at step {step_num}: Jaccard={score[0]:.4f}, "
                    f"F1={score[1]:.4f}. Saving {best_adapter_dir.resolve()}...",
                    step=step_num, jaccard=score[0], f1=score[1],
                )
                peft_model.save_pretrained(str(best_adapter_dir))
                tokenizer.save_pretrained(str(best_adapter_dir))
                best_metrics = {
                    "selection_metric": "validation_jaccard",
                    "tie_breaker": "validation_f1",
                    "best_val_jaccard": score[0],
                    "best_val_f1": score[1],
                    "best_step": step_num,
                    "optimizer_updates_completed": step_num,
                    "validation_path": str(val_path),
                    "validation_sample_limit": VALIDATION_SAMPLE_LIMIT,
                    "validation_seed": args.seed,
                    "validation_indices": validation_indices,
                    "validation_total_samples": validation_total_samples,
                    "num_validation_samples": len(validation_examples),
                    "evaluation_mode": "student_only_greedy",
                    "eval_batch_size": args.eval_batch_size,
                    "eval_max_new_tokens": args.eval_max_new_tokens,
                    "eval_every": args.eval_every,
                    "validation_metrics": metrics,
                    "effective_batch_size": eff_bs,
                    "model_path": str(model_path),
                    "best_adapter_dir": str(best_adapter_dir),
                }
                best_metrics_path.write_text(
                    json.dumps(best_metrics, indent=2), encoding="utf-8"
                )
            entry = {
                **metrics,
                "step": step_num,
                "is_best": improved,
                "best_step": best_step,
                "best_val_jaccard": best_score[0],
                "best_val_f1": best_score[1],
            }
            validation_history.append(entry)
            with open(val_history_path, "a", encoding="utf-8", newline="") as f:
                csv.DictWriter(f, fieldnames=val_columns, extrasaction="ignore").writerow(entry)
            val_history_json_path.write_text(
                json.dumps(validation_history, indent=2), encoding="utf-8"
            )
            print(
                f"[s1-warmup][Val step {step_num}] n={metrics['num_samples']} | "
                f"Jaccard={score[0]:.4f} F1={score[1]:.4f} "
                f"format={metrics['format_parse_rate']:.4f} | "
                f"best_step={best_step} best_J={best_score[0]:.4f}"
                f"{' [saved best_adapter]' if improved else ''}",
                flush=True,
            )
            write_progress(
                progress_path, "validation_completed", step=step_num,
                jaccard=score[0], f1=score[1], best_step=best_step,
                best_val_jaccard=best_score[0], best_val_f1=best_score[1],
                val_history_path=str(val_history_path.resolve()),
            )
        if is_ddp:
            print(
                f"[s1-warmup][rank {local_rank}] Validation complete; "
                "synchronizing before training...",
                flush=True,
            )
            dist.barrier()

    # Evaluate and select checkpoints only after training updates; skip step 0.
    log_stage(
        "training",
        f"Starting {args.warmup_steps} training updates. "
        f"Validation runs every {args.eval_every} updates and at the final update.",
        step=0, max_steps=args.warmup_steps,
    )

    for step in range(1, args.warmup_steps + 1):
        while len(pool_order) < eff_bs:
            block = list(range(len(tokenized_examples)))
            step_rng.shuffle(block)
            pool_order.extend(block)
        step_batch_idxs = pool_order[:eff_bs]
        pool_order = pool_order[eff_bs:]
        local_idxs = step_batch_idxs[
            local_rank * args.per_gpu_batch_size : (local_rank + 1) * args.per_gpu_batch_size
        ]

        if step <= 15:
            cur_lr = args.lr * (step / 15.0)
        else:
            prog = (step - 15) / max(1, args.warmup_steps - 15)
            cur_lr = args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        optimizer.zero_grad(set_to_none=True)
        local_loss_sum = 0.0

        for m_i, ex_idx in enumerate(local_idxs):
            p_ids, r_ids = tokenized_examples[ex_idx]
            lr_len = len(r_ids)
            full_ids = torch.tensor([p_ids + r_ids], dtype=torch.long, device=device)
            labels_r = torch.tensor(r_ids, dtype=torch.long, device=device)

            sync_ctx = (
                ddp_model.no_sync()
                if (is_ddp and m_i < len(local_idxs) - 1)
                else _NullContext()
            )
            with sync_ctx:
                # `logits_to_keep = lr_len + 1` projects lm_head ONLY on response positions!
                kept_logits = ddp_model(
                    input_ids=full_ids,
                    use_cache=False,
                    logits_to_keep=lr_len + 1,
                ).logits[0, :lr_len, :]
                loss = F.cross_entropy(kept_logits.float(), labels_r) / len(local_idxs)
                loss.backward()
                local_loss_sum += float(loss.detach().item())

        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)

        # Detached logging only: gradient accumulation and optimizer math are unchanged.
        step_loss = local_loss_sum
        if is_ddp:
            reduced_loss = torch.tensor(local_loss_sum, dtype=torch.float64, device=device)
            dist.all_reduce(reduced_loss, op=dist.ReduceOp.SUM)
            step_loss = float(reduced_loss.item()) / world_size

        if math.isfinite(step_loss) and step_loss < best_loss:
            best_loss = step_loss
            lowest_train_loss_step = step

        optimizer.step()

        if is_main:
            write_progress(
                progress_path, "training", step=step, max_steps=args.warmup_steps,
                train_loss=step_loss, best_step=best_step,
                best_val_jaccard=best_score[0] if best_score is not None else None,
                best_val_f1=best_score[1] if best_score is not None else None,
            )
            loss_row = {
                "step": step,
                "train_loss": step_loss,
                "lr": cur_lr,
                "best_train_loss": best_loss if lowest_train_loss_step else None,
                "lowest_train_loss_step": lowest_train_loss_step,
                "elapsed_seconds": round(time.time() - t0, 2),
            }
            loss_history.append(loss_row)
            with open(loss_history_path, "a", encoding="utf-8", newline="") as f:
                csv.DictWriter(f, fieldnames=loss_columns).writerow(loss_row)

        if is_main and (step == 1 or step % 10 == 0 or step == args.warmup_steps):
            peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
            print(
                f"[s1-warmup] step {step:3d}/{args.warmup_steps} | nll_loss={step_loss:.4f} | "
                f"lr={cur_lr:.2e} | VRAM={peak_gb:.1f}G | elapsed={time.time() - t0:.1f}s",
                flush=True,
            )
            save_loss_curve(loss_history, loss_curve_path, lowest_train_loss_step, best_loss)

        if step % args.eval_every == 0 or step == args.warmup_steps:
            run_validation(step)

    if is_ddp:
        dist.barrier()

    if is_main:
        log_stage("saving_final_outputs", "Training finished. Saving metadata and loss curve...")
        save_loss_curve(loss_history, loss_curve_path, lowest_train_loss_step, best_loss)
        meta = {
            "warmup_steps": args.warmup_steps,
            "effective_batch_size": eff_bs,
            "lr": args.lr,
            "lora_r": args.lora_r,
            "lora_alpha": args.lora_alpha,
            "num_clean_trajectories": len(all_pairs),
            "best_train_loss": best_loss if lowest_train_loss_step else None,
            "lowest_train_loss_step": lowest_train_loss_step,
            "best_step": best_step,
            "best_checkpoint_updates": best_step,
            "selection_metric": "validation_jaccard",
            "tie_breaker": "validation_f1",
            "best_val_jaccard": best_score[0] if best_score is not None else None,
            "best_val_f1": best_score[1] if best_score is not None else None,
            "best_adapter_dir": str(best_adapter_dir) if best_step is not None else None,
            "validation_path": str(val_path),
            "validation_sample_limit": VALIDATION_SAMPLE_LIMIT,
            "validation_seed": args.seed,
            "validation_indices": validation_indices,
            "validation_total_samples": validation_total_samples,
            "num_validation_samples": len(validation_examples),
            "eval_every": args.eval_every,
            "eval_batch_size": args.eval_batch_size,
            "eval_max_new_tokens": args.eval_max_new_tokens,
            "val_history_path": str(val_history_path),
            "val_history_json_path": str(val_history_json_path),
            "loss_history_path": str(loss_history_path),
            "loss_curve_path": str(loss_curve_path),
            "elapsed_seconds": round(time.time() - t0, 2),
        }
        done_flag.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        write_progress(
            progress_path, "completed", step=args.warmup_steps, best_step=best_step,
            best_val_jaccard=meta["best_val_jaccard"],
            best_val_f1=meta["best_val_f1"],
            output_dir=str(args.output_dir.resolve()),
            best_adapter_dir=str(best_adapter_dir.resolve()),
            loss_curve_path=str(loss_curve_path.resolve()),
        )
        print(
            f"[s1-warmup] Saved best validation-Jaccard adapter -> {best_adapter_dir} "
            f"({meta['elapsed_seconds']}s); "
            f"loss history -> {loss_history_path}; curve -> {loss_curve_path}",
            flush=True,
        )

    if is_ddp:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

