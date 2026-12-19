"""Exact token-level Reverse-KL & Set-OPSD loss functions for Stage 1.

Provides a single unified loss kernel across all Stage 1 ablations (`s1-v0.2` -> `s1-v1.0`)
so comparisons are 100% controlled:
  - `s1-v0.2` (`mode="vanilla"`): Static `sigma_0(Y*)` teacher, uncalibrated reverse KL on
    both `<think>` and `<answer>`.
  - `s1-v0.3` (`mode="perm_only"`): Nearest-permutation `sigma*(a_hat, Y*)` teacher,
    uncalibrated reverse KL on both `<think>` and `<answer>`.
  - `s1-v0.4` (`mode="full"`): Nearest-permutation `sigma*(a_hat, Y*)` teacher + 593-drug
    Prefix-Trie residual frontier calibration `p_tilde_T` and corrupted-suffix masking `w_t`
    inside `<answer>`.

Stability guarantees:
  1. Trailing `<|eot_id|>` tokens immediately after `</answer>` are explicitly included in
     supervision so the student policy always terminates cleanly after `</answer>`.
  2. If a rollout truncates before closing `</answer>`, unclosed off-manifold `<answer>`
     tail fragments are masked out rather than injecting desynchronized noise gradients.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import torch
import torch.nn.functional as F

from src.format.drug_trie import AnswerWalkResult, DrugTrieIndex


@dataclass
class SequenceOPSDLossOutput:
    loss: torch.Tensor
    think_kl: float
    answer_kl: float
    num_think_tokens: int
    num_active_answer_tokens: int
    found_answer_span: bool


def build_calibrated_target_log_probs(
    teacher_step_logits: torch.Tensor,
    frontier_token_ids: Sequence[int],
    eps_outside: float = 1e-4,
) -> torch.Tensor:
    """Construct proper full-vocab `log_p_tilde` (`[V]`) concentrated on `frontier_token_ids`."""
    v_size = teacher_step_logits.shape[-1]
    f_ids = [int(i) for i in frontier_token_ids]
    k = len(f_ids)
    if k == 0 or k >= v_size:
        return F.log_softmax(teacher_step_logits.float(), dim=-1)

    outside_val = math.log(eps_outside / float(v_size - k))
    inside_offset = math.log(1.0 - eps_outside)

    out = torch.full(
        (v_size,),
        fill_value=outside_val,
        dtype=torch.float32,
        device=teacher_step_logits.device,
    )
    idx = torch.tensor(f_ids, dtype=torch.long, device=teacher_step_logits.device)
    inside_log_p = F.log_softmax(teacher_step_logits.float().index_select(0, idx), dim=0)
    out.index_copy_(0, idx, inside_log_p + inside_offset)
    return out


def compute_token_reverse_kl(
    student_logits: torch.Tensor,
    target_log_probs: torch.Tensor,
    kl_clip_max: float | None = 20.0,
) -> torch.Tensor:
    """Compute exact full-vocabulary reverse KL `D_KL(pi_theta || p_target)` per token."""
    stu_log_p = F.log_softmax(student_logits.float(), dim=-1)
    stu_p = stu_log_p.exp()
    kl_per_tok = (stu_p * (stu_log_p - target_log_probs)).sum(dim=-1)
    kl_per_tok = torch.clamp(kl_per_tok, min=0.0)
    if kl_clip_max is not None:
        kl_per_tok = torch.clamp(kl_per_tok, max=kl_clip_max)
    return kl_per_tok


def compute_sequence_opsd_loss(
    student_resp_logits: torch.Tensor,
    teacher_resp_logits: torch.Tensor,
    response_token_ids: Sequence[int],
    gold_drugs: Sequence[str],
    trie_index: DrugTrieIndex,
    use_trie_calibration: bool = False,
    lambda_think: float = 1.0,
    lambda_ans: float = 1.0,
    eps_outside: float = 1e-4,
    kl_clip_max: float | None = 20.0,
    chunk_size: int = 128,
    eot_token_id: int | None = None,
    penalize_premature_stop: bool = True,
    stop_at_slot_cap: bool = False,
    slot_cap_ratio: float = 1.0,
) -> SequenceOPSDLossOutput:
    """Compute Stage 1 OPSD / Set-OPSD loss on a single rollout `response_token_ids`."""
    t_len = len(response_token_ids)
    if t_len == 0:
        zero = student_resp_logits.sum() * 0.0
        return SequenceOPSDLossOutput(
            loss=zero,
            think_kl=0.0,
            answer_kl=0.0,
            num_think_tokens=0,
            num_active_answer_tokens=0,
            found_answer_span=False,
        )

    walk: AnswerWalkResult = trie_index.walk_answer_tokens(
        response_token_ids,
        gold_drugs,
        penalize_premature_stop=penalize_premature_stop,
        stop_at_slot_cap=stop_at_slot_cap,
        slot_cap_ratio=slot_cap_ratio,
    )

    ans_weights: dict[int, float] = {}
    ans_frontiers: dict[int, tuple[int, ...]] = {}

    if walk.found_answer_span and walk.answer_content_start_tok is not None:
        a_start = walk.answer_content_start_tok
        a_end = walk.answer_close_end_tok or t_len
        for sf in walk.step_frontiers:
            ans_weights[sf.tok_pos] = sf.weight_mask
            ans_frontiers[sf.tok_pos] = sf.frontier_token_ids

        # Include trailing `<|eot_id|>` token(s) after `</answer>` so termination stays sharp!
        for pos in range(a_end, t_len):
            ans_weights[pos] = 1.0
            if eot_token_id is not None and (
                len(walk.remaining_missed_drugs) == 0 or walk.stop_supervised
            ):
                ans_frontiers[pos] = (int(eot_token_id),)
            else:
                ans_frontiers[pos] = ()

        think_indices = list(range(0, a_start))
        ans_indices = list(range(a_start, t_len))
    else:
        # Unclosed/truncated rollout: ONLY supervise the valid `<think>...</think>` span if present,
        # masking out unclosed `<answer>` tail fragments to prevent off-manifold drift!
        if walk.think_token_range is not None:
            _, t_end_tok = walk.think_token_range
            # Include up to `</think>` + opening `<answer>` tag if present, stopping before unclosed drug tail
            safe_end = min(t_len, t_end_tok + 4)
            think_indices = list(range(0, safe_end))
        else:
            think_indices = list(range(min(t_len, 256)))
        ans_indices = []

    per_tok_kl_chunks: list[torch.Tensor] = []
    for c0 in range(0, t_len, chunk_size):
        c1 = min(c0 + chunk_size, t_len)
        stu_chunk = student_resp_logits[c0:c1]

        with torch.no_grad():
            tea_chunk_raw = teacher_resp_logits[c0:c1].float()
            target_log_p_chunk = F.log_softmax(tea_chunk_raw, dim=-1)

            if use_trie_calibration and walk.found_answer_span:
                for pos in range(c0, c1):
                    w = ans_weights.get(pos, 0.0)
                    f_ids = ans_frontiers.get(pos, ())
                    if w > 0.0 and len(f_ids) > 0:
                        target_log_p_chunk[pos - c0] = build_calibrated_target_log_probs(
                            tea_chunk_raw[pos - c0],
                            f_ids,
                            eps_outside=eps_outside,
                        )

        kl_chunk = compute_token_reverse_kl(
            stu_chunk,
            target_log_p_chunk,
            kl_clip_max=kl_clip_max,
        )
        per_tok_kl_chunks.append(kl_chunk)

    all_kl = torch.cat(per_tok_kl_chunks, dim=0)

    if think_indices:
        think_idx_t = torch.tensor(think_indices, dtype=torch.long, device=all_kl.device)
        think_loss = all_kl.index_select(0, think_idx_t).mean()
        think_kl_val = float(think_loss.detach().item())
    else:
        think_loss = all_kl.sum() * 0.0
        think_kl_val = 0.0

    if ans_indices:
        if use_trie_calibration:
            weights_list = [float(ans_weights.get(pos, 1.0)) for pos in ans_indices]
        else:
            weights_list = [1.0] * len(ans_indices)

        active_cnt = sum(1 for w in weights_list if w > 0.0)
        w_sum = sum(weights_list)
        if w_sum > 0.0:
            ans_idx_t = torch.tensor(ans_indices, dtype=torch.long, device=all_kl.device)
            w_t = torch.tensor(weights_list, dtype=torch.float32, device=all_kl.device)
            ans_loss = (all_kl.index_select(0, ans_idx_t) * w_t).sum() / w_sum
            ans_kl_val = float(ans_loss.detach().item())
        else:
            ans_loss = all_kl.sum() * 0.0
            ans_kl_val = 0.0
    else:
        active_cnt = 0
        ans_loss = all_kl.sum() * 0.0
        ans_kl_val = 0.0

    if think_indices and ans_indices and active_cnt > 0:
        total_loss = lambda_think * think_loss + lambda_ans * ans_loss
    elif think_indices:
        total_loss = lambda_think * think_loss
    else:
        total_loss = lambda_ans * ans_loss

    return SequenceOPSDLossOutput(
        loss=total_loss,
        think_kl=think_kl_val,
        answer_kl=ans_kl_val,
        num_think_tokens=len(think_indices),
        num_active_answer_tokens=active_cnt,
        found_answer_span=walk.found_answer_span,
    )
