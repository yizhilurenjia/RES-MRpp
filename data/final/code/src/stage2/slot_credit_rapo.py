"""Slot-Level Credit-Assigned 4-Reward Set-RAPO + Online Safe-Best Self-Imitation (`s2-v2.2.0`).

Key upgrades over sequence-level `s2-v2.1.x` (while preserving ALL 4 original RES-MR
RAPO rewards, dynamic threshold `tau(t)`/`rho`, personalized `B_p`, and asymmetric clipping):
1. Exact Drug-Slot Token Mapping:
   Uses `DrugTrieIndex.locate_tag_token_spans` + decoded token char offsets to map each
   predicted medication `m_k` inside `<answer> ...</answer>` to its exact token span,
   plus delimiter (`; `) and closing (`</answer>` + `<|eot_id|>`) spans.
2. Anti-Dilution Hard Gate on False Positives (`m_k not in Y*`):
   Eliminates the safe-drug denominator-dilution reward hack (`Pantoprazole`, `Miconazole`,
   `Omeprazole`, `Phylloquinone` stuffing) by capping FP drug token advantages `<= 0.0`
   and applying surgical extra negative credit to high-DDI FP conflict hubs (e.g.,
   `Magnesium sulfate`, `Calcium gluconate` FPs).
3. True-Positive Shield (`m_k in Y*`):
   Protects low-conflict true-positive drugs from collateral sequence-level punishment
   caused by unrelated conflicting drugs in the same rollout.
4. Set-Size Stopping Credit Assignment:
   Assigns targeted credit to trailing `;` vs `</answer>` tokens when predicted count
   significantly overshoots or undershoots `|Y*|`.
5. Online Safe-Best Self-Imitation (Online RFT inside RAPO):
   Identifies the highest-Jaccard feasible trajectory within each rollout group satisfying
   `DDI <= sil_ddi_cap` for lightweight self-imitation anchoring, eliminating the need for
   a separate 4th training stage.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from src.format.drug_trie import DrugTrieIndex
from src.format.parser import MedVocab, parse_generation


@dataclass
class SlotCreditConfig:
    slot_weight: float = 0.45
    fp_base_pen: float = 0.35
    fp_ddi_mult: float = 2.50
    tp_shield_bonus: float = 0.30
    tp_ddi_scale: float = 1.50
    ddi_target: float = 0.088
    stop_credit_scale: float = 0.35
    over_prescribe_ratio: float = 1.15
    under_prescribe_ratio: float = 0.70
    w_think: float = 0.00
    kl_w_think: float = 0.80
    c_think: float = 200.0
    w_ans: float = 1.00
    c_ans: float = 64.0
    # Online Safe-Best Self-Imitation (Online RFT)
    sil_ddi_cap: float = 0.095
    sil_min_jaccard: float = 0.20


def locate_answer_slot_token_spans(
    seq_ids: Sequence[int],
    trie_index: DrugTrieIndex,
) -> dict[str, Any]:
    """Map `<answer> Drug1; Drug2</answer>` token indices to exact drug & delimiter spans."""
    r_len = len(seq_ids)
    span = trie_index.locate_tag_token_spans(seq_ids)
    if (
        not span.get("found")
        or span.get("content_start_tok") is None
        or span.get("close_start_tok") is None
    ):
        return {
            "found": False,
            "a_start": 0,
            "close_start": r_len,
            "drug_spans": [],
            "sep_spans": [],
            "close_span": (r_len, r_len),
        }

    content_start = int(span["content_start_tok"])
    close_start = int(span["close_start_tok"])
    a_start = max(0, content_start - 2)

    # Decode token pieces strictly over [content_start, close_start) to align character spans
    pieces: list[str] = []
    tok_char_ranges: list[tuple[int, int]] = []
    cursor = 0
    for idx in range(content_start, min(close_start, r_len)):
        piece = trie_index._decode_piece(int(seq_ids[idx]))
        pieces.append(piece)
        tok_char_ranges.append((cursor, cursor + len(piece)))
        cursor += len(piece)
    content_str = "".join(pieces)

    # Split content_str by ';' preserving exact character boundaries
    drug_spans: list[tuple[str, int, int]] = []
    sep_spans: list[tuple[int, int]] = []
    seg_start = 0
    for pos, ch in enumerate(content_str):
        if ch == ";":
            raw_seg = content_str[seg_start:pos]
            name = raw_seg.strip()
            if name:
                l_off = seg_start + (len(raw_seg) - len(raw_seg.lstrip()))
                r_off = seg_start + len(raw_seg.rstrip())
                t_indices = [
                    content_start + i
                    for i, (cs, ce) in enumerate(tok_char_ranges)
                    if ce > l_off and cs < r_off
                ]
                if t_indices:
                    drug_spans.append((name, t_indices[0], t_indices[-1] + 1))
            s_indices = [
                content_start + i
                for i, (cs, ce) in enumerate(tok_char_ranges)
                if ce > pos and cs < pos + 1
            ]
            if s_indices:
                sep_spans.append((s_indices[0], s_indices[-1] + 1))
            seg_start = pos + 1

    # Final segment after last ';'
    if seg_start < len(content_str):
        raw_seg = content_str[seg_start:]
        name = raw_seg.strip()
        if name:
            l_off = seg_start + (len(raw_seg) - len(raw_seg.lstrip()))
            r_off = seg_start + len(raw_seg.rstrip())
            t_indices = [
                content_start + i
                for i, (cs, ce) in enumerate(tok_char_ranges)
                if ce > l_off and cs < r_off
            ]
            if t_indices:
                drug_spans.append((name, t_indices[0], t_indices[-1] + 1))

    return {
        "found": True,
        "a_start": a_start,
        "close_start": close_start,
        "drug_spans": drug_spans,
        "sep_spans": sep_spans,
        "close_span": (close_start, r_len),
    }


def compute_drug_marginal_ddi_density(
    pred_drugs: Sequence[str],
    vocab: MedVocab,
    ddi_matrix: Any,
) -> dict[str, float]:
    """Per-drug conflict edge fraction in `pred_drugs` (immune to denominator dilution)."""
    unique_valid = [d for d in dict.fromkeys(pred_drugs) if d in vocab.name2idx]
    n = len(unique_valid)
    if n <= 1 or ddi_matrix is None:
        return {d: 0.0 for d in unique_valid}
    idxs = [vocab.name2idx[d] for d in unique_valid]
    denom = float(n - 1)
    out: dict[str, float] = {}
    for i, d in enumerate(unique_valid):
        idx_i = idxs[i]
        edges = 0
        for j, idx_j in enumerate(idxs):
            if i != j and ddi_matrix[idx_i, idx_j] > 0:
                edges += 1
        out[d] = edges / denom
    return out


def build_slot_credit_token_advantages(
    seq_ids: Sequence[int],
    seq_adv: float,
    rho: float,
    traj_ddi: float,
    gold_drugs: Sequence[str],
    vocab: MedVocab,
    ddi_matrix: Any,
    trie_index: DrugTrieIndex,
    cfg: SlotCreditConfig,
) -> tuple[list[float], list[float], list[float], dict[str, int]]:
    """Return `(token_weights, token_advantages, kl_weights, stats)` for one rollout.

    - `token_weights`: Dr. GRPO length-unbiased weights (`w_think/c_think` vs `w_ans/c_ans`).
    - `token_advantages`: per-token decomposed advantage combining sequence-level 4-Reward
      RAPO advantage `seq_adv` with exact per-drug slot credit (anti-dilution FP hard gate,
      low-conflict TP shield, and set-size stopping credit).
    - `kl_weights`: normalized per-token KL weights placing primary anchor on `<answer>`
      so KL regularization scales commensurately with policy gradient.
    """
    r_len = len(seq_ids)
    if r_len == 0:
        return [], [], [], {"tp_slots": 0, "fp_slots": 0, "fp_clamped": 0, "tp_shielded": 0}

    info = locate_answer_slot_token_spans(seq_ids, trie_index)
    a_start = int(info["a_start"])

    wt_val = cfg.w_think / max(1.0, cfg.c_think)
    kl_wt_val = cfg.kl_w_think / max(1.0, cfg.c_think)
    wa_val = cfg.w_ans / max(1.0, cfg.c_ans)
    token_weights = [wt_val if i < a_start else wa_val for i in range(r_len)]

    # Decoupled KL weights: strong KL lock on `<think>` even when PG `w_think=0.0` prevents greedy loops!
    kl_weights = [kl_wt_val if i < a_start else wa_val for i in range(r_len)]

    # Start every token with sequence-level advantage
    tok_advs = [float(seq_adv)] * r_len
    stats = {"tp_slots": 0, "fp_slots": 0, "fp_clamped": 0, "tp_shielded": 0}

    if not info["found"]:
        return token_weights, tok_advs, kl_weights, stats

    gold_set = set(gold_drugs)
    gold_n = max(1, len(gold_set))
    drug_spans: list[tuple[str, int, int]] = info["drug_spans"]
    sep_spans: list[tuple[int, int]] = info["sep_spans"]
    close_s, close_e = info["close_span"]

    pred_valid = [d for d, _, _ in drug_spans if d in vocab.name2idx]
    ddi_density = compute_drug_marginal_ddi_density(pred_valid, vocab, ddi_matrix)
    seen_drugs: set[str] = set()

    for slot_idx, (raw_name, ts, te) in enumerate(drug_spans):
        is_dup = raw_name in seen_drugs
        seen_drugs.add(raw_name)
        is_valid = raw_name in vocab.name2idx
        is_tp = (not is_dup) and is_valid and (raw_name in gold_set)

        if is_tp:
            stats["tp_slots"] += 1
            d_k = ddi_density.get(raw_name, 0.0)
            excess_d = max(0.0, d_k - cfg.ddi_target)
            if traj_ddi <= cfg.ddi_target or excess_d <= 0.02:
                # Low-conflict TP: protect from collateral sequence punishment
                slot_delta = cfg.tp_shield_bonus
                eff_adv = max(0.0, seq_adv + cfg.slot_weight * slot_delta)
                if seq_adv < 0.0:
                    stats["tp_shielded"] += 1
            else:
                # High-conflict TP inside an over-DDI prescription: moderate nuanced signal
                slot_delta = cfg.tp_shield_bonus - rho * cfg.tp_ddi_scale * excess_d
                eff_adv = seq_adv + cfg.slot_weight * slot_delta
        else:
            # False positive, duplicate, or OOV slot: STRICT Anti-Dilution Hard Gate
            stats["fp_slots"] += 1
            d_k = ddi_density.get(raw_name, 0.0) if is_valid else 0.0
            slot_delta = -(cfg.fp_base_pen + rho * cfg.fp_ddi_mult * d_k)
            if is_dup or not is_valid:
                slot_delta -= 0.40
            raw_eff = seq_adv + cfg.slot_weight * slot_delta
            # NEVER allow an FP slot to receive positive advantage (kills Miconazole/Pantoprazole stuffing!)
            eff_adv = min(0.0, raw_eff)
            if raw_eff > 0.0 or seq_adv > 0.0:
                stats["fp_clamped"] += 1

        # Clip per-token advantage cleanly
        eff_adv = max(-3.0, min(3.0, float(eff_adv)))
        for t in range(max(0, ts), min(r_len, te)):
            tok_advs[t] = eff_adv

    # Set-size stopping credit on `;` separators and `</answer>` closing span
    n_pred = len(drug_spans)
    if n_pred > int(round(cfg.over_prescribe_ratio * gold_n)):
        # Over-prescribing: penalize continuation `;` past gold_n
        for sep_idx, (ss, se) in enumerate(sep_spans):
            if sep_idx + 1 >= gold_n:
                for t in range(max(0, ss), min(r_len, se)):
                    tok_advs[t] = min(0.0, tok_advs[t] - cfg.slot_weight * cfg.stop_credit_scale)
    elif n_pred < int(round(cfg.under_prescribe_ratio * gold_n)):
        # Under-prescribing: discourage premature closing `</answer>`
        for t in range(max(0, close_s), min(r_len, close_e)):
            tok_advs[t] = min(0.0, tok_advs[t] - cfg.slot_weight * cfg.stop_credit_scale)

    return token_weights, tok_advs, kl_weights, stats


def select_online_safe_best_index(
    completions: Sequence[str],
    jaccards: Sequence[float],
    ddis: Sequence[float],
    vocab: MedVocab,
    cfg: SlotCreditConfig,
) -> int | None:
    """Select the highest-Jaccard feasible rollout in a group with `DDI <= sil_ddi_cap`."""
    best_idx: int | None = None
    best_j = -1.0
    for i, (txt, j, d) in enumerate(zip(completions, jaccards, ddis)):
        parsed = parse_generation(txt, vocab=vocab)
        if not (parsed.format_ok and len(parsed.exact_unique_drugs) > 0):
            continue
        if float(d) <= cfg.sil_ddi_cap and float(j) >= cfg.sil_min_jaccard:
            if float(j) > best_j + 1e-9:
                best_j = float(j)
                best_idx = i
    return best_idx


def build_fp_masked_sil_weights(
    seq_ids: Sequence[int],
    token_weights: Sequence[float],
    gold_drugs: Sequence[str],
    vocab: MedVocab,
    trie_index: DrugTrieIndex,
) -> list[float]:
    """Return `token_weights` with all False-Positive / OOV / duplicate drug slots zeroed out.

    Ensures Online Safe-Best Self-Imitation reinforces ONLY True-Positive drugs, valid
    structure, and safe stopping without ever reinforcing incidental FP drugs.
    """
    sil_w = [float(x) for x in token_weights]
    info = locate_answer_slot_token_spans(seq_ids, trie_index)
    if not info["found"]:
        return sil_w
    gold_set = set(gold_drugs)
    seen: set[str] = set()
    r_len = len(sil_w)
    for raw_name, ts, te in info["drug_spans"]:
        is_dup = raw_name in seen
        seen.add(raw_name)
        is_tp = (not is_dup) and (raw_name in vocab.name2idx) and (raw_name in gold_set)
        if not is_tp:
            for t in range(max(0, ts), min(r_len, te)):
                sil_w[t] = 0.0
    return sil_w


def balance_group_slot_advantages(
    group_weights: Sequence[Sequence[float]],
    group_tok_advs: Sequence[Sequence[float]],
) -> tuple[list[list[float]], dict[str, float]]:
    """Sign-preserving dual-side zero-mean balancing across one patient rollout group.

    Computes total weighted positive mass `P` and negative mass `N` across all tokens in the
    group, then scales both sides toward `M = min(P, N)` (so scale <= 1.0, never amplifying):
      1. Exact weighted zero-mean: `sum(w_t * adv_t) == 0.0` (eliminates negative baseline drift
         that causes greedy `<think>` repetition / parse collapse).
      2. Strict sign preservation: every FP token (`<= 0`) stays `<= 0` (100% anti-dilution)
         and every shielded TP token (`>= 0`) stays `>= 0`.
      3. Preserves exact relative ordering within positive and negative sets.
    """
    pos_mass = 0.0
    neg_mass = 0.0
    for w_list, a_list in zip(group_weights, group_tok_advs):
        for w, a in zip(w_list, a_list):
            if w <= 0.0:
                continue
            if a > 0.0:
                pos_mass += float(w) * float(a)
            elif a < 0.0:
                neg_mass += float(w) * float(-a)

    if pos_mass <= 1e-12 or neg_mass <= 1e-12:
        # Degenerate all-positive or all-negative group -> zero out to avoid uncentered drift
        zeros = [[0.0] * len(a_list) for a_list in group_tok_advs]
        return zeros, {
            "pos_mass_before": pos_mass,
            "neg_mass_before": neg_mass,
            "pos_scale": 0.0,
            "neg_scale": 0.0,
            "weighted_mean_after": 0.0,
        }

    target_m = min(pos_mass, neg_mass)
    pos_scale = target_m / pos_mass
    neg_scale = target_m / neg_mass

    out: list[list[float]] = []
    tot_w = 0.0
    tot_wa = 0.0
    for w_list, a_list in zip(group_weights, group_tok_advs):
        bal_a: list[float] = []
        for w, a in zip(w_list, a_list):
            if a > 0.0:
                na = float(a) * pos_scale
            elif a < 0.0:
                na = float(a) * neg_scale
            else:
                na = 0.0
            bal_a.append(na)
            if w > 0.0:
                tot_w += float(w)
                tot_wa += float(w) * na
        out.append(bal_a)

    return out, {
        "pos_mass_before": pos_mass,
        "neg_mass_before": neg_mass,
        "pos_scale": pos_scale,
        "neg_scale": neg_scale,
        "weighted_mean_after": tot_wa / max(1e-12, tot_w),
    }
