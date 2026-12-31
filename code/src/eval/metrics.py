"""Evaluation & OPSD diagnostic metrics for Stage 1 Set-OPSD.

Covers Design Doc §5 unified metrics:
1. Core prescription set accuracy: Jaccard, F1, Precision, Recall, Avg #Meds.
2. Format & set health: Format Parse Rate, Answer Tag Rate, Empty Rate,
   Duplicate Rate (slot & sample), OOV Rate (exact & case-insensitive),
   Alphabetical Order Rate.
3. Interpretability monitoring: `<think>`-`<answer>` Mention Faithfulness
   (and Privileged Leakage check for teacher rollouts).
4. Stage 2 baseline observation (read-only in Stage 1): DDI Rate (macro & micro).
5. Motivation diagnostics (`s1-v0.1` Check 3):
   - `TP-Inversion Rate`: fraction of first-occurrence TP slots where
     `pi_T(d_hat_j) < pi_theta(d_hat_j)` or `argmax pi_T != d_hat_j` (start token).
   - `Premature-STOP Agreement Rate`: among rollouts with `Y_miss != empty`,
     fraction where teacher assigns `P_T(</answer>) > 0.5` at the stop boundary.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Iterable, Mapping, Sequence

from src.format.drug_trie import AnswerWalkResult, DrugTrieIndex, calibrate_teacher_logits
from src.format.parser import MedVocab, ParsedGeneration, check_privileged_leakage, parse_generation


def compute_set_metrics_single(
    pred_drugs: Iterable[str],
    gold_drugs: Iterable[str],
) -> dict[str, float]:
    """Compute Jaccard, Precision, Recall, and F1 for a single patient."""
    pred_set = {d.strip() for d in pred_drugs if d and d.strip()}
    gold_set = {d.strip() for d in gold_drugs if d and d.strip()}

    if not pred_set and not gold_set:
        return {
            "jaccard": 1.0,
            "precision": 1.0,
            "recall": 1.0,
            "f1": 1.0,
            "num_pred": 0.0,
            "num_gold": 0.0,
            "num_tp": 0.0,
        }

    inter = len(pred_set & gold_set)
    union = len(pred_set | gold_set)
    jaccard = inter / union if union > 0 else 0.0
    precision = inter / len(pred_set) if len(pred_set) > 0 else 0.0
    recall = inter / len(gold_set) if len(gold_set) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return {
        "jaccard": jaccard,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "num_pred": float(len(pred_set)),
        "num_gold": float(len(gold_set)),
        "num_tp": float(inter),
    }


def compute_ddi_rate_single(
    pred_drugs: Iterable[str],
    name2idx: Mapping[str, int],
    ddi_matrix: Any,
) -> tuple[float, int, int]:
    """Compute single-patient DDI rate along with `(interacting_pairs, total_pairs)`.

    Uses `med_name2idx.json` indices into symmetric `593 x 593` `ddi_A_final.pkl`.
    """
    unique_idxs: list[int] = []
    seen: set[int] = set()
    for d in pred_drugs:
        idx = name2idx.get(d.strip())
        if idx is not None and idx not in seen:
            seen.add(idx)
            unique_idxs.append(int(idx))

    k = len(unique_idxs)
    if k < 2:
        return 0.0, 0, 0

    total_pairs = k * (k - 1) // 2
    interacting = 0
    for i in range(k):
        row = ddi_matrix[unique_idxs[i]]
        for j in range(i + 1, k):
            if float(row[unique_idxs[j]]) > 0.0:
                interacting += 1

    return interacting / total_pairs, interacting, total_pairs


def compute_faithfulness_single(think_text: str, pred_drugs: Sequence[str]) -> float | None:
    """Fraction of predicted unique drugs mentioned (case-insensitively) in `<think>`."""
    unique_preds = list(dict.fromkeys(d.strip() for d in pred_drugs if d and d.strip()))
    if not unique_preds:
        return None
    think_low = (think_text or "").lower()
    hits = sum(1 for d in unique_preds if d.lower() in think_low)
    return hits / len(unique_preds)


def aggregate_generation_metrics(
    generations: Sequence[str],
    gold_targets: Sequence[Sequence[str]],
    vocab: MedVocab,
    ddi_matrix: Any | None = None,
) -> dict[str, Any]:
    """Evaluate a batch of raw generations on all Stage 1 metrics."""
    if len(generations) != len(gold_targets):
        raise ValueError("generations and gold_targets must have identical length")

    n = len(generations)
    if n == 0:
        return {}

    sum_ex = {"jaccard": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0}
    sum_ci = {"jaccard": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0}

    total_gold_meds = 0.0
    total_pred_exact_unique = 0.0
    total_pred_ci_unique = 0.0
    total_raw_slots = 0
    total_exact_oov_slots = 0
    total_ci_oov_slots = 0
    total_raw_dup_slots = 0
    total_exact_dup_slots = 0

    format_ok_count = 0
    think_tag_count = 0
    answer_tag_count = 0
    empty_exact_count = 0
    sample_has_dup_count = 0
    alpha_sorted_count = 0
    alpha_applicable_count = 0
    privileged_leak_count = 0

    sample_exact_oov_rates: list[float] = []
    faithfulness_vals: list[float] = []

    ddi_macro_sum = 0.0
    ddi_inter_pairs_total = 0
    ddi_all_pairs_total = 0
    gold_ddi_macro_sum = 0.0

    for gen_text, gold in zip(generations, gold_targets):
        parsed: ParsedGeneration = parse_generation(gen_text, vocab=vocab)

        if parsed.format_ok:
            format_ok_count += 1
        if parsed.has_think_tags:
            think_tag_count += 1
        if parsed.has_answer_tags:
            answer_tag_count += 1
        if check_privileged_leakage(parsed.think_text):
            privileged_leak_count += 1

        ex_m = compute_set_metrics_single(parsed.exact_unique_drugs, gold)
        ci_m = compute_set_metrics_single(parsed.ci_unique_drugs, gold)
        for k in sum_ex:
            sum_ex[k] += ex_m[k]
            sum_ci[k] += ci_m[k]

        total_gold_meds += ex_m["num_gold"]
        total_pred_exact_unique += ex_m["num_pred"]
        total_pred_ci_unique += ci_m["num_pred"]

        m_slots = len(parsed.raw_items)
        total_raw_slots += m_slots
        total_exact_oov_slots += len(parsed.exact_oov_items)
        total_ci_oov_slots += len(parsed.ci_oov_items)
        total_raw_dup_slots += parsed.raw_duplicate_count
        total_exact_dup_slots += parsed.exact_duplicate_count

        if len(parsed.exact_unique_drugs) == 0:
            empty_exact_count += 1
        if parsed.raw_duplicate_count > 0:
            sample_has_dup_count += 1
        if m_slots > 0:
            sample_exact_oov_rates.append(len(parsed.exact_oov_items) / m_slots)

        if len(parsed.exact_unique_drugs) >= 2:
            alpha_applicable_count += 1
            if parsed.exact_unique_drugs == sorted(parsed.exact_unique_drugs):
                alpha_sorted_count += 1
        elif len(parsed.exact_unique_drugs) == 1:
            alpha_applicable_count += 1
            alpha_sorted_count += 1

        faith = compute_faithfulness_single(parsed.think_text, parsed.exact_unique_drugs)
        if faith is not None:
            faithfulness_vals.append(faith)

        if ddi_matrix is not None:
            s_ddi, inter_p, tot_p = compute_ddi_rate_single(
                parsed.exact_unique_drugs, vocab.name2idx, ddi_matrix
            )
            ddi_macro_sum += s_ddi
            ddi_inter_pairs_total += inter_p
            ddi_all_pairs_total += tot_p

            g_ddi, _, _ = compute_ddi_rate_single(gold, vocab.name2idx, ddi_matrix)
            gold_ddi_macro_sum += g_ddi

    out: dict[str, Any] = {
        "num_samples": n,
        # Core Prescription Metrics (Exact Canonical Vocab Match)
        "jaccard": sum_ex["jaccard"] / n,
        "f1": sum_ex["f1"] / n,
        "precision": sum_ex["precision"] / n,
        "recall": sum_ex["recall"] / n,
        "avg_pred_meds": total_pred_exact_unique / n,
        "avg_gold_meds": total_gold_meds / n,
        "avg_raw_slots": total_raw_slots / n,
        # Case-Insensitive Reference Metrics (Isolates pure casing gap in 0-shot)
        "ci_jaccard": sum_ci["jaccard"] / n,
        "ci_f1": sum_ci["f1"] / n,
        "ci_precision": sum_ci["precision"] / n,
        "ci_recall": sum_ci["recall"] / n,
        "avg_ci_pred_meds": total_pred_ci_unique / n,
        # Format & Set Health
        "format_parse_rate": format_ok_count / n,
        "think_tag_rate": think_tag_count / n,
        "answer_tag_rate": answer_tag_count / n,
        "empty_rate": empty_exact_count / n,
        "oov_rate_slot_exact": (
            total_exact_oov_slots / total_raw_slots if total_raw_slots > 0 else 0.0
        ),
        "oov_rate_slot_case_insensitive": (
            total_ci_oov_slots / total_raw_slots if total_raw_slots > 0 else 0.0
        ),
        "oov_rate_sample_macro": (
            sum(sample_exact_oov_rates) / len(sample_exact_oov_rates)
            if sample_exact_oov_rates
            else 0.0
        ),
        "duplicate_rate_slot": (
            total_raw_dup_slots / total_raw_slots if total_raw_slots > 0 else 0.0
        ),
        "duplicate_rate_sample": sample_has_dup_count / n,
        "alphabetical_order_rate": (
            alpha_sorted_count / alpha_applicable_count if alpha_applicable_count > 0 else 0.0
        ),
        # Interpretability & Teacher Shortcut Hygiene
        "mention_faithfulness": (
            sum(faithfulness_vals) / len(faithfulness_vals) if faithfulness_vals else 0.0
        ),
        "privileged_leak_rate": privileged_leak_count / n,
    }

    if ddi_matrix is not None:
        out["ddi_rate"] = ddi_macro_sum / n
        out["ddi_rate_micro"] = (
            ddi_inter_pairs_total / ddi_all_pairs_total if ddi_all_pairs_total > 0 else 0.0
        )
        out["gold_ddi_rate"] = gold_ddi_macro_sum / n

    return out


@dataclass
class SampleOPSDDiagnostics:
    has_answer_span: bool
    num_tp_slots: int
    num_tp_seq_prob_inverted: int
    num_tp_first_tok_prob_inverted: int
    num_tp_first_tok_argmax_mismatch: int
    num_tp_inverted_union: int
    num_post_desync_tp_slots: int
    num_post_desync_tp_inverted_union: int
    has_missed_drugs: bool
    emitted_lex_last_gold: bool
    p_teacher_stop_seq: float | None
    p_teacher_stop_first_tok: float | None
    p_teacher_continue_semi: float | None
    premature_stop_agree_gt05: bool | None
    premature_stop_beats_semi: bool | None


@dataclass
class OPSDDiagnosticsSummary:
    num_samples: int
    num_valid_answer_spans: int
    total_tp_slots: int
    tp_seq_prob_inversion_rate: float
    tp_first_tok_prob_inversion_rate: float
    tp_first_tok_argmax_mismatch_rate: float
    tp_inversion_rate: float
    post_desync_tp_slots: int
    post_desync_tp_inversion_rate: float
    num_missed_drug_trajectories: int
    premature_stop_agreement_rate: float
    premature_stop_beats_semi_rate: float
    mean_p_teacher_stop_on_missed: float
    num_missed_with_lex_last_emitted: int
    premature_stop_rate_when_lex_last_emitted: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _extract_step_log_prob_and_argmax(
    step_logits: Any,
    target_tok_id: int,
    extra_tok_ids: Sequence[int] = (),
    frontier_token_ids: Sequence[int] | None = None,
) -> tuple[float, int, dict[int, float]]:
    """Extract `(log_p(target_tok_id), argmax_tok_id, {tok: p(tok)})` for one step."""
    if frontier_token_ids is not None:
        probs = calibrate_teacher_logits(step_logits, frontier_token_ids)
        if hasattr(probs, "argmax"):
            argmax_id = int(probs.argmax().item())
            p_tgt = float(probs[int(target_tok_id)].item())
            extra = {int(k): float(probs[int(k)].item()) for k in extra_tok_ids}
        else:
            p_tgt = float(probs[int(target_tok_id)])
            argmax_id = max(range(len(probs)), key=probs.__getitem__)
            extra = {int(k): float(probs[int(k)]) for k in extra_tok_ids}
        log_p_tgt = math.log(p_tgt) if p_tgt > 0.0 else -1e9
        return log_p_tgt, argmax_id, extra

    if hasattr(step_logits, "log_softmax"):
        import torch

        log_p = torch.log_softmax(step_logits.float(), dim=-1)
        argmax_id = int(log_p.argmax().item())
        log_p_tgt = float(log_p[int(target_tok_id)].item())
        extra = {int(k): float(torch.exp(log_p[int(k)]).item()) for k in extra_tok_ids}
        return log_p_tgt, argmax_id, extra

    vals = [float(x) for x in step_logits]
    m = max(vals)
    exps = [math.exp(v - m) for v in vals]
    z = sum(exps)
    log_z = m + math.log(z)
    argmax_id = max(range(len(vals)), key=vals.__getitem__)
    log_p_tgt = vals[int(target_tok_id)] - log_z
    extra = {int(k): exps[int(k)] / z for k in extra_tok_ids}
    return log_p_tgt, argmax_id, extra


def evaluate_opsd_sample_diagnostics(
    response_token_ids: Sequence[int],
    gold_drugs: Iterable[str],
    trie_index: DrugTrieIndex,
    student_resp_logits: Any,
    teacher_resp_logits: Any,
    use_trie_calibration: bool = False,
) -> SampleOPSDDiagnostics:
    """Measure TP-Inversion and Premature-STOP Agreement on one student trajectory.

    `student_resp_logits` and `teacher_resp_logits` have length `len(response_token_ids)`,
    where index `t` holds predictive logits `L[t]` for `response_token_ids[t]`.
    """
    gold_sorted = sorted({d.strip() for d in gold_drugs if d and d.strip()})
    walk: AnswerWalkResult = trie_index.walk_answer_tokens(response_token_ids, gold_sorted)

    if not walk.found_answer_span:
        return SampleOPSDDiagnostics(
            has_answer_span=False,
            num_tp_slots=0,
            num_tp_seq_prob_inverted=0,
            num_tp_first_tok_prob_inverted=0,
            num_tp_first_tok_argmax_mismatch=0,
            num_tp_inverted_union=0,
            num_post_desync_tp_slots=0,
            num_post_desync_tp_inverted_union=0,
            has_missed_drugs=len(gold_sorted) > 0,
            emitted_lex_last_gold=False,
            p_teacher_stop_seq=None,
            p_teacher_stop_first_tok=None,
            p_teacher_continue_semi=None,
            premature_stop_agree_gt05=None,
            premature_stop_beats_semi=None,
        )

    frontier_by_pos = {
        sf.tok_pos: sf.frontier_token_ids
        for sf in walk.step_frontiers
        if sf.weight_mask > 0.0 and len(sf.frontier_token_ids) > 0
    }

    # 1. Evaluate every first-occurrence TP slot
    num_tp = 0
    num_seq_inv = 0
    num_ft_inv = 0
    num_ft_argmax_mis = 0
    num_union_inv = 0
    num_desync_tp = 0
    num_desync_union_inv = 0

    still_synced_with_lex = True
    for slot_pos, slot in enumerate(walk.slots):
        expected_lex_drug = gold_sorted[slot_pos] if slot_pos < len(gold_sorted) else None
        if slot.matched_drug != expected_lex_drug:
            still_synced_with_lex = False

        if slot.kind != "tp_first":
            continue

        num_tp += 1
        s_tok, e_tok = slot.start_tok, slot.end_tok
        stu_seq_logp = 0.0
        tea_seq_logp = 0.0
        ft_stu_logp = 0.0
        ft_tea_logp = 0.0
        ft_tea_argmax = -1

        for t in range(s_tok, e_tok):
            y_t = int(response_token_ids[t])
            s_lp, _, _ = _extract_step_log_prob_and_argmax(student_resp_logits[t], y_t)
            f_ids = frontier_by_pos.get(t) if use_trie_calibration else None
            t_lp, t_arg, _ = _extract_step_log_prob_and_argmax(
                teacher_resp_logits[t],
                y_t,
                frontier_token_ids=f_ids,
            )
            stu_seq_logp += s_lp
            tea_seq_logp += t_lp
            if t == s_tok:
                ft_stu_logp = s_lp
                ft_tea_logp = t_lp
                ft_tea_argmax = t_arg

        seq_inv = tea_seq_logp < stu_seq_logp
        ft_inv = ft_tea_logp < ft_stu_logp
        ft_mis = ft_tea_argmax != int(response_token_ids[s_tok])
        union_inv = seq_inv or ft_mis

        if seq_inv:
            num_seq_inv += 1
        if ft_inv:
            num_ft_inv += 1
        if ft_mis:
            num_ft_argmax_mis += 1
        if union_inv:
            num_union_inv += 1

        if not still_synced_with_lex:
            num_desync_tp += 1
            if union_inv:
                num_desync_union_inv += 1

    # 2. Evaluate Premature-STOP Agreement at `</answer>` when `Y_miss != empty`
    has_missed = len(walk.remaining_missed_drugs) > 0
    lex_last_gold = gold_sorted[-1] if gold_sorted else None
    emitted_lex_last = (
        lex_last_gold in set(walk.completed_tp_drugs) if lex_last_gold is not None else False
    )

    p_stop_seq: float | None = None
    p_stop_ft: float | None = None
    p_cont_semi: float | None = None
    agree_gt05: bool | None = None
    beats_semi: bool | None = None

    c_tok = walk.answer_close_start_tok
    c_end = walk.answer_close_end_tok
    if has_missed and c_tok is not None and c_end is not None and c_tok < len(response_token_ids):
        # At `c_tok`, measure teacher probability on `</answer>` vs `;`
        end_first_id = trie_index.end_answer_token_ids[0]
        semi_id = trie_index.semi_token_id
        f_ids_c = frontier_by_pos.get(c_tok) if use_trie_calibration else None

        y_c0 = int(response_token_ids[c_tok])
        lp_c0, _, extra_p = _extract_step_log_prob_and_argmax(
            teacher_resp_logits[c_tok],
            y_c0,
            extra_tok_ids=(end_first_id, semi_id),
            frontier_token_ids=f_ids_c,
        )
        p_stop_ft = extra_p[end_first_id]
        p_cont_semi = extra_p[semi_id]

        # Full `</answer>` sequence probability along `[c_tok, c_end)`
        if use_trie_calibration and f_ids_c is not None and y_c0 not in f_ids_c:
            p_stop_seq = 0.0
        else:
            total_close_lp = lp_c0
            for t in range(c_tok + 1, min(c_end, len(response_token_ids))):
                y_t = int(response_token_ids[t])
                lp_t, _, _ = _extract_step_log_prob_and_argmax(teacher_resp_logits[t], y_t)
                total_close_lp += lp_t
            p_stop_seq = math.exp(max(-50.0, min(0.0, total_close_lp)))

        agree_gt05 = p_stop_seq > 0.5
        beats_semi = p_stop_ft > p_cont_semi

    return SampleOPSDDiagnostics(
        has_answer_span=True,
        num_tp_slots=num_tp,
        num_tp_seq_prob_inverted=num_seq_inv,
        num_tp_first_tok_prob_inverted=num_ft_inv,
        num_tp_first_tok_argmax_mismatch=num_ft_argmax_mis,
        num_tp_inverted_union=num_union_inv,
        num_post_desync_tp_slots=num_desync_tp,
        num_post_desync_tp_inverted_union=num_desync_union_inv,
        has_missed_drugs=has_missed,
        emitted_lex_last_gold=emitted_lex_last,
        p_teacher_stop_seq=p_stop_seq,
        p_teacher_stop_first_tok=p_stop_ft,
        p_teacher_continue_semi=p_cont_semi,
        premature_stop_agree_gt05=agree_gt05,
        premature_stop_beats_semi=beats_semi,
    )


def aggregate_opsd_diagnostics(
    samples: Sequence[SampleOPSDDiagnostics],
) -> OPSDDiagnosticsSummary:
    n = len(samples)
    valid_spans = sum(1 for s in samples if s.has_answer_span)
    tot_tp = sum(s.num_tp_slots for s in samples)
    tot_seq_inv = sum(s.num_tp_seq_prob_inverted for s in samples)
    tot_ft_inv = sum(s.num_tp_first_tok_prob_inverted for s in samples)
    tot_ft_mis = sum(s.num_tp_first_tok_argmax_mismatch for s in samples)
    tot_union = sum(s.num_tp_inverted_union for s in samples)
    tot_desync_tp = sum(s.num_post_desync_tp_slots for s in samples)
    tot_desync_inv = sum(s.num_post_desync_tp_inverted_union for s in samples)

    missed_eval = [
        s for s in samples if s.has_answer_span and s.has_missed_drugs and s.p_teacher_stop_seq is not None
    ]
    n_missed = len(missed_eval)
    n_agree = sum(1 for s in missed_eval if s.premature_stop_agree_gt05)
    n_beats = sum(1 for s in missed_eval if s.premature_stop_beats_semi)
    mean_p_stop = (
        sum(float(s.p_teacher_stop_seq or 0.0) for s in missed_eval) / n_missed
        if n_missed > 0
        else 0.0
    )

    missed_lex_last = [s for s in missed_eval if s.emitted_lex_last_gold]
    n_missed_last = len(missed_lex_last)
    n_agree_last = sum(1 for s in missed_lex_last if s.premature_stop_agree_gt05)

    return OPSDDiagnosticsSummary(
        num_samples=n,
        num_valid_answer_spans=valid_spans,
        total_tp_slots=tot_tp,
        tp_seq_prob_inversion_rate=tot_seq_inv / tot_tp if tot_tp > 0 else 0.0,
        tp_first_tok_prob_inversion_rate=tot_ft_inv / tot_tp if tot_tp > 0 else 0.0,
        tp_first_tok_argmax_mismatch_rate=tot_ft_mis / tot_tp if tot_tp > 0 else 0.0,
        tp_inversion_rate=tot_union / tot_tp if tot_tp > 0 else 0.0,
        post_desync_tp_slots=tot_desync_tp,
        post_desync_tp_inversion_rate=(
            tot_desync_inv / tot_desync_tp if tot_desync_tp > 0 else 0.0
        ),
        num_missed_drug_trajectories=n_missed,
        premature_stop_agreement_rate=n_agree / n_missed if n_missed > 0 else 0.0,
        premature_stop_beats_semi_rate=n_beats / n_missed if n_missed > 0 else 0.0,
        mean_p_teacher_stop_on_missed=mean_p_stop,
        num_missed_with_lex_last_emitted=n_missed_last,
        premature_stop_rate_when_lex_last_emitted=(
            n_agree_last / n_missed_last if n_missed_last > 0 else 0.0
        ),
    )
