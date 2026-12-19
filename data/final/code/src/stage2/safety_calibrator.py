"""Stage 2 Multi-Objective Clinical Safety Reward & Confidence-Weighted DDI Calibrator.

Strictly isolated to Stage 2 (`s2-v1.0+`), never imported or used by Stage 1 (`Set-OPSD`).
Uses the static DrugBank pharmacological interaction matrix `meta/ddi_A_final.pkl`
(explicitly designated for Stage 2 & evaluation in `docs/stage1_set_opsd_design.md` §1)
to optimize the clinical Efficacy (Jaccard / F1) vs. Safety (DDI <= target) Pareto frontier.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from src.eval.metrics import compute_ddi_rate_single, compute_set_metrics_single


def compute_safe_grpo_reward(
    pred_drugs: Sequence[str],
    gold_drugs: Sequence[str],
    format_ok: bool,
    name2idx: Mapping[str, int],
    ddi_matrix: Any,
    ddi_target: float = 0.085,
    lambda_hinge: float = 1.5,
    lambda_linear: float = 0.35,
) -> dict[str, float]:
    """Compute Stage 2 multi-objective reward balancing Jaccard/F1 against DDI safety."""
    if not format_ok or len(pred_drugs) == 0:
        return {
            "reward": -0.5,
            "jaccard": 0.0,
            "f1": 0.0,
            "ddi_rate": 0.0,
        }

    set_m = compute_set_metrics_single(pred_drugs, gold_drugs)
    ddi_rate, _, _ = compute_ddi_rate_single(pred_drugs, name2idx, ddi_matrix)

    efficacy = set_m["jaccard"] + 0.25 * set_m["f1"]
    hinge_pen = lambda_hinge * max(0.0, ddi_rate - ddi_target)
    lin_pen = lambda_linear * ddi_rate
    reward = efficacy - hinge_pen - lin_pen

    return {
        "reward": float(reward),
        "jaccard": float(set_m["jaccard"]),
        "f1": float(set_m["f1"]),
        "ddi_rate": float(ddi_rate),
    }


def calibrate_prescription_safety(
    ordered_unique_drugs: Sequence[str],
    drug_confidences: Mapping[str, float] | None,
    name2idx: Mapping[str, int],
    ddi_matrix: Any,
    ddi_ceiling: float = 0.095,
    min_keep_drugs: int = 4,
    max_prune_fraction: float = 0.35,
) -> list[str]:
    """Prune high-conflict, low-confidence peripheral drugs when `DDI(S) > ddi_ceiling`.

    At each greedy step while `DDI(S) > ddi_ceiling`:
      - Identifies every drug `d in S` involved in `deg_S(d) >= 1` DDI pairs within `S`.
      - Computes marginal safety-efficiency score `conflict_ratio(d) = deg_S(d) / conf_weight(d)`,
        removing the lowest-confidence, highest-degree interaction hub first.
      - Respects `min_keep_drugs` and `max_prune_fraction` so core clinical coverage stays intact.
    """
    current = list(dict.fromkeys(d.strip() for d in ordered_unique_drugs if d and d.strip()))
    n_init = len(current)
    if n_init < 2:
        return current

    min_allowed = max(min_keep_drugs, int(round(n_init * (1.0 - max_prune_fraction))))

    while len(current) > min_allowed:
        ddi_rate, inter_pairs, _ = compute_ddi_rate_single(current, name2idx, ddi_matrix)
        if ddi_rate <= ddi_ceiling or inter_pairs == 0:
            break

        # Compute per-drug interaction degree within `current`
        idxs = [name2idx.get(d) for d in current]
        degrees = [0] * len(current)
        for i in range(len(current)):
            ii = idxs[i]
            if ii is None:
                continue
            row = ddi_matrix[ii]
            for j in range(i + 1, len(current)):
                jj = idxs[j]
                if jj is not None and float(row[jj]) > 0.0:
                    degrees[i] += 1
                    degrees[j] += 1

        best_remove_pos: int | None = None
        best_remove_score = -1.0
        for pos, (drug, deg) in enumerate(zip(current, degrees)):
            if deg <= 0:
                continue
            # Higher confidence -> higher `conf_w` -> LESS likely to be pruned
            if drug_confidences is not None and drug in drug_confidences:
                # Map log-prob confidence (in [-5, 0]) into positive weight in [0.15, 1.0]
                lp = max(-6.0, min(0.0, float(drug_confidences[drug])))
                conf_w = max(0.15, 1.0 + lp / 7.0)
            else:
                # Slight tie-break preserving earlier high-priority predictions
                conf_w = 1.0 - 0.01 * (pos / max(1, len(current)))

            score = float(deg) / conf_w
            if score > best_remove_score:
                best_remove_score = score
                best_remove_pos = pos

        if best_remove_pos is None:
            break
        current.pop(best_remove_pos)

    return current
