"""Stage 2 Differentiable Expected-DDI Loss & Lagrangian Safe-Pareto Set Decoder.

Strictly isolated to Stage 2 (`s2-v1.0+`) — NEVER imported or called in Stage 1 (`s1-*`).
Combines:
  1. Differentiable Expected Pairwise DDI Rate loss `L_ExpDDI(p, A_ddi)` + KL anchor to Stage 1
     for end-to-end Stage 2 safety policy fine-tuning;
  2. Incremental O(|C| * K) Forward-Backward + 1-Swap Safe-Pareto Expected-Jaccard Optimizer
     maximizing `E_hat[Jaccard(S, Y)] - mu_soft * DDI(S) - mu_hard * max(0, DDI(S) - tau_ddi)`.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from src.stage2.safety_calibrator import calibrate_prescription_safety


def safe_pareto_set_select(
    probs: Sequence[float],
    meds_list: Sequence[str],
    name2idx: Mapping[str, int],
    ddi_matrix: Any,
    power_gamma: float = 1.0,
    prob_scale: float = 1.0,
    ddi_target: float = 0.085,
    ddi_hard_ceiling: float = 0.095,
    mu_soft: float = 0.16,
    mu_hard: float = 2.4,
    cand_pool_size: int = 48,
    min_k: int = 1,
    max_k: int = 38,
) -> list[str]:
    """Select prescription set maximizing Expected Jaccard under DDI safety constraints.

    Strictly Stage 2 only (`s2-v1.0+`). Returns canonical alphabetically sorted drug names.
    """
    m = len(probs)
    if m == 0 or len(meds_list) != m:
        return []

    q_vals: list[float] = []
    total_q = 0.0
    for p in probs:
        pc = max(0.0, min(1.0, float(p) * prob_scale))
        qv = pc**power_gamma if power_gamma != 1.0 else pc
        q_vals.append(qv)
        total_q += qv

    ranked = sorted(range(m), key=lambda i: (-q_vals[i], i))
    c_size = min(cand_pool_size, m)
    cand_med_pos = ranked[:c_size]

    # Map candidate positions `0..c_size-1` to DDI adjacency rows over `cand_med_pos`
    cand_ddi_idxs = [name2idx.get(meds_list[pos]) for pos in cand_med_pos]
    adj: list[list[int]] = [[0] * c_size for _ in range(c_size)]
    for i in range(c_size):
        di = cand_ddi_idxs[i]
        if di is None:
            continue
        row = ddi_matrix[di]
        for j in range(i + 1, c_size):
            dj = cand_ddi_idxs[j]
            if dj is not None and float(row[dj]) > 0.0:
                adj[i][j] = 1
                adj[j][i] = 1

    cand_q = [q_vals[pos] for pos in cand_med_pos]

    def eval_utility(k_cnt: int, sum_q_in: float, ddi_pairs_in: int) -> float:
        denom = float(k_cnt) + (total_q - sum_q_in)
        ej = sum_q_in / denom if denom > 1e-8 else 0.0
        if k_cnt >= 2:
            tot_pairs = k_cnt * (k_cnt - 1) // 2
            ddi_r = ddi_pairs_in / float(tot_pairs)
        else:
            ddi_r = 0.0
        over = ddi_r - ddi_target
        pen = mu_soft * ddi_r + (mu_hard * over if over > 0.0 else 0.0)
        return ej - pen

    # 1. Greedy forward Safe-Pareto trajectory
    upper_k = max(min_k, min(max_k, c_size))
    in_set = [False] * c_size
    selected_c: list[int] = [0]
    in_set[0] = True
    cur_sum_q = cand_q[0]
    cur_ddi_pairs = 0

    best_snapshot = list(selected_c)
    best_u = eval_utility(1, cur_sum_q, 0) if min_k <= 1 else -1e9

    for step_k in range(2, upper_k + 1):
        best_next = -1
        best_next_u = -1e9
        best_next_pairs = 0
        for c in range(c_size):
            if in_set[c]:
                continue
            add_pairs = 0
            row_c = adj[c]
            for s in selected_c:
                add_pairs += row_c[s]
            cand_u = eval_utility(step_k, cur_sum_q + cand_q[c], cur_ddi_pairs + add_pairs)
            if cand_u > best_next_u:
                best_next_u = cand_u
                best_next = c
                best_next_pairs = cur_ddi_pairs + add_pairs

        if best_next < 0:
            break
        in_set[best_next] = True
        selected_c.append(best_next)
        cur_sum_q += cand_q[best_next]
        cur_ddi_pairs = best_next_pairs

        if step_k >= min_k and best_next_u > best_u:
            best_u = best_next_u
            best_snapshot = list(selected_c)

    # 2. Local 1-remove & 1-swap refinement on `best_snapshot`
    cur_set = list(best_snapshot)
    in_cur = [False] * c_size
    for c in cur_set:
        in_cur[c] = True
    cur_sum_q = sum(cand_q[c] for c in cur_set)
    cur_ddi_pairs = 0
    for idx_a in range(len(cur_set)):
        ra = adj[cur_set[idx_a]]
        for idx_b in range(idx_a + 1, len(cur_set)):
            cur_ddi_pairs += ra[cur_set[idx_b]]
    cur_u = eval_utility(len(cur_set), cur_sum_q, cur_ddi_pairs)

    for _ in range(8):
        improved = False
        k_now = len(cur_set)

        # Try 1-swap (`out_c` in `cur_set` -> `in_c` not in `cur_set`)
        best_swap: tuple[int, int, float, int, float] | None = None
        best_swap_u = cur_u + 1e-6
        for pos_out, out_c in enumerate(cur_set):
            deg_out = sum(adj[out_c][other] for other in cur_set if other != out_c)
            base_q = cur_sum_q - cand_q[out_c]
            base_pairs = cur_ddi_pairs - deg_out

            for in_c in range(c_size):
                if in_cur[in_c]:
                    continue
                deg_in = sum(adj[in_c][other] for other in cur_set if other != out_c)
                new_q = base_q + cand_q[in_c]
                new_pairs = base_pairs + deg_in
                u_try = eval_utility(k_now, new_q, new_pairs)
                if u_try > best_swap_u:
                    best_swap_u = u_try
                    best_swap = (pos_out, in_c, new_q, new_pairs, u_try)

        if best_swap is not None:
            pos_out, in_c, new_q, new_pairs, u_try = best_swap
            out_c = cur_set[pos_out]
            in_cur[out_c] = False
            in_cur[in_c] = True
            cur_set[pos_out] = in_c
            cur_sum_q = new_q
            cur_ddi_pairs = new_pairs
            cur_u = u_try
            improved = True

        # Try 1-remove if `len(cur_set) > min_k`
        if len(cur_set) > max(1, min_k):
            best_rem: tuple[int, float, int, float] | None = None
            best_rem_u = cur_u + 1e-6
            for pos_out, out_c in enumerate(cur_set):
                deg_out = sum(adj[out_c][other] for other in cur_set if other != out_c)
                new_q = cur_sum_q - cand_q[out_c]
                new_pairs = cur_ddi_pairs - deg_out
                u_try = eval_utility(len(cur_set) - 1, new_q, new_pairs)
                if u_try > best_rem_u:
                    best_rem_u = u_try
                    best_rem = (pos_out, new_q, new_pairs, u_try)
            if best_rem is not None:
                pos_out, new_q, new_pairs, u_try = best_rem
                out_c = cur_set.pop(pos_out)
                in_cur[out_c] = False
                cur_sum_q = new_q
                cur_ddi_pairs = new_pairs
                cur_u = u_try
                improved = True

        if not improved:
            break

    chosen_drugs = [meds_list[cand_med_pos[c]] for c in cur_set]
    conf_map = {
        meds_list[cand_med_pos[c]]: float(max(-6.0, min(0.0, (cand_q[c] - 1.0) * 5.0)))
        for c in cur_set
    }
    safe_drugs = calibrate_prescription_safety(
        ordered_unique_drugs=chosen_drugs,
        drug_confidences=conf_map,
        name2idx=name2idx,
        ddi_matrix=ddi_matrix,
        ddi_ceiling=ddi_hard_ceiling,
        min_keep_drugs=max(2, min_k),
        max_prune_fraction=0.40,
    )
    safe_drugs.sort()
    return safe_drugs


def swap_dilute_safe_pareto_select(
    probs: Sequence[float],
    meds_list: Sequence[str],
    name2idx: Mapping[str, int],
    ddi_matrix: Any,
    power_gamma: float = 1.10,
    prob_scale: float = 1.06,
    lam_ddi: float = 0.16,
    max_patient_ddi: float = 0.140,
    hard_pen: float = 2.8,
    cand_pool_size: int = 64,
    min_k: int = 2,
    max_k: int = 34,
) -> list[str]:
    """O(|C| * K) Incremental Swap-Dilute-Prune Safe-Pareto Set Optimizer (Stage 2 only).

    Initializes at the Bayes-optimal Stage 1 Expected-Jaccard top-k* set, then performs
    exact O(1)-delta 1-swap, 1-add (zero-conflict denominator dilution), and 1-remove
    local search maximizing `E_hat[Jaccard(S, Y)] - lam_ddi * DDI(S) - hard_pen * max(0, DDI(S) - max_patient_ddi)`.
    """
    m = len(probs)
    if m == 0 or len(meds_list) != m:
        return []

    q_vals: list[float] = []
    tot_q = 0.0
    for p in probs:
        pc = max(0.0, min(1.0, float(p) * prob_scale))
        qv = pc**power_gamma if power_gamma != 1.0 else pc
        q_vals.append(qv)
        tot_q += qv

    ranked = sorted(range(m), key=lambda i: (-q_vals[i], i))
    c_sz = min(cand_pool_size, m)
    cand_med_pos = ranked[:c_sz]
    cand_q = [q_vals[pos] for pos in cand_med_pos]

    cand_ddi_idxs = [name2idx.get(meds_list[pos]) for pos in cand_med_pos]
    adj: list[list[int]] = [[0] * c_sz for _ in range(c_sz)]
    for i in range(c_sz):
        di = cand_ddi_idxs[i]
        if di is None:
            continue
        row = ddi_matrix[di]
        for j in range(i + 1, c_sz):
            dj = cand_ddi_idxs[j]
            if dj is not None and float(row[dj]) > 0.0:
                adj[i][j] = 1
                adj[j][i] = 1

    # Stage 1 GFM Expected-Jaccard initial set `0..k0-1`
    upper_init = max(min_k, min(max_k, c_sz))
    best_k0 = min_k
    best_ej0 = -1.0
    cum_q = 0.0
    for k in range(1, upper_init + 1):
        cum_q += cand_q[k - 1]
        if k < min_k:
            continue
        ej = cum_q / max(1e-8, float(k) + tot_q - cum_q)
        if ej > best_ej0:
            best_ej0 = ej
            best_k0 = k

    cur = list(range(best_k0))
    in_set = [False] * c_sz
    for u in cur:
        in_set[u] = True
    cur_sum_q = sum(cand_q[u] for u in cur)
    cur_pairs = 0
    for a_i in range(len(cur)):
        ra = adj[cur[a_i]]
        for b_i in range(a_i + 1, len(cur)):
            cur_pairs += ra[cur[b_i]]

    def score_state(k_cnt: int, sq: float, pairs: int) -> float:
        jh = sq / max(1e-8, float(k_cnt) + tot_q - sq)
        ddi_r = (pairs / float(k_cnt * (k_cnt - 1) // 2)) if k_cnt >= 2 else 0.0
        over = ddi_r - max_patient_ddi
        return jh - lam_ddi * ddi_r - (hard_pen * over if over > 0.0 else 0.0)

    cur_u = score_state(len(cur), cur_sum_q, cur_pairs)

    for _ in range(16):
        k_now = len(cur)
        deg = [0] * c_sz
        for u in range(c_sz):
            ru = adj[u]
            d_u = 0
            for s in cur:
                d_u += ru[s]
            deg[u] = d_u

        best_move: tuple[str, int, int, float, int, float] | None = None
        best_u = cur_u + 1e-7

        # 1-Swap (`pos_o` -> `c_in`)
        for pos_o, s_out in enumerate(cur):
            base_q = cur_sum_q - cand_q[s_out]
            base_p = cur_pairs - deg[s_out]
            r_out = adj[s_out]
            for c_in in range(c_sz):
                if in_set[c_in]:
                    continue
                nq = base_q + cand_q[c_in]
                npairs = base_p + deg[c_in] - r_out[c_in]
                u_try = score_state(k_now, nq, npairs)
                if u_try > best_u:
                    best_u = u_try
                    best_move = ("swap", pos_o, c_in, nq, npairs, u_try)

        # 1-Remove (`pos_o`)
        if k_now > min_k:
            for pos_o, s_out in enumerate(cur):
                nq = cur_sum_q - cand_q[s_out]
                npairs = cur_pairs - deg[s_out]
                u_try = score_state(k_now - 1, nq, npairs)
                if u_try > best_u:
                    best_u = u_try
                    best_move = ("rem", pos_o, -1, nq, npairs, u_try)

        # 1-Add (`c_in`)
        if k_now < max_k:
            for c_in in range(min(c_sz, 40)):
                if in_set[c_in]:
                    continue
                nq = cur_sum_q + cand_q[c_in]
                npairs = cur_pairs + deg[c_in]
                u_try = score_state(k_now + 1, nq, npairs)
                if u_try > best_u:
                    best_u = u_try
                    best_move = ("add", -1, c_in, nq, npairs, u_try)

        if best_move is None:
            break
        kind, pos_o, c_in, nq, npairs, u_new = best_move
        if kind == "swap":
            s_out = cur[pos_o]
            in_set[s_out] = False
            in_set[c_in] = True
            cur[pos_o] = c_in
        elif kind == "rem":
            s_out = cur.pop(pos_o)
            in_set[s_out] = False
        elif kind == "add":
            in_set[c_in] = True
            cur.append(c_in)
        cur_sum_q = nq
        cur_pairs = npairs
        cur_u = u_new

    out_drugs = [meds_list[cand_med_pos[u]] for u in cur]
    out_drugs.sort()
    return out_drugs


try:
    import torch
    import torch.nn.functional as F

    def compute_expected_ddi_loss(
        probs: torch.Tensor,
        ddi_adj: torch.Tensor,
        ddi_hinge_target: float = 0.075,
        hinge_weight: float = 2.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Differentiable Expected Pairwise DDI Rate + Hinge Safety Penalty.

        `probs`: `[B, M]` in `(0, 1)`
        `ddi_adj`: `[M, M]` symmetric zero-diagonal `{0, 1}` interaction matrix
        Returns `(total_ddi_loss, mean_expected_ddi_rate)`.
        """
        p = probs.float()
        inter_num = ((p @ ddi_adj) * p).sum(dim=-1)  # 2 * E[# interacting pairs]
        sum_p = p.sum(dim=-1)
        sum_p2 = (p * p).sum(dim=-1)
        pair_denom = (sum_p * sum_p - sum_p2).clamp(min=1.0)  # 2 * E[# total pairs]
        exp_ddi = inter_num / pair_denom
        hinge = F.relu(exp_ddi - ddi_hinge_target)
        total = exp_ddi.mean() + hinge_weight * hinge.mean()
        return total, exp_ddi.mean()

    def compute_bernoulli_kl_anchor(
        logits_s2: torch.Tensor,
        logits_s1_ref: torch.Tensor,
    ) -> torch.Tensor:
        """Per-drug Bernoulli KL divergence `D_KL(p_S2 || p_S1)` anchoring Stage 2 to Stage 1."""
        p2 = torch.sigmoid(logits_s2.float()).clamp(1e-6, 1.0 - 1e-6)
        p1 = torch.sigmoid(logits_s1_ref.detach().float()).clamp(1e-6, 1.0 - 1e-6)
        kl = p2 * torch.log(p2 / p1) + (1.0 - p2) * torch.log((1.0 - p2) / (1.0 - p1))
        return kl.mean()

except ImportError:
    pass
