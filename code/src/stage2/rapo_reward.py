"""Pure Autoregressive Stage 2 RAPO Reward Engine (`rapo_core` & `formal_rapo`).

Supports two strictly single-head autoregressive RL modes:
  1. `rapo_core`:
     Pure Efficacy (`Jaccard + F1`) vs. Hinged DDI Safety (`max(0, DDI - ddi_target)`)
     with anti-collapse short-regimen protection and OOV/duplicate penalties.
  2. `formal_rapo` (Full Upgraded RES-MR Set-RAPO):
     Preserves ALL 4 original RES-MR RAPO reward components + personalized risk boundary
     `B_p` + dynamic accuracy-gated `rho(J_bar_G, tau(t))` + safe-exempt top-k high-risk
     suppression + risk-margin asymmetric reward clipping, while replacing the unstable
     4-way separate Z-score with unified scalar synthesis before single group standardization:
       - `R_acc`: `w_jaccard * Jaccard + w_f1 * F1`
       - `R_eff`: DFD semantic efficacy alignment `mean_d cos(e_d^eff, v_pos)`
       - `C_ddi`: Hinged DDI penalty `lambda_ddi_hinge * max(0, DDI - ddi_target) + lambda_ddi_soft * DDI`
       - `C_risk`: Personalized risk boundary violation `max_d ReLU(cos(e_d^risk, v_neg) - B_p)`
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
from typing import Any, Sequence

from src.eval.metrics import compute_ddi_rate_single, compute_set_metrics_single
from src.format.parser import MedVocab, parse_generation


@dataclass
class RAPORewardConfig:
    mode: str = "rapo_core"  # "rapo_core" | "formal_rapo"
    w_jaccard: float = 0.75
    w_f1: float = 0.25
    lambda_acc: float = 1.00
    lambda_eff: float = 0.20
    ddi_target: float = 0.085
    lambda_ddi_hinge: float = 1.25
    lambda_ddi_soft: float = 0.08
    lambda_oov: float = 0.15
    lambda_dup: float = 0.15
    alpha_order_bonus: float = 0.015
    invalid_format_reward: float = -0.60
    min_ratio_vs_gold: float = 0.35
    under_prescribe_pen: float = 0.12
    # Formal RAPO dynamic gating, personalized risk boundary, and top-k / clipping parameters
    lambda_risk: float = 0.35
    gamma_rho: float = 8.0
    rho_min: float = 0.20
    rho_max: float = 0.70
    tau0: float = 0.25
    tau1: float = 0.29
    tau_warmup_steps: int = 120
    default_risk_boundary: float = 0.45
    topk_risky_frac: float = 0.125
    topk_ddi_trigger: float = 0.11
    topk_risk_trigger: float = 0.05
    topk_risky_penalty_scale: float = 0.50
    adv_clip: float = 3.0
    asymmetric_reward_clipping: bool = True  # Eq. (19); disable for w/o Clipping
    # Eq. (19): safe (s) / otherwise (o), upper (u) / lower (d), in units of group std.
    lambda_su: float = 2.5
    lambda_sd: float = 1.5
    lambda_ou: float = 1.2
    lambda_od: float = 2.5


class DrugRiskVectorCache:
    """CPU/NumPy-friendly reader for dual-factor (`eff` + `risk`) 128-dim drug caches."""

    def __init__(self, cache_path: str | None = None, risk_dim: int = 128) -> None:
        self.risk_dim = risk_dim
        self.risk_vecs: dict[str, list[float]] = {}
        self.eff_vecs: dict[str, list[float]] = {}
        self.meta: dict[str, Any] = {}
        if cache_path and os.path.exists(cache_path):
            import torch

            obj = torch.load(cache_path, map_location="cpu")
            self.meta = obj.get("meta", {}) if isinstance(obj, dict) else {}
            for dst, src_key in [(self.risk_vecs, "risk"), (self.eff_vecs, "eff")]:
                raw_map = obj.get(src_key, {}) if isinstance(obj, dict) else {}
                for k, v in raw_map.items():
                    key = str(k).strip().lower()
                    t = v.detach().float().view(-1)
                    norm = float(torch.linalg.norm(t).item())
                    if norm > 1e-8:
                        t = t / norm
                    dst[key] = t.tolist()

    @staticmethod
    def _normalize_vec(vec: Sequence[float]) -> list[float]:
        s = sum(float(x) * float(x) for x in vec)
        if s <= 1e-12:
            return [0.0 for _ in vec]
        inv = 1.0 / math.sqrt(s)
        return [float(x) * inv for x in vec]

    def _mean_normalized(self, drugs: Sequence[str] | None, bank: dict[str, list[float]]) -> list[float] | None:
        if not drugs or not bank:
            return None
        matched = [bank[d.strip().lower()] for d in drugs if d and d.strip().lower() in bank]
        if not matched:
            return None
        dim = len(matched[0])
        acc = [0.0] * dim
        for vec in matched:
            for i, x in enumerate(vec):
                acc[i] += x
        inv_n = 1.0 / float(len(matched))
        mean_v = [x * inv_n for x in acc]
        normed = self._normalize_vec(mean_v)
        if sum(abs(x) for x in normed) <= 1e-8:
            return None
        return normed

    def extract_patient_v_pos(
        self,
        cond_vec: Sequence[float] | None,
        rag_positive: Sequence[str] | None = None,
    ) -> list[float] | None:
        # Prefer same-space prototype computed from `eff_vecs[rag_positive]` when available
        if rag_positive and self.eff_vecs:
            proto = self._mean_normalized(rag_positive, self.eff_vecs)
            if proto is not None:
                return proto
        if not cond_vec:
            return None
        vals = [float(x) for x in cond_vec]
        if len(vals) >= self.risk_dim:
            raw = vals[: self.risk_dim]
        else:
            raw = vals + [0.0] * (self.risk_dim - len(vals))
        normed = self._normalize_vec(raw)
        if sum(abs(x) for x in normed) <= 1e-8:
            return None
        return normed

    def extract_patient_v_neg(
        self,
        cond_vec: Sequence[float] | None,
        rag_negative: Sequence[str] | None = None,
    ) -> list[float] | None:
        # Prefer same-space prototype computed from `risk_vecs[rag_negative]` when available
        if rag_negative and self.risk_vecs:
            proto = self._mean_normalized(rag_negative, self.risk_vecs)
            if proto is not None:
                return proto
        if not cond_vec:
            return None
        vals = [float(x) for x in cond_vec]
        if len(vals) >= 2 * self.risk_dim:
            raw = vals[self.risk_dim : 2 * self.risk_dim]
        elif len(vals) >= self.risk_dim:
            raw = vals[: self.risk_dim]
        else:
            raw = vals + [0.0] * (self.risk_dim - len(vals))
        normed = self._normalize_vec(raw)
        if sum(abs(x) for x in normed) <= 1e-8:
            return None
        return normed

    def compute_patient_eff_reward(
        self,
        drugs: Sequence[str],
        cond_vec: Sequence[float] | None,
        rag_positive: Sequence[str] | None = None,
    ) -> float:
        """Return mean cosine efficacy alignment against patient `v_pos`."""
        if not drugs or not self.eff_vecs:
            return 0.0
        v_pos = self.extract_patient_v_pos(cond_vec, rag_positive=rag_positive)
        if v_pos is None:
            return 0.0

        sims: list[float] = []
        for d in drugs:
            dv = self.eff_vecs.get(d.strip().lower())
            if dv is None or len(dv) != len(v_pos):
                continue
            sims.append(sum(a * b for a, b in zip(dv, v_pos)))
        if not sims:
            return 0.0
        mean_sim = sum(sims) / float(len(sims))
        return float(max(-0.5, min(1.0, mean_sim)))

    def compute_patient_risk_cost(
        self,
        drugs: Sequence[str],
        cond_vec: Sequence[float] | None,
        risk_boundary: float,
        rag_negative: Sequence[str] | None = None,
    ) -> tuple[float, float]:
        """Return `(hinge_risk_cost, max_cosine_risk)` against patient `v_neg`."""
        if not drugs or not self.risk_vecs:
            return 0.0, 0.0
        v_neg = self.extract_patient_v_neg(cond_vec, rag_negative=rag_negative)
        if v_neg is None:
            return 0.0, 0.0

        max_sim = -1.0
        for d in drugs:
            dv = self.risk_vecs.get(d.strip().lower())
            if dv is None or len(dv) != len(v_neg):
                continue
            sim = sum(a * b for a, b in zip(dv, v_neg))
            if sim > max_sim:
                max_sim = sim

        if max_sim < -0.99:
            return 0.0, 0.0
        cost = max(0.0, max_sim - float(risk_boundary))
        return float(cost), float(max_sim)


def compute_tau(step: int, cfg: RAPORewardConfig) -> float:
    if cfg.tau_warmup_steps <= 0:
        return cfg.tau1
    prog = max(0.0, min(1.0, float(step) / float(cfg.tau_warmup_steps)))
    return cfg.tau0 + (cfg.tau1 - cfg.tau0) * prog


def compute_rho(group_mean_jaccard: float, tau: float, cfg: RAPORewardConfig) -> float:
    x = cfg.gamma_rho * (group_mean_jaccard - tau)
    x = max(-20.0, min(20.0, x))
    sig = 1.0 / (1.0 + math.exp(-x))
    return max(cfg.rho_min, min(cfg.rho_max, sig))


def score_group_rollouts(
    completions: Sequence[str],
    gold_drugs: Sequence[str],
    vocab: MedVocab,
    ddi_matrix: Any,
    cfg: RAPORewardConfig,
    step: int = 0,
    cond_vec: Sequence[float] | None = None,
    risk_boundary: float | None = None,
    risk_cache: DrugRiskVectorCache | None = None,
    rag_positive: Sequence[str] | None = None,
    rag_negative: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Score `G` completions for one patient and return unified rewards + normalized advantages."""
    g_size = len(completions)
    if g_size == 0:
        return {
            "rewards": [],
            "advantages": [],
            "jaccards": [],
            "f1s": [],
            "eff_rewards": [],
            "ddis": [],
            "risk_costs": [],
            "risk_exceed_rate": 0.0,
            "num_meds": [],
            "feasible_rate": 0.0,
            "group_mean_jaccard": 0.0,
            "rho": 0.5,
            "tau": compute_tau(step, cfg),
        }

    gold_set = set(gold_drugs)
    bp = float(risk_boundary) if risk_boundary is not None else cfg.default_risk_boundary
    min_meds_floor = max(3, int(round(cfg.min_ratio_vs_gold * len(gold_set)))) if gold_set else 1

    per_item: list[dict[str, Any]] = []
    feas_jaccards: list[float] = []

    for txt in completions:
        parsed = parse_generation(txt, vocab=vocab)
        pred_drugs = parsed.exact_unique_drugs
        n_raw = max(1, len(parsed.raw_items))
        oov_rate = len(parsed.exact_oov_items) / float(n_raw)
        dup_rate = parsed.raw_duplicate_count / float(n_raw)
        feasible = bool(parsed.format_ok and len(pred_drugs) > 0)

        if not feasible:
            per_item.append(
                {
                    "feasible": False,
                    "jaccard": 0.0,
                    "f1": 0.0,
                    "eff_reward": 0.0,
                    "ddi": 0.0,
                    "risk_cost": 0.0,
                    "max_sim": 0.0,
                    "num_meds": 0,
                    "clean_pen": 0.0,
                    "order_bonus": 0.0,
                }
            )
            continue

        sm = compute_set_metrics_single(pred_drugs, gold_set)
        jacc = float(sm["jaccard"])
        f1 = float(sm["f1"])
        ddi, _, _ = compute_ddi_rate_single(pred_drugs, vocab.name2idx, ddi_matrix)
        ddi = float(ddi)

        eff_r = 0.0
        risk_cost, max_sim = 0.0, 0.0
        if cfg.mode == "formal_rapo" and risk_cache is not None:
            eff_r = risk_cache.compute_patient_eff_reward(
                pred_drugs, cond_vec, rag_positive=rag_positive
            )
            risk_cost, max_sim = risk_cache.compute_patient_risk_cost(
                pred_drugs, cond_vec, bp, rag_negative=rag_negative
            )

        under_pen = 0.0
        if len(pred_drugs) < min_meds_floor:
            shortfall = (min_meds_floor - len(pred_drugs)) / float(max(1, min_meds_floor))
            under_pen = cfg.under_prescribe_pen * shortfall

        clean_pen = cfg.lambda_oov * oov_rate + cfg.lambda_dup * dup_rate + under_pen
        order_bonus = (
            cfg.alpha_order_bonus
            if (cfg.alpha_order_bonus > 0.0 and len(pred_drugs) >= 2 and pred_drugs == sorted(pred_drugs))
            else 0.0
        )

        feas_jaccards.append(jacc)
        per_item.append(
            {
                "feasible": True,
                "jaccard": jacc,
                "f1": f1,
                "eff_reward": eff_r,
                "ddi": ddi,
                "risk_cost": risk_cost,
                "max_sim": max_sim,
                "num_meds": len(pred_drugs),
                "clean_pen": clean_pen,
                "order_bonus": order_bonus,
            }
        )

    j_bar = sum(feas_jaccards) / len(feas_jaccards) if feas_jaccards else 0.0
    tau = compute_tau(step, cfg)
    rho = compute_rho(j_bar, tau, cfg) if cfg.mode == "formal_rapo" else 0.5

    rewards: list[float] = []
    c_safety_list: list[float] = []
    for item in per_item:
        if not item["feasible"]:
            rewards.append(float(cfg.invalid_format_reward))
            c_safety_list.append(0.0)
            continue

        r_acc = cfg.w_jaccard * item["jaccard"] + cfg.w_f1 * item["f1"]
        c_ddi = (
            cfg.lambda_ddi_hinge * max(0.0, item["ddi"] - cfg.ddi_target)
            + cfg.lambda_ddi_soft * item["ddi"]
        )

        if cfg.mode == "formal_rapo":
            r_perf = cfg.lambda_acc * r_acc + cfg.lambda_eff * item["eff_reward"]
            c_safety = c_ddi + cfg.lambda_risk * item["risk_cost"]
            # Scale by 2.0 so `rho = 0.5` matches unscaled `r_perf - c_safety`
            raw_r = 2.0 * ((1.0 - rho) * r_perf - rho * c_safety)
        else:
            c_safety = c_ddi
            raw_r = r_acc - c_ddi

        total_r = raw_r - item["clean_pen"] + item["order_bonus"]
        rewards.append(float(total_r))
        c_safety_list.append(float(c_safety))

    # Safe-exempt Top-k high-risk suppression in `formal_rapo`:
    # Only penalize top-k risky trajectories when they genuinely exceed safety thresholds.
    if cfg.mode == "formal_rapo" and cfg.topk_risky_frac > 0.0 and len(feas_jaccards) >= 2:
        violating = [
            i
            for i, item in enumerate(per_item)
            if item["feasible"]
            and (item["ddi"] > cfg.topk_ddi_trigger or item["risk_cost"] > cfg.topk_risk_trigger)
        ]
        if violating:
            k_top = max(1, int(round(len(feas_jaccards) * cfg.topk_risky_frac)))
            top_bad = sorted(violating, key=lambda idx: c_safety_list[idx], reverse=True)[:k_top]
            for idx in top_bad:
                rewards[idx] -= cfg.topk_risky_penalty_scale * c_safety_list[idx]

    # Guarantee broken-format rollouts never outscore any valid-format rollout
    feas_rewards = [r for r, item in zip(rewards, per_item) if item["feasible"]]
    if feas_rewards:
        infeas_floor = min(float(cfg.invalid_format_reward), min(feas_rewards) - 0.30)
        for i, item in enumerate(per_item):
            if not item["feasible"]:
                rewards[i] = infeas_floor

    # RAPO personalized risk-margin asymmetric reward clipping in `formal_rapo`
    if cfg.asymmetric_reward_clipping and cfg.mode == "formal_rapo" and len(feas_jaccards) >= 2:
        mu_r = sum(rewards) / len(rewards)
        var_r = sum((r - mu_r) ** 2 for r in rewards) / len(rewards)
        std_r = math.sqrt(var_r)
        if std_r > 1e-6:
            clipped_rewards: list[float] = []
            for r_val, item in zip(rewards, per_item):
                margin = bp - item["max_sim"]
                if item["feasible"] and margin >= 0.0 and item["ddi"] <= 0.10:
                    lo, hi = mu_r - cfg.lambda_sd * std_r, mu_r + cfg.lambda_su * std_r
                else:
                    lo, hi = mu_r - cfg.lambda_od * std_r, mu_r + cfg.lambda_ou * std_r
                clipped_rewards.append(max(lo, min(hi, r_val)))
            rewards = clipped_rewards

    mean_r = sum(rewards) / len(rewards)
    std_r = math.sqrt(sum((r - mean_r) ** 2 for r in rewards) / len(rewards))
    if std_r < 1e-5:
        advantages = [0.0 for _ in rewards]
    else:
        advantages = [
            max(-cfg.adv_clip, min(cfg.adv_clip, (r - mean_r) / (std_r + 1e-4)))
            for r in rewards
        ]

    feas_cnt = max(1, len(feas_jaccards))
    risk_exceed_rate = sum(1 for x in per_item if x["feasible"] and x["risk_cost"] > 0.0) / float(feas_cnt)

    return {
        "rewards": rewards,
        "advantages": advantages,
        "jaccards": [x["jaccard"] for x in per_item],
        "f1s": [x["f1"] for x in per_item],
        "eff_rewards": [x["eff_reward"] for x in per_item],
        "ddis": [x["ddi"] for x in per_item],
        "risk_costs": [x["risk_cost"] for x in per_item],
        "risk_exceed_rate": risk_exceed_rate,
        "num_meds": [x["num_meds"] for x in per_item],
        "feasible_rate": len(feas_jaccards) / float(g_size),
        "group_mean_jaccard": j_bar,
        "rho": rho,
        "tau": tau,
    }
