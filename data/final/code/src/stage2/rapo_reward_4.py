"""Stage 2 RAPO trajectory rewards using only Jaccard and DDI.

The DDI cost is lambda_ddi_hinge * max(0, DDI - ddi_target)
+ lambda_ddi_soft * DDI. In rapo_core, reward is lambda_acc * Jaccard
minus that cost. In formal_rapo, reward is
2 * ((1 - rho) * lambda_acc * Jaccard - rho * DDI_cost), with the original
Jaccard-gated rho schedule, DDI-only top-k suppression and DDI-only asymmetric
clipping before group standardization.

F1, medication count and format feasibility are diagnostics only. There are
no format, OOV, duplicate, ordering or prescription-length reward terms.
Scoring uses the parser's exact unique medications even when the wrapper is
invalid; a missing answer produces an empty set. No factor cache is loaded.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

from src.eval.metrics import compute_ddi_rate_single, compute_set_metrics_single
from src.format.parser import MedVocab, parse_generation


@dataclass
class RAPORewardConfig:
    mode: str = "rapo_core"
    lambda_acc: float = 1.00
    ddi_target: float = 0.085
    lambda_ddi_hinge: float = 2.0
    lambda_ddi_soft: float = 0.15
    gamma_rho: float = 8.0
    rho_min: float = 0.20
    rho_max: float = 0.70
    tau0: float = 0.25
    tau1: float = 0.29
    tau_warmup_steps: int = 120
    topk_risky_frac: float = 0.125
    topk_ddi_trigger: float = 0.11
    topk_risky_penalty_scale: float = 0.50
    adv_clip: float = 3.0


def compute_tau(step: int, cfg: RAPORewardConfig) -> float:
    if cfg.tau_warmup_steps <= 0:
        return cfg.tau1
    progress = max(0.0, min(1.0, float(step) / float(cfg.tau_warmup_steps)))
    return cfg.tau0 + (cfg.tau1 - cfg.tau0) * progress


def compute_rho(group_mean_jaccard: float, tau: float, cfg: RAPORewardConfig) -> float:
    logit = max(-20.0, min(20.0, cfg.gamma_rho * (group_mean_jaccard - tau)))
    sigmoid = 1.0 / (1.0 + math.exp(-logit))
    return max(cfg.rho_min, min(cfg.rho_max, sigmoid))


def score_group_rollouts(
    completions: Sequence[str],
    gold_drugs: Sequence[str],
    vocab: MedVocab,
    ddi_matrix: Any,
    cfg: RAPORewardConfig,
    step: int = 0,
) -> dict[str, Any]:
    """Return Jaccard/DDI rewards, normalized advantages and monitoring metrics."""
    if cfg.mode not in {"rapo_core", "formal_rapo"}:
        raise ValueError(f"Unsupported reward mode: {cfg.mode}")

    group_size = len(completions)
    tau = compute_tau(step, cfg)
    if group_size == 0:
        return {
            "rewards": [],
            "advantages": [],
            "jaccards": [],
            "f1s": [],
            "ddis": [],
            "num_meds": [],
            "feasible_rate": 0.0,
            "group_mean_jaccard": 0.0,
            "rho": 0.5,
            "tau": tau,
        }

    gold_set = set(gold_drugs)
    jaccards: list[float] = []
    f1s: list[float] = []
    ddis: list[float] = []
    num_meds: list[int] = []
    feasible_count = 0
    for completion in completions:
        parsed = parse_generation(completion, vocab=vocab)
        pred_drugs = parsed.exact_unique_drugs
        metrics = compute_set_metrics_single(pred_drugs, gold_set)
        ddi, _, _ = compute_ddi_rate_single(pred_drugs, vocab.name2idx, ddi_matrix)
        jaccards.append(float(metrics["jaccard"]))
        f1s.append(float(metrics["f1"]))
        ddis.append(float(ddi))
        num_meds.append(len(pred_drugs))
        feasible_count += int(parsed.format_ok and bool(pred_drugs))

    group_mean_jaccard = sum(jaccards) / group_size
    rho = compute_rho(group_mean_jaccard, tau, cfg) if cfg.mode == "formal_rapo" else 0.5
    ddi_costs = [
        cfg.lambda_ddi_hinge * max(0.0, ddi - cfg.ddi_target) + cfg.lambda_ddi_soft * ddi
        for ddi in ddis
    ]
    if cfg.mode == "formal_rapo":
        rewards = [
            2.0 * ((1.0 - rho) * cfg.lambda_acc * jaccard - rho * ddi_cost)
            for jaccard, ddi_cost in zip(jaccards, ddi_costs)
        ]
    else:
        rewards = [
            cfg.lambda_acc * jaccard - ddi_cost
            for jaccard, ddi_cost in zip(jaccards, ddi_costs)
        ]

    if cfg.mode == "formal_rapo" and cfg.topk_risky_frac > 0.0 and group_size >= 2:
        violating = [idx for idx, ddi in enumerate(ddis) if ddi > cfg.topk_ddi_trigger]
        top_count = max(1, int(round(group_size * cfg.topk_risky_frac)))
        top_bad = sorted(violating, key=lambda idx: ddi_costs[idx], reverse=True)[:top_count]
        for idx in top_bad:
            rewards[idx] -= cfg.topk_risky_penalty_scale * ddi_costs[idx]

    if cfg.mode == "formal_rapo" and group_size >= 2:
        mean_reward = sum(rewards) / group_size
        std_reward = math.sqrt(sum((reward - mean_reward) ** 2 for reward in rewards) / group_size)
        if std_reward > 1e-6:
            clipped_rewards: list[float] = []
            for reward, ddi in zip(rewards, ddis):
                if ddi <= 0.10:
                    lower, upper = mean_reward - 1.5 * std_reward, mean_reward + 2.5 * std_reward
                else:
                    lower, upper = mean_reward - 2.5 * std_reward, mean_reward + 1.2 * std_reward
                clipped_rewards.append(max(lower, min(upper, reward)))
            rewards = clipped_rewards

    mean_reward = sum(rewards) / group_size
    std_reward = math.sqrt(sum((reward - mean_reward) ** 2 for reward in rewards) / group_size)
    advantages = (
        [0.0 for _ in rewards]
        if std_reward < 1e-5
        else [
            max(-cfg.adv_clip, min(cfg.adv_clip, (reward - mean_reward) / (std_reward + 1e-4)))
            for reward in rewards
        ]
    )

    return {
        "rewards": rewards,
        "advantages": advantages,
        "jaccards": jaccards,
        "f1s": f1s,
        "ddis": ddis,
        "num_meds": num_meds,
        "feasible_rate": feasible_count / float(group_size),
        "group_mean_jaccard": group_mean_jaccard,
        "rho": rho,
        "tau": tau,
    }
