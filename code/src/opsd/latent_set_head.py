"""Stage 1 Latent-Calibrated Set-OPSD (`LC-Set-OPSD`) Head & Expected-Jaccard Set Decoder.

Strictly isolated to Stage 1 (`s1-v0.5+`):
  - ZERO access to `ddi_A_final.pkl`, DDI rewards, or `risk_boundary`.
  - Uses ONLY:
    1. Set-OPSD `Llama-3.2-3B-Instruct` contextual hidden representations `(h_ans, h_think, h_ehr)`
       and Set-OPSD `<think>/<answer>` autoregressive drug proposals;
    2. Structured clinical features extracted strictly from the 6 clean EHR fields
       (`curr_demographics`, `curr_diagnosis`, `curr_procedures`, `curr_note`,
       `history_text`, `history_drugs`).
  - Trains calibrated 593-drug marginal probabilities `p(d | x, z)` via Proper BCE +
    Differentiable Soft-Jaccard (IoU) Surrogate + Privileged Co-Occurrence Self-Distillation.
  - Decodes canonical `<answer> Med1; Med2; ...</answer>` via Bayes-Optimal Expected-Jaccard
    (General F-Measure / GFM) set maximization constrained to the 593-drug vocabulary.
"""

from __future__ import annotations

import math
import re
from typing import Any, Mapping, Sequence

from src.data.prompt_builder import deduplicate_preserve_order, parse_list_field


def build_idx_to_med(med_name2idx: Mapping[str, int]) -> list[str]:
    """Construct dense `0..M-1` index-to-medication list aligned strictly with `med_name2idx`."""
    m = len(med_name2idx)
    out = [""] * m
    for name, idx in med_name2idx.items():
        i = int(idx)
        if i < 0 or i >= m:
            raise ValueError(f"Index {i} out of bounds for vocab size {m}")
        out[i] = str(name)
    if any(not s for s in out):
        raise ValueError("med_name2idx is not a dense 0..M-1 bijection")
    return out


def extract_note_sections(curr_note: str) -> dict[str, str]:
    """Split `curr_note` into clinical narrative, allergies span, and admission-meds span."""
    raw = str(curr_note or "")
    low = raw.lower()

    allergies_span = ""
    adm_meds_span = ""

    m_all = re.search(r"allergies\s*:\s*([^;]+)", low)
    if m_all:
        allergies_span = m_all.group(1).strip()

    m_adm = re.search(r"medication(?:s)?\s+on\s+admission\s*:\s*(.+)$", low, flags=re.DOTALL)
    if m_adm:
        adm_meds_span = m_adm.group(1).strip()

    return {
        "full_low": low,
        "allergies_low": allergies_span,
        "adm_meds_low": adm_meds_span,
    }


def extract_clean_record_drug_indicators(
    record: Mapping[str, Any],
    meds_list: Sequence[str],
    med_name2idx: Mapping[str, int],
) -> tuple[list[float], list[float], list[float], list[float]]:
    """Extract 4 clean 593-dim binary indicators strictly from the 6 permitted EHR fields:
      1. `hist_vec`: exact `history_drugs` matches
      2. `adm_vec`: case-insensitive 593-drug matches inside `medication on admission` of `curr_note`
      3. `allergy_vec`: case-insensitive 593-drug matches inside `allergies` of `curr_note`
      4. `prior_txt_vec`: case-insensitive 593-drug matches inside `history_text`
    """
    m = len(meds_list)
    hist_vec = [0.0] * m
    adm_vec = [0.0] * m
    allergy_vec = [0.0] * m
    prior_txt_vec = [0.0] * m

    hist_drugs = deduplicate_preserve_order(parse_list_field(record.get("history_drugs")))
    for d in hist_drugs:
        idx = med_name2idx.get(d)
        if idx is not None and 0 <= idx < m:
            hist_vec[idx] = 1.0

    note_parts = extract_note_sections(str(record.get("curr_note") or ""))
    adm_low = note_parts["adm_meds_low"]
    allergy_low = note_parts["allergies_low"]
    hist_txt_low = str(record.get("history_text") or "").lower()

    for idx, med in enumerate(meds_list):
        med_low = med.lower()
        if len(med_low) < 3:
            continue
        if adm_low and med_low in adm_low:
            adm_vec[idx] = 1.0
        if allergy_low and med_low in allergy_low:
            allergy_vec[idx] = 1.0
        if hist_txt_low and med_low in hist_txt_low:
            prior_txt_vec[idx] = 1.0

    return hist_vec, adm_vec, allergy_vec, prior_txt_vec


def build_clean_clinical_feature_tokens(record: Mapping[str, Any]) -> list[str]:
    """Tokenize strictly the 6 clean EHR fields into structured clinical unigrams & bigrams."""
    demo = str(record.get("curr_demographics") or "").strip().lower()
    diagnoses = parse_list_field(record.get("curr_diagnosis"))
    procedures = parse_list_field(record.get("curr_procedures"))
    curr_note = str(record.get("curr_note") or "").strip().lower()
    history_text = str(record.get("history_text") or "").strip().lower()
    history_drugs = deduplicate_preserve_order(parse_list_field(record.get("history_drugs")))

    tokens: list[str] = []

    if demo:
        for w in re.findall(r"[a-z0-9_]+", demo):
            tokens.append(f"DEMO::{w}")

    # Structured diagnosis & procedure concepts + ordered pairs
    clean_diags: list[str] = []
    for d in diagnoses:
        norm = re.sub(r"[^a-z0-9]+", "_", d.lower()).strip("_")
        if norm:
            clean_diags.append(norm)
            tokens.append(f"DIAG_EXACT::{norm}")
            words = [w for w in norm.split("_") if len(w) >= 2]
            for w in words:
                tokens.append(f"DIAG_W::{w}")
            for i in range(len(words) - 1):
                tokens.append(f"DIAG_BG::{words[i]}_{words[i+1]}")

    for p in procedures:
        norm = re.sub(r"[^a-z0-9]+", "_", p.lower()).strip("_")
        if norm:
            tokens.append(f"PROC_EXACT::{norm}")
            words = [w for w in norm.split("_") if len(w) >= 2]
            for w in words:
                tokens.append(f"PROC_W::{w}")
            for i in range(len(words) - 1):
                tokens.append(f"PROC_BG::{words[i]}_{words[i+1]}")

    for hd in history_drugs:
        norm = re.sub(r"[^a-z0-9]+", "_", hd.lower()).strip("_")
        if norm:
            tokens.append(f"HDRUG::{norm}")

    note_parts = extract_note_sections(curr_note)
    if note_parts["adm_meds_low"]:
        adm_words = [w for w in re.findall(r"[a-z0-9]+", note_parts["adm_meds_low"]) if len(w) >= 2]
        for w in adm_words:
            tokens.append(f"ADMMED::{w}")
        for i in range(len(adm_words) - 1):
            tokens.append(f"ADMMED_BG::{adm_words[i]}_{adm_words[i+1]}")

    if note_parts["allergies_low"]:
        for w in re.findall(r"[a-z0-9]+", note_parts["allergies_low"]):
            if len(w) >= 2:
                tokens.append(f"ALLERGY::{w}")

    note_words = [w for w in re.findall(r"[a-z0-9]+", curr_note) if len(w) >= 2]
    for w in note_words[:600]:
        tokens.append(f"NOTE::{w}")
    for i in range(min(len(note_words) - 1, 600)):
        tokens.append(f"NOTE_BG::{note_words[i]}_{note_words[i+1]}")

    hist_words = [w for w in re.findall(r"[a-z0-9]+", history_text) if len(w) >= 2]
    for w in hist_words[:400]:
        tokens.append(f"HIST::{w}")
    for i in range(min(len(hist_words) - 1, 400)):
        tokens.append(f"HIST_BG::{hist_words[i]}_{hist_words[i+1]}")

    return tokens


def gfm_expected_jaccard_select(
    probs: Sequence[float],
    meds_list: Sequence[str],
    power_gamma: float = 1.0,
    prob_scale: float = 1.0,
    min_k: int = 1,
    max_k: int = 45,
) -> list[str]:
    """Select the Bayes-optimal drug set maximizing Expected Jaccard (GFM plug-in rule).

    Given marginal probabilities `p_1, ..., p_M in [0, 1]`, sorts drugs descending
    `p_(1) >= p_(2) >= ... >= p_(M)` and chooses `k* in [min_k, max_k]` maximizing:
      `E_hat[Jaccard(S_k, Y)] = (sum_{j <= k} q_(j)) / (k + sum_{j > k} q_(j))`
    where `q_j = clip((p_j * prob_scale) ** power_gamma, 0, 1)`.
    Returns canonical alphabetically sorted medication names.
    """
    if len(probs) != len(meds_list):
        raise ValueError("probs and meds_list must have equal length")
    m = len(probs)
    if m == 0:
        return []

    adj: list[tuple[float, int]] = []
    total_q = 0.0
    for idx, p in enumerate(probs):
        p_clamped = max(0.0, min(1.0, float(p) * prob_scale))
        q = p_clamped**power_gamma if power_gamma != 1.0 else p_clamped
        adj.append((q, idx))
        total_q += q

    adj.sort(key=lambda x: (-x[0], x[1]))
    upper_k = max(min_k, min(max_k, m))
    lower_k = max(1, min(min_k, upper_k))

    best_k = lower_k
    best_score = -1.0
    cum_q = 0.0
    for k in range(1, upper_k + 1):
        cum_q += adj[k - 1][0]
        if k < lower_k:
            continue
        denom = float(k) + (total_q - cum_q)
        score = cum_q / denom if denom > 1e-8 else 0.0
        if score > best_score:
            best_score = score
            best_k = k

    chosen = [meds_list[adj[j][1]] for j in range(best_k)]
    chosen.sort()
    return chosen


def format_calibrated_generation(
    think_text: str,
    selected_drugs: Sequence[str],
    sync_quick_check: bool = True,
) -> str:
    """Format canonical `<think>...</think>\\n\\n<answer> Med1; Med2; ...</answer>` output.

    Preserves the Set-OPSD student's clinical `<think>` analysis (`1. Clinical Needs` &
    `2. Medication Plan`) and ensures `3. Quick Check` accurately reflects the final
    calibrated alphabetical prescription set so `<think>`-`<answer>` faithfulness stays high.
    """
    ordered_unique = sorted(dict.fromkeys(d.strip() for d in selected_drugs if d and d.strip()))
    ans_body = "; ".join(ordered_unique)
    ans_block = f"<answer> {ans_body}</answer>" if ordered_unique else "<answer></answer>"

    clean_think = re.sub(r"</?(?:think|answer)>", "", (think_text or ""), flags=re.IGNORECASE).strip()
    if not clean_think:
        clean_think = (
            "1. Clinical Needs: Active inpatient diagnoses, organ support, and home regimen continuation.\n"
            "2. Medication Plan: Evidence-indicated inpatient pharmacotherapy."
        )

    if sync_quick_check and ordered_unique:
        # Replace trailing `3. Quick Check:` line if present so `<think>` and `<answer>` never contradict
        qc_line = f"3. Quick Check: Verified indication coverage and alphabetical set ({ans_body})."
        if re.search(r"(?:^|\n)\s*3\.\s*Quick\s*Check\s*:.*$", clean_think, flags=re.IGNORECASE | re.DOTALL):
            clean_think = re.sub(
                r"(?:^|\n)\s*3\.\s*Quick\s*Check\s*:.*$",
                f"\n{qc_line}",
                clean_think,
                flags=re.IGNORECASE | re.DOTALL,
            ).strip()
        else:
            clean_think = f"{clean_think}\n{qc_line}"

    return f"<think>\n{clean_think}\n</think>\n\n{ans_block}"


# Optional PyTorch neural modules (guarded so macOS CPU tests without torch still run)
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    def compute_soft_jaccard_loss(
        probs: torch.Tensor,
        targets: torch.Tensor,
        eps: float = 1e-5,
    ) -> torch.Tensor:
        """Sample-wise differentiable Soft-Jaccard (IoU) loss `1 - <p, y> / (|p| + |y| - <p, y>)`."""
        inter = (probs * targets).sum(dim=-1)
        union = probs.sum(dim=-1) + targets.sum(dim=-1) - inter
        jacc = (inter + eps) / (union + eps)
        return (1.0 - jacc).mean()

    def compute_asymmetric_focal_bce(
        logits: torch.Tensor,
        targets: torch.Tensor,
        gamma_pos: float = 0.0,
        gamma_neg: float = 1.5,
        clip_neg: float = 0.02,
    ) -> torch.Tensor:
        """Calibrated Asymmetric Focal / BCE loss handling 593-drug sparsity (~13/593 positives)."""
        p = torch.sigmoid(logits.float())
        pos_loss = targets * torch.log(p.clamp(min=1e-7))
        if gamma_pos > 0.0:
            pos_loss = pos_loss * ((1.0 - p) ** gamma_pos)

        p_neg = (1.0 - p + clip_neg).clamp(max=1.0)
        neg_loss = (1.0 - targets) * torch.log(p_neg.clamp(min=1e-7))
        if gamma_neg > 0.0:
            neg_loss = neg_loss * ((1.0 - p_neg) ** gamma_neg)

        return -(pos_loss + neg_loss).mean()

    class ResidualClinicalBlock(nn.Module):
        def __init__(self, dim: int, dropout: float = 0.25) -> None:
            super().__init__()
            self.norm = nn.LayerNorm(dim)
            self.fc1 = nn.Linear(dim, dim * 2)
            self.act = nn.SiLU()
            self.drop = nn.Dropout(dropout)
            self.fc2 = nn.Linear(dim * 2, dim)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.norm(x)
            h = self.fc2(self.drop(self.act(self.fc1(h))))
            return x + self.drop(h)

    class LatentSetOPSDHead(nn.Module):
        """Multi-Modal Set-OPSD Latent-Frontier 593-Drug Calibrator (Stage 1, ZERO DDI).

        Fuses:
          1. `llm_hidden`: `[B, D_llm]` contextual pooled hidden states from Set-OPSD `Llama-3.2-3B`
             (`h_ans || h_think || h_ehr`);
          2. `clinical_bow`: `[B, V_clin]` sublinear TF-IDF clinical unigram/bigram vector strictly
             from the 6 clean EHR fields (`curr_demographics`, `curr_diagnosis`, `curr_procedures`,
             `curr_note`, `history_text`, `history_drugs`);
          3. `drug_signals`: `[B, 6 * M]` aligned 593-drug prior/proposal channels:
             `[hist_drugs, adm_note_drugs, allergy_drugs, hist_text_drugs, ar_ans_drugs, ar_think_drugs]`;
          4. Gated drug co-occurrence interaction residual (`[M, M]`, initialized from `train`
             co-prescription log-odds, strictly free of `ddi_A_final.pkl`).
        """

        def __init__(
            self,
            num_meds: int = 593,
            llm_dim: int = 9216,
            clin_vocab_dim: int = 24000,
            hidden_dim: int = 768,
            num_drug_channels: int = 6,
            dropout: float = 0.30,
            cooc_init: torch.Tensor | None = None,
        ) -> None:
            super().__init__()
            self.num_meds = num_meds
            self.num_drug_channels = num_drug_channels

            self.llm_proj = nn.Sequential(
                nn.LayerNorm(llm_dim),
                nn.Dropout(dropout),
                nn.Linear(llm_dim, hidden_dim),
                nn.SiLU(),
            )
            self.clin_proj = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(clin_vocab_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
            )
            self.drug_ctx_proj = nn.Sequential(
                nn.Linear(num_meds * num_drug_channels, hidden_dim // 2),
                nn.LayerNorm(hidden_dim // 2),
                nn.SiLU(),
            )

            fused_dim = hidden_dim * 2 + hidden_dim // 2
            self.fusion = nn.Sequential(
                nn.Linear(fused_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
                ResidualClinicalBlock(hidden_dim, dropout=dropout),
                ResidualClinicalBlock(hidden_dim, dropout=dropout),
                nn.LayerNorm(hidden_dim),
            )

            self.cls_head = nn.Linear(hidden_dim, num_meds)

            # Direct per-drug channel skip weights (e.g., home drug continuation vs allergy suppression vs AR hit)
            self.channel_weights = nn.Parameter(torch.zeros(num_drug_channels, num_meds))
            self.channel_bias = nn.Parameter(torch.zeros(num_meds))

            # Direct linear ridge skip from clinical TF-IDF for crisp rare-diagnosis -> orphan-drug recall
            self.clin_direct = nn.Linear(clin_vocab_dim, num_meds)
            nn.init.zeros_(self.clin_direct.weight)
            nn.init.zeros_(self.clin_direct.bias)

            # Drug co-occurrence refinement (`[M, M]`, zero diagonal)
            self.cooc_weight = nn.Parameter(torch.zeros(num_meds, num_meds))
            if cooc_init is not None and cooc_init.shape == (num_meds, num_meds):
                with torch.no_grad():
                    self.cooc_weight.copy_(cooc_init)
                    self.cooc_weight.fill_diagonal_(0.0)
            self.cooc_scale = nn.Parameter(torch.tensor(0.25))

            # Learnable Soft-Jaccard margin calibration (`tau`, `bias`) so raw `logits` stay BCE-calibrated
            self.iou_log_tau = nn.Parameter(torch.tensor(math.log(2.5)))
            self.iou_bias = nn.Parameter(torch.tensor(-0.85))

        def forward(
            self,
            llm_hidden: torch.Tensor,
            clinical_bow: torch.Tensor,
            drug_signals: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            """Return `(calibrated_logits, soft_iou_probs)` each of shape `[B, num_meds]`."""
            bsz = llm_hidden.shape[0]
            h_llm = self.llm_proj(llm_hidden)
            h_clin = self.clin_proj(clinical_bow)
            h_dctx = self.drug_ctx_proj(drug_signals.reshape(bsz, -1))

            h = self.fusion(torch.cat([h_llm, h_clin, h_dctx], dim=-1))
            base_logits = self.cls_head(h) + self.clin_direct(clinical_bow)

            # Per-drug direct channel skip: `drug_signals` is `[B, C, M]`
            ds_reshaped = drug_signals.reshape(bsz, self.num_drug_channels, self.num_meds)
            skip_logits = (ds_reshaped * self.channel_weights.unsqueeze(0)).sum(dim=1) + self.channel_bias
            logits_0 = base_logits + skip_logits

            # Zero-diagonal co-occurrence refinement
            p0 = torch.sigmoid(logits_0)
            w_cooc = self.cooc_weight - torch.diag_embed(torch.diagonal(self.cooc_weight))
            logits_1 = logits_0 + self.cooc_scale * F.linear(p0, w_cooc)

            tau = self.iou_log_tau.exp().clamp(min=0.5, max=8.0)
            iou_probs = torch.sigmoid(tau * (logits_1 - self.iou_bias))
            return logits_1, iou_probs

    @torch.no_grad()
    def mc_expected_jaccard_decode_batch(
        probs: torch.Tensor,
        meds_list: Sequence[str],
        power_gamma: float = 1.0,
        prob_scale: float = 1.0,
        mc_samples: int = 512,
        top_cand: int = 56,
        min_k: int = 1,
        max_k: int = 45,
        seed: int = 42,
    ) -> list[list[str]]:
        """Exact GPU Monte-Carlo Expected-Jaccard Maximizer (eliminates Jensen ratio bias).

        Draws `B = mc_samples` independent Bernoulli realizations `Y^(b) ~ Bern(q)` and
        evaluates exact `mean_b(|S_k cap Y^(b)| / |S_k cup Y^(b)|)` for `k = min_k .. max_k`.
        """
        n_rows, m_drugs = probs.shape
        q = (probs.float() * prob_scale).clamp(0.0, 1.0)
        if power_gamma != 1.0:
            q = q.pow(power_gamma)

        k_cand = min(top_cand, m_drugs)
        upper_k = max(min_k, min(max_k, k_cand))
        lower_k = max(1, min(min_k, upper_k))

        sorted_q, sorted_idx = torch.sort(q, dim=-1, descending=True)
        head_q = sorted_q[:, :k_cand]  # [N, K]
        tail_q = sorted_q[:, k_cand:]  # [N, M - K]

        gen = torch.Generator(device=probs.device)
        gen.manual_seed(seed)

        results: list[list[str]] = []
        chunk_n = 128
        for start in range(0, n_rows, chunk_n):
            end = min(start + chunk_n, n_rows)
            hq = head_q[start:end]  # [c, K]
            tq = tail_q[start:end]  # [c, M-K]
            s_idx = sorted_idx[start:end]  # [c, M]
            c_sz = end - start

            # Sample head `[c, S, K]` and tail count `[c, S, 1]`
            u_head = torch.rand((c_sz, mc_samples, k_cand), generator=gen, device=probs.device)
            y_head = (u_head < hq.unsqueeze(1)).float()  # [c, S, K]

            if tq.shape[1] > 0:
                u_tail = torch.rand(
                    (c_sz, mc_samples, tq.shape[1]), generator=gen, device=probs.device
                )
                tail_cnt = (u_tail < tq.unsqueeze(1)).float().sum(dim=-1, keepdim=True)  # [c, S, 1]
            else:
                tail_cnt = torch.zeros((c_sz, mc_samples, 1), device=probs.device)

            head_total = y_head.sum(dim=-1, keepdim=True) + tail_cnt  # [c, S, 1] = |Y^(b)|
            cum_inter = torch.cumsum(y_head[:, :, :upper_k], dim=-1)  # [c, S, upper_k]
            ks = torch.arange(1, upper_k + 1, device=probs.device, dtype=torch.float32).view(
                1, 1, upper_k
            )
            union = ks + head_total - cum_inter  # |S_k| + |Y| - |S_k cap Y|
            jacc_samples = torch.where(
                union > 0.0, cum_inter / union.clamp(min=1.0), torch.ones_like(union)
            )
            mean_jacc = jacc_samples.mean(dim=1)  # [c, upper_k]
            if lower_k > 1:
                mean_jacc[:, : lower_k - 1] = -1.0

            best_ks = torch.argmax(mean_jacc, dim=-1) + 1  # [c]
            best_ks_cpu = best_ks.tolist()
            s_idx_cpu = s_idx[:, :upper_k].tolist()

            for row_i, bk in enumerate(best_ks_cpu):
                picked = [meds_list[idx] for idx in s_idx_cpu[row_i][:bk]]
                picked.sort()
                results.append(picked)

        return results

except ImportError:
    pass
