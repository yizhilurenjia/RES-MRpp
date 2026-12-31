"""Stage 1 End-to-End `Llama-3.2-3B` 593-Drug Query-Cross-Attention Set-OPSD (`E2E-Query-Set-OPSD`).

Unfreezes `Llama-3.2-3B-Instruct` (LoRA across all 28 Transformer layers) and attaches a
593-Drug Semantic Query Cross-Attention Pooler (`Query2Label` over contextual sequence hidden
states `H_theta(x, z) in R^{B x L x 3072}`), jointly modeling:
  1. Contextual clinical attention from every medication's semantic query (`Q_drug`) to active
     diagnoses, procedures, admission notes, allergies, and Set-OPSD `<think>` reasoning;
  2. Longitudinal `Keep` (`d in history_drugs`) vs. Acute `Add` (`d not in history_drugs`)
     conditional prescribing decomposition with cross-visit transition gating;
  3. Direct differentiable Soft-Jaccard + Asymmetric Focal + Proper BCE set calibration
     (strictly Stage 1: ZERO DDI access).
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

US_TO_INN_SYNONYMS: dict[str, list[str]] = {
    "Acetylsalicylic acid": ["aspirin", "asa", "ecotrin"],
    "Salbutamol": ["albuterol", "proventil", "ventolin", "duoneb", "combivent"],
    "D-glucose": ["dextrose", "d5w", "d50w", "d5ns", "d5 1/2", "glucose"],
    "Acetaminophen": ["tylenol", "apap", "paracetamol", "percocet", "vicodin"],
    "Furosemide": ["lasix"],
    "Warfarin": ["coumadin", "jantoven"],
    "Pantoprazole": ["protonix"],
    "Omeprazole": ["prilosec"],
    "Lansoprazole": ["prevacid"],
    "Famotidine": ["pepcid"],
    "Ranitidine": ["zantac"],
    "Clopidogrel": ["plavix"],
    "Metoprolol": ["lopressor", "toprol"],
    "Atorvastatin": ["lipitor"],
    "Simvastatin": ["zocor"],
    "Rosuvastatin": ["crestor"],
    "Amlodipine": ["norvasc"],
    "Lisinopril": ["prinivil", "zestril"],
    "Losartan": ["cozaar"],
    "Valsartan": ["diovan"],
    "Carvedilol": ["coreg"],
    "Diltiazem": ["cardizem", "cartia", "tiazac"],
    "Amiodarone": ["cordarone", "pacerone"],
    "Digoxin": ["lanoxin", "digitek"],
    "Spironolactone": ["aldactone"],
    "Hydralazine": ["apresoline"],
    "Clonidine": ["catapres"],
    "Potassium chloride": ["kcl", "k-dur", "klor-con", "micro-k"],
    "Magnesium hydroxide": ["milk of magnesia", "mom"],
    "Magnesium sulfate": ["mgso4"],
    "Docusate": ["colace", "dss"],
    "Senna": ["sennosides", "senokot"],
    "Bisacodyl": ["dulcolax"],
    "Polyethylene glycol": ["miralax", "golytely"],
    "Lactulose": ["cephulac", "chronulac"],
    "Ondansetron": ["zofran"],
    "Metoclopramide": ["reglan"],
    "Prochlorperazine": ["compazine"],
    "Lorazepam": ["ativan"],
    "Midazolam": ["versed"],
    "Diazepam": ["valium"],
    "Clonazepam": ["klonopin"],
    "Zolpidem": ["ambien"],
    "Trazodone": ["desyrel"],
    "Haloperidol": ["haldol"],
    "Quetiapine": ["seroquel"],
    "Olanzapine": ["zyprexa"],
    "Gabapentin": ["neurontin"],
    "Levetiracetam": ["keppra"],
    "Phenytoin": ["dilantin"],
    "Levothyroxine": ["synthroid", "levoxyl"],
    "Metformin": ["glucophage"],
    "Insulin human": ["regular insulin", "humulin", "novolin"],
    "Insulin glargine": ["lantus"],
    "Insulin lispro": ["humalog"],
    "Insulin aspart": ["novolog"],
    "Oxycodone": ["roxicodone", "oxycontin", "percocet"],
    "Hydromorphone": ["dilaudid"],
    "Morphine": ["ms contin", "roxanol"],
    "Fentanyl": ["sublimaze", "duragesic"],
    "Tramadol": ["ultram"],
    "Ketorolac": ["toradol"],
    "Ibuprofen": ["motrin", "advil"],
    "Vancomycin": ["vanc", "vanco"],
    "Metronidazole": ["flagyl"],
    "Piperacillin": ["zosyn"],
    "Levofloxacin": ["levaquin"],
    "Ciprofloxacin": ["cipro"],
    "Ceftriaxone": ["rocephin"],
    "Cefazolin": ["ancef"],
    "Cefepime": ["maxipime"],
    "Meropenem": ["merrem"],
    "Azithromycin": ["zithromax"],
    "Fluconazole": ["diflucan"],
    "Chlorhexidine": ["peridex", "hibiclens"],
    "Ipratropium": ["atrovent", "duoneb", "combivent"],
    "Tiotropium": ["spiriva"],
    "Fluticasone": ["flovent", "advair", "flonase"],
    "Salmeterol": ["serevent", "advair"],
    "Budesonide": ["pulmicort", "symbicort"],
    "Montelukast": ["singulair"],
    "Tamsulosin": ["flomax"],
    "Finasteride": ["proscar"],
    "Sildenafil": ["viagra", "revatio"],
    "Enoxaparin": ["lovenox"],
    "Heparin": ["subq heparin", "heparin flush"],
    "Diphenhydramine": ["benadryl"],
    "Hydroxyzine": ["vistaril", "atarax"],
    "Prednisone": ["deltasone"],
    "Methylprednisolone": ["solu-medrol", "medrol"],
    "Dexamethasone": ["decadron"],
    "Thiamine": ["vitamin b1"],
    "Folic acid": ["folate"],
    "Cyanocobalamin": ["vitamin b12", "b12"],
    "Ergocalciferol": ["vitamin d2"],
    "Cholecalciferol": ["vitamin d3"],
    "Calcium carbonate": ["tums", "os-cal"],
    "Calcium acetate": ["phoslo"],
    "Sevelamer": ["renvela", "renagel"],
    "Ferrous sulfate": ["feosol", "iron sulfate"],
    "Epoetin alfa": ["epogen", "procrit"],
    "Lidocaine": ["xylocaine", "lidoderm"],
}


try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class DrugQueryCrossAttentionHead(nn.Module):
        """593-Drug Query2Label Cross-Attention Pooler over Llama-3.2-3B token hidden states."""

        def __init__(
            self,
            num_meds: int = 593,
            llm_hidden_size: int = 3072,
            query_dim: int = 384,
            num_heads: int = 6,
            num_drug_channels: int = 7,
            dropout: float = 0.20,
            init_query_embeds: torch.Tensor | None = None,
            cooc_init: torch.Tensor | None = None,
        ) -> None:
            super().__init__()
            self.num_meds = num_meds
            self.query_dim = query_dim
            self.num_heads = num_heads
            self.head_dim = query_dim // num_heads
            self.num_drug_channels = num_drug_channels

            self.kv_norm = nn.LayerNorm(llm_hidden_size)
            self.k_proj = nn.Linear(llm_hidden_size, query_dim, bias=False)
            self.v_proj = nn.Linear(llm_hidden_size, query_dim, bias=False)
            self.global_proj = nn.Sequential(
                nn.LayerNorm(llm_hidden_size * 2),
                nn.Dropout(dropout),
                nn.Linear(llm_hidden_size * 2, query_dim),
                nn.SiLU(),
            )

            if init_query_embeds is not None and init_query_embeds.shape == (num_meds, llm_hidden_size):
                self.init_q_map = nn.Linear(llm_hidden_size, query_dim, bias=False)
                self.register_buffer("seed_drug_emb", init_query_embeds.float().clone())
                self.drug_queries = nn.Parameter(torch.zeros(num_meds, query_dim))
            else:
                self.init_q_map = None
                self.register_buffer("seed_drug_emb", None)
                self.drug_queries = nn.Parameter(torch.randn(num_meds, query_dim) * 0.02)

            self.q_norm = nn.LayerNorm(query_dim)
            self.attn_drop = nn.Dropout(dropout)
            self.ffn_norm = nn.LayerNorm(query_dim)
            self.ffn = nn.Sequential(
                nn.Linear(query_dim, query_dim * 2),
                nn.SiLU(),
                nn.Dropout(dropout),
                nn.Linear(query_dim * 2, query_dim),
                nn.Dropout(dropout),
            )

            # Unified per-drug Query2Label readout + global context + clean 7-channel skip + co-occurrence
            self.cls_weight = nn.Parameter(torch.randn(num_meds, query_dim) * (query_dim**-0.5))
            self.cls_bias = nn.Parameter(torch.full((num_meds,), -2.5))
            self.global_cls = nn.Linear(query_dim, num_meds)
            self.channel_weights = nn.Parameter(torch.zeros(num_drug_channels, num_meds))

            self.cooc_weight = nn.Parameter(torch.zeros(num_meds, num_meds))
            if cooc_init is not None and cooc_init.shape == (num_meds, num_meds):
                with torch.no_grad():
                    self.cooc_weight.copy_(cooc_init)
                    self.cooc_weight.fill_diagonal_(0.0)
            self.cooc_scale = nn.Parameter(torch.tensor(0.25))

            self.iou_log_tau = nn.Parameter(torch.tensor(math.log(2.5)))
            self.iou_bias = nn.Parameter(torch.tensor(-0.85))

        def forward(
            self,
            seq_hidden: torch.Tensor,
            attention_mask: torch.Tensor,
            drug_signals: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            """
            `seq_hidden`: `[B, L, D_llm]` (bf16/fp32)
            `attention_mask`: `[B, L]` (`1` for valid tokens, `0` for pad)
            `drug_signals`: `[B, C, M]`
            """
            bsz, seq_len, _ = seq_hidden.shape
            h_f = self.kv_norm(seq_hidden.float())

            # Global pooled context (mean over valid tokens || last valid token)
            mask_f = attention_mask.float().unsqueeze(-1)  # [B, L, 1]
            mean_h = (h_f * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)
            last_idxs = (attention_mask.sum(dim=1) - 1).clamp(min=0)
            last_h = h_f[torch.arange(bsz, device=h_f.device), last_idxs]
            g_ctx = self.global_proj(torch.cat([mean_h, last_h], dim=-1))  # [B, d_q]

            # Build 593 queries `[B, num_heads, M, head_dim]`
            if self.init_q_map is not None and self.seed_drug_emb is not None:
                q_base = self.drug_queries + self.init_q_map(self.seed_drug_emb)
            else:
                q_base = self.drug_queries
            q = self.q_norm(q_base.unsqueeze(0) + 0.25 * g_ctx.unsqueeze(1))  # [B, M, d_q]

            k = self.k_proj(h_f)  # [B, L, d_q]
            v = self.v_proj(h_f)  # [B, L, d_q]

            q_h = q.view(bsz, self.num_meds, self.num_heads, self.head_dim).transpose(1, 2)
            k_h = k.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
            v_h = v.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

            attn_bias = torch.where(
                attention_mask[:, None, None, :].bool(),
                torch.zeros((bsz, 1, 1, seq_len), dtype=q_h.dtype, device=q_h.device),
                torch.full((bsz, 1, 1, seq_len), -1e4, dtype=q_h.dtype, device=q_h.device),
            )
            attn_out = F.scaled_dot_product_attention(
                q_h,
                k_h,
                v_h,
                attn_mask=attn_bias,
                dropout_p=self.attn_drop.p if self.training else 0.0,
            )  # [B, H, M, hd]
            z = q + attn_out.transpose(1, 2).reshape(bsz, self.num_meds, self.query_dim)
            z = z + self.ffn(self.ffn_norm(z))  # [B, M, d_q]

            q_logits = (z * self.cls_weight.unsqueeze(0)).sum(dim=-1) + self.cls_bias
            ch_skip = (drug_signals.float() * self.channel_weights.unsqueeze(0)).sum(dim=1)
            logits_0 = q_logits + ch_skip + self.global_cls(g_ctx)

            p0 = torch.sigmoid(logits_0)
            w_cooc = self.cooc_weight - torch.diag_embed(torch.diagonal(self.cooc_weight))
            logits = logits_0 + self.cooc_scale * F.linear(p0, w_cooc)

            tau = self.iou_log_tau.exp().clamp(min=0.5, max=8.0)
            iou_probs = torch.sigmoid(tau * (logits - self.iou_bias))
            return logits, iou_probs

except ImportError:
    pass
