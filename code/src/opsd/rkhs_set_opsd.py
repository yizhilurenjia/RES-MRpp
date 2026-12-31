"""Stage 1 Multi-Modality Longitudinal & Representer-Theorem RKHS Set-OPSD Module (`s1-v0.7.0`).

Strictly Stage 1 (`ZERO` DDI access, `ZERO` legacy `input`/`output`/`rag_*`/`risk_boundary` access):
  1. Parses multi-visit longitudinal trajectories (`last_visit_drugs`, `visit_persistence`,
     `New / Persistent / Resolved` diagnoses & procedures) and salt-stripped + US-to-INN
     normalized `medication on admission` & `allergies` strictly from the 6 clean EHR fields.
  2. Constructs multi-view unit-normalized clinical embeddings and Representer-Theorem
     Multi-Kernel Hilbert Space (`Degree-1 + Degree-2 + Exponential Cosine`) predictors
     paired with a Co-Occurrence Calibrated Neural Set Head.
"""

from __future__ import annotations

import ast
from collections import Counter
import math
import re
from typing import Any, Mapping, Sequence

import numpy as np

from src.data.prompt_builder import deduplicate_preserve_order, parse_list_field
from src.format.parser import MedVocab, parse_generation
from src.opsd.e2e_query_set_model import US_TO_INN_SYNONYMS
from src.opsd.latent_set_head import extract_note_sections

EXTRA_INN_SYNONYMS: dict[str, list[str]] = {
    "Sertraline": ["zoloft"],
    "Trimethoprim": ["bactrim", "septra", "tmp-smx", "cotrimoxazole"],
    "Sulfamethoxazole": ["bactrim", "septra", "tmp-smx", "cotrimoxazole"],
    "Isosorbide mononitrate": ["imdur", "ismo", "monoket"],
    "Citalopram": ["celexa"],
    "Escitalopram": ["lexapro"],
    "Paroxetine": ["paxil"],
    "Fluoxetine": ["prozac"],
    "Duloxetine": ["cymbalta"],
    "Venlafaxine": ["effexor"],
    "Mirtazapine": ["remeron"],
    "Trazodone": ["trazadone", "desyrel"],
    "Bupropion": ["wellbutrin", "zyban"],
    "Hydrochlorothiazide": ["hctz", "microzide"],
    "Torasemide": ["torsemide", "demadex"],
    "Bumetanide": ["bumex"],
    "Ursodeoxycholic acid": ["ursodiol", "actigall", "urso"],
    "Esomeprazole": ["nexium"],
    "Fluticasone propionate": ["flovent", "flonase", "advair"],
    "Alendronic acid": ["alendronate", "fosamax"],
    "Ezetimibe": ["zetia"],
    "Mycophenolate mofetil": ["cellcept"],
    "Mycophenolic acid": ["myfortic", "cellcept"],
    "Tacrolimus": ["prograf"],
    "Ciclosporin": ["cyclosporine", "neoral", "sandimmune"],
    "Ascorbic acid": ["vit c", "vitamin c"],
    "Donepezil": ["aricept"],
    "Memantine": ["namenda"],
    "Piperacillin": ["zosyn"],
    "Tazobactam": ["zosyn"],
    "Amoxicillin": ["augmentin"],
    "Clavulanic acid": ["augmentin"],
    "Ampicillin": ["unasyn"],
    "Sulbactam": ["unasyn"],
    "Carbidopa": ["sinemet"],
    "Levodopa": ["sinemet"],
    "Potassium chloride": ["potassium", "kcl", "k-dur", "klor-con"],
    "Ergocalciferol": ["vitamin d", "vit d", "drisdol"],
    "Calcitriol": ["rocaltrol"],
    "Folic acid": ["folate", "nephrocaps"],
    "Cyanocobalamin": ["vit b12", "b12"],
    "Pyridoxine": ["vit b6", "vitamin b6"],
    "Phylloquinone": ["vitamin k", "phytonadione", "mephyton"],
}

SALT_MODIFIER_WORDS: frozenset[str] = frozenset(
    {
        "sodium",
        "potassium",
        "calcium",
        "magnesium",
        "hydrochloride",
        "hcl",
        "sulfate",
        "tartrate",
        "succinate",
        "besylate",
        "maleate",
        "fumarate",
        "acetate",
        "citrate",
        "phosphate",
        "bromide",
        "chloride",
        "nitrate",
        "mononitrate",
        "dinitrate",
        "propionate",
        "dipropionate",
        "valerate",
        "lactate",
        "gluconate",
        "carbonate",
        "bicarbonate",
        "hydroxide",
        "oxide",
        "alfa",
        "beta",
        "xr",
        "er",
        "sr",
        "xl",
        "cr",
        "ec",
        "dr",
        "hd",
    }
)


def build_stem_synonym_index(
    idx_to_med: Sequence[str],
    name2idx: Mapping[str, int],
) -> dict[str, list[int]]:
    stem_map: dict[str, list[int]] = {}
    for idx, med in enumerate(idx_to_med):
        low = med.lower()
        stem_map.setdefault(low, []).append(idx)
        toks = [w for w in re.findall(r"[a-z0-9]+", low) if w not in SALT_MODIFIER_WORDS and len(w) >= 4]
        if len(toks) == 1 and idx not in stem_map.setdefault(toks[0], []):
            stem_map[toks[0]].append(idx)

    for syn_dict in (US_TO_INN_SYNONYMS, EXTRA_INN_SYNONYMS):
        for canon, aliases in syn_dict.items():
            c_idx = name2idx.get(canon)
            if c_idx is None:
                continue
            for al in aliases:
                lst = stem_map.setdefault(al.lower(), [])
                if c_idx not in lst:
                    lst.append(c_idx)
    return stem_map


def parse_prior_visits_from_history_text(history_text: str) -> list[dict[str, list[str]]]:
    blocks = re.split(r"(?=-\s*Visit\s+Date\s*:)", str(history_text or ""))
    visits: list[dict[str, list[str]]] = []
    for b in blocks:
        b = b.strip()
        if not b.startswith("- Visit Date:"):
            continue
        diags: list[str] = []
        procs: list[str] = []
        drugs: list[str] = []
        m_d = re.search(r"\|\s*Diagnoses\s*:\s*(\[[^\]]*\])", b)
        if m_d:
            try:
                diags = [str(x).strip() for x in ast.literal_eval(m_d.group(1))]
            except Exception:
                pass
        m_p = re.search(r"\|\s*Procedures\s*:\s*(\[[^\]]*\])", b)
        if m_p:
            try:
                procs = [str(x).strip() for x in ast.literal_eval(m_p.group(1))]
            except Exception:
                pass
        m_dr = re.search(r"\|\s*Drugs\s*:\s*(\[[^\]]*\])", b)
        if m_dr:
            try:
                drugs = [str(x).strip() for x in ast.literal_eval(m_dr.group(1))]
            except Exception:
                pass
        visits.append({"diags": diags, "procs": procs, "drugs": drugs})
    return visits


def parse_admission_medication_items(curr_note: str) -> list[str]:
    m = re.search(
        r"medication(?:s)?\s+on\s+admission\s*:\s*\[([^\]]*)\]",
        str(curr_note or ""),
        flags=re.IGNORECASE | re.DOTALL,
    )
    if not m or not m.group(1).strip():
        return []
    return [x.strip().strip("'\"") for x in m.group(1).split(",") if x.strip()]


def extract_10ch_longitudinal_drug_signals(
    records: Sequence[Mapping[str, Any]],
    rollout_recall_texts: Sequence[str],
    rollout_prec_texts: Sequence[str],
    vocab: MedVocab,
    idx_to_med: Sequence[str],
) -> tuple[np.ndarray, list[str]]:
    """Extract `[N, 10, 593]` longitudinal & Set-OPSD drug channels strictly from clean inputs."""
    n = len(records)
    num_meds = len(idx_to_med)
    out = np.zeros((n, 10, num_meds), dtype=np.float32)
    thinks: list[str] = []
    stem_map = build_stem_synonym_index(idx_to_med, vocab.name2idx)

    for i, (r, rt, pt) in enumerate(zip(records, rollout_recall_texts, rollout_prec_texts)):
        for d in deduplicate_preserve_order(parse_list_field(r.get("history_drugs"))):
            idx = vocab.name2idx.get(d)
            if idx is not None:
                out[i, 0, idx] = 1.0

        visits = parse_prior_visits_from_history_text(str(r.get("history_text") or ""))
        if visits:
            n_v = float(len(visits))
            for d in visits[-1]["drugs"]:
                idx = vocab.name2idx.get(d)
                if idx is not None:
                    out[i, 1, idx] = 1.0
            counts = Counter(d for v in visits for d in set(v["drugs"]))
            last_set = set(visits[-1]["drugs"])
            for d, cnt in counts.items():
                idx = vocab.name2idx.get(d)
                if idx is not None:
                    out[i, 2, idx] = cnt / n_v
                    if cnt >= 2:
                        out[i, 3, idx] = 1.0
                    elif d not in last_set and len(visits) >= 2:
                        out[i, 4, idx] = 1.0
        else:
            out[i, 1] = out[i, 0]
            out[i, 2] = out[i, 0]

        note_str = str(r.get("curr_note") or "")
        np_sec = extract_note_sections(note_str)
        for item in parse_admission_medication_items(note_str):
            ilow = item.lower().strip()
            if ilow in stem_map:
                for idx in stem_map[ilow]:
                    out[i, 5, idx] = 1.0
            toks = [w for w in re.findall(r"[a-z0-9]+", ilow) if w not in SALT_MODIFIER_WORDS and len(w) >= 4]
            for w in toks:
                if w in stem_map and len(stem_map[w]) <= 2:
                    for idx in stem_map[w]:
                        out[i, 5, idx] = 1.0

        adm_low = np_sec["adm_meds_low"]
        all_low = np_sec["allergies_low"]
        for idx, med in enumerate(idx_to_med):
            ml = med.lower()
            if len(ml) >= 3:
                if adm_low and ml in adm_low:
                    out[i, 5, idx] = 1.0
                if all_low and ml in all_low:
                    out[i, 6, idx] = 1.0

        pr = parse_generation(rt, vocab=vocab)
        thinks.append(pr.think_text)
        for d in pr.exact_unique_drugs:
            idx = vocab.name2idx.get(d)
            if idx is not None:
                out[i, 7, idx] = 1.0

        tlow = (pr.think_text or "").lower()
        if tlow:
            for idx, med in enumerate(idx_to_med):
                if len(med) >= 3 and med.lower() in tlow:
                    out[i, 8, idx] = 1.0

        pp = parse_generation(pt, vocab=vocab)
        for d in pp.exact_unique_drugs:
            idx = vocab.name2idx.get(d)
            if idx is not None:
                out[i, 9, idx] = 1.0

    return out, thinks


def extract_5modality_token_bags(record: Mapping[str, Any]) -> list[list[str]]:
    diags = parse_list_field(record.get("curr_diagnosis"))
    procs = parse_list_field(record.get("curr_procedures"))
    visits = parse_prior_visits_from_history_text(str(record.get("history_text") or ""))
    prev_diags = {re.sub(r"[^a-z0-9]+", "_", d.lower()).strip("_") for v in visits for d in v["diags"]}
    prev_procs = {re.sub(r"[^a-z0-9]+", "_", p.lower()).strip("_") for v in visits for p in v["procs"]}

    m_diag: list[str] = []
    m_proc: list[str] = []
    m_delta: list[str] = []
    m_note: list[str] = []
    m_adm: list[str] = []

    curr_d_norm: set[str] = set()
    for d in diags:
        dn = re.sub(r"[^a-z0-9]+", "_", d.lower()).strip("_")
        if dn:
            curr_d_norm.add(dn)
            m_diag.append(f"D::{dn}")
            ws = [w for w in dn.split("_") if len(w) >= 2]
            m_diag.extend(f"DW::{w}" for w in ws)
            m_diag.extend(f"DBG::{ws[k]}_{ws[k+1]}" for k in range(len(ws) - 1))
            m_delta.append(f"DPERSIST::{dn}" if dn in prev_diags else f"DNEW::{dn}")
    for pd in prev_diags - curr_d_norm:
        if pd:
            m_delta.append(f"DRESOLV::{pd}")

    curr_p_norm: set[str] = set()
    for p in procs:
        pn = re.sub(r"[^a-z0-9]+", "_", p.lower()).strip("_")
        if pn:
            curr_p_norm.add(pn)
            m_proc.append(f"P::{pn}")
            ws = [w for w in pn.split("_") if len(w) >= 2]
            m_proc.extend(f"PW::{w}" for w in ws)
            if pn not in prev_procs:
                m_delta.append(f"PNEW::{pn}")
    for pp in prev_procs - curr_p_norm:
        if pp:
            m_delta.append(f"PRESOLV::{pp}")

    demo = str(record.get("curr_demographics") or "").lower()
    note = str(record.get("curr_note") or "").lower()
    m_note.extend(f"DEMO::{w}" for w in re.findall(r"[a-z0-9]+", demo))
    nws = [w for w in re.findall(r"[a-z0-9]+", note) if len(w) >= 2]
    m_note.extend(f"NW::{w}" for w in nws)
    m_note.extend(f"NBG::{nws[k]}_{nws[k+1]}" for k in range(len(nws) - 1))

    for item in parse_admission_medication_items(note):
        inorm = re.sub(r"[^a-z0-9]+", "_", item.lower()).strip("_")
        if inorm:
            m_adm.append(f"ADM_EX::{inorm}")
            for w in inorm.split("_"):
                if len(w) >= 3 and w not in SALT_MODIFIER_WORDS:
                    m_adm.append(f"ADM_STEM::{w}")

    return [m_diag, m_proc, m_delta, m_note, m_adm]


class MultiModalityClinicalEncoder:
    """Separately L2-normalized 5-modality structured clinical TF-IDF encoder (fit on `train` only)."""

    def __init__(
        self,
        caps: tuple[int, int, int, int, int] = (7500, 3500, 6500, 11000, 5000),
        modality_weights: tuple[float, float, float, float, float] = (1.30, 1.20, 0.90, 1.00, 1.35),
        min_df: int = 2,
    ) -> None:
        self.caps = caps
        self.modality_weights = modality_weights
        self.min_df = min_df
        self.vocabs: list[dict[str, int]] = []
        self.idfs: list[np.ndarray] = []

    def fit(self, records: Sequence[Mapping[str, Any]]) -> "MultiModalityClinicalEncoder":
        n = len(records)
        dfs = [Counter() for _ in range(5)]
        for r in records:
            for m_i, bag in enumerate(extract_5modality_token_bags(r)):
                for tok in set(bag):
                    dfs[m_i][tok] += 1

        self.vocabs, self.idfs = [], []
        for m_i, cap in enumerate(self.caps):
            kept = [(t, c) for t, c in dfs[m_i].items() if c >= self.min_df and c <= int(0.96 * n)]
            kept.sort(key=lambda x: (-x[1], x[0]))
            kept = kept[:cap]
            self.vocabs.append({t: idx for idx, (t, _) in enumerate(kept)})
            self.idfs.append(
                np.array([1.0 + math.log((n + 1.0) / (c + 1.0)) for _, c in kept], dtype=np.float32)
            )
        return self

    def transform(self, records: Sequence[Mapping[str, Any]]) -> np.ndarray:
        blocks: list[np.ndarray] = []
        all_bags = [extract_5modality_token_bags(r) for r in records]
        n = len(records)
        for m_i in range(5):
            voc = self.vocabs[m_i]
            idf = self.idfs[m_i]
            w_mod = self.modality_weights[m_i]
            mat = np.zeros((n, len(voc)), dtype=np.float32)
            for r_i, bags in enumerate(all_bags):
                tf = Counter(voc[t] for t in bags[m_i] if t in voc)
                if not tf:
                    continue
                nsq = 0.0
                for idx, cnt in tf.items():
                    v = (1.0 + math.log(float(cnt))) * float(idf[idx])
                    mat[r_i, idx] = v
                    nsq += v * v
                if nsq > 1e-12:
                    mat[r_i] *= w_mod / math.sqrt(nsq)
            blocks.append(mat)
        return np.concatenate(blocks, axis=1)


try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    def compute_rkhs_multikernel(
        h_a: torch.Tensor,
        x_a: torch.Tensor,
        d_a: torch.Tensor,
        h_b: torch.Tensor,
        x_b: torch.Tensor,
        d_b: torch.Tensor,
    ) -> torch.Tensor:
        """Multi-scale RKHS kernel combining Degree-1, Degree-2, Degree-3, and RBF-Cosine."""
        k_h = h_a @ h_b.T
        k_x = x_a @ x_b.T
        k_d = d_a @ d_b.T
        k_lin = 0.35 * k_h + 0.45 * k_x + 0.20 * k_d
        k_poly2 = (k_lin.clamp(min=0.0)) ** 2
        k_poly3 = (k_lin.clamp(min=0.0)) ** 3
        k_exp = torch.exp(3.0 * (k_lin - 1.0))
        return 0.42 * k_lin + 0.30 * k_poly2 + 0.08 * k_poly3 + 0.20 * k_exp

    class RKHSCoocChannelCalibrator(nn.Module):
        """Stage 1 RKHS + Longitudinal Channel + Train Co-Occurrence Set Calibrator (Zero DDI)."""

        def __init__(
            self,
            num_meds: int = 593,
            num_ch: int = 10,
            cooc_init: torch.Tensor | None = None,
        ) -> None:
            super().__init__()
            self.w_rkhs_logit = nn.Parameter(torch.full((num_meds,), 3.4))
            self.w_rkhs_lin = nn.Parameter(torch.full((num_meds,), 2.0))
            self.w_nn_logit = nn.Parameter(torch.full((num_meds,), 0.25))
            self.ch_w = nn.Parameter(torch.zeros(num_ch, num_meds))
            self.bias = nn.Parameter(torch.full((num_meds,), -2.6))

            self.cooc = nn.Parameter(torch.zeros(num_meds, num_meds))
            if cooc_init is not None and cooc_init.shape == (num_meds, num_meds):
                with torch.no_grad():
                    self.cooc.copy_(cooc_init)
                    self.cooc.fill_diagonal_(0.0)
            self.cooc_s = nn.Parameter(torch.tensor(0.22))
            self.iou_log_tau = nn.Parameter(torch.tensor(math.log(2.5)))
            self.iou_bias = nn.Parameter(torch.tensor(-0.85))

        def forward(
            self,
            p_rkhs: torch.Tensor,
            p_nn: torch.Tensor,
            d_sig: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            pr = p_rkhs.clamp(1e-4, 1.0 - 1e-4)
            pn = p_nn.clamp(1e-4, 1.0 - 1e-4)
            l_rkhs = torch.log(pr / (1.0 - pr))
            l_nn = torch.log(pn / (1.0 - pn))
            l0 = (
                self.w_rkhs_logit.abs() * 0.25 * l_rkhs
                + self.w_rkhs_lin.abs() * p_rkhs
                + self.w_nn_logit.abs() * l_nn
                + (d_sig * self.ch_w.unsqueeze(0)).sum(dim=1)
                + self.bias
            )
            wc = self.cooc - torch.diag_embed(torch.diagonal(self.cooc))
            logits = l0 + self.cooc_s * F.linear(torch.sigmoid(l0), wc)
            tau = self.iou_log_tau.exp().clamp(0.5, 8.0)
            return logits, torch.sigmoid(tau * (logits - self.iou_bias))

except ImportError:
    pass
