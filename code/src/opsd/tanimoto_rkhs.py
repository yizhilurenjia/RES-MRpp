"""Stage 1 Positive-Definite Tanimoto (Jaccard) Multi-Kernel Set-OPSD Module (`s1-v0.8.0`).

Core Mathematical Innovation:
  Because the target evaluation metric is set-level Jaccard (`|A cap B| / |A cup B|`),
  measuring inter-patient clinical similarity via the Positive-Definite Tanimoto / MinMax
  Mercer Kernel (Ralaivola et al., Neural Networks 2005; Bouchard et al., 2013):
      `K_Tan(u, v) = <u, v> / (||u||_2^2 + ||v||_2^2 - <u, v>)`
  aligns the Reproducing Kernel Hilbert Space (RKHS) geometry 1-to-1 with prescription Jaccard
  over ICD diagnosis/procedure sets, longitudinal drug profiles, and multi-modality clinical
  concepts, fused with 3-checkpoint Set-OPSD `Llama-3.2-3B` contextual representations and
  Set-OPSD `<think>` clinical reasoning n-grams.

  Strictly Stage 1:
    - Uses ONLY the 6 clean EHR fields (`curr_demographics`, `curr_diagnosis`, `curr_procedures`,
      `curr_note`, `history_text`, `history_drugs`) + Set-OPSD student `<think>/<answer>`.
    - ZERO access to `ddi_A_final.pkl`, `rag_*`, `input`, `output`, or `risk_boundary`.
"""

from __future__ import annotations

from collections import Counter
import math
import re
from typing import Any, Mapping, Sequence

import numpy as np

from src.data.prompt_builder import parse_list_field
from src.format.parser import MedVocab, parse_generation


class ReasoningAndRecentHistoryEncoder:
    """Fit-on-train-only TF-IDF encoder over most-recent `history_text` + Set-OPSD `<think>`."""

    def __init__(self, max_features: int = 12000, min_df: int = 2) -> None:
        self.max_features = max_features
        self.min_df = min_df
        self.vocab: dict[str, int] = {}
        self.idf: np.ndarray | None = None

    @staticmethod
    def _extract_tokens(
        record: Mapping[str, Any],
        think_recall: str,
        prec_raw_text: str,
        med_vocab: MedVocab,
    ) -> list[str]:
        last_ht = str(record.get("history_text") or "")[-1200:].lower()
        ws_h = [w for w in re.findall(r"[a-z0-9]+", last_ht) if len(w) >= 2]
        ws_t1 = [w for w in re.findall(r"[a-z0-9]+", (think_recall or "").lower()) if len(w) >= 2]
        pp = parse_generation(prec_raw_text, vocab=med_vocab)
        ws_t2 = [w for w in re.findall(r"[a-z0-9]+", (pp.think_text or "").lower()) if len(w) >= 2]

        bag = (
            [f"LHW::{w}" for w in ws_h]
            + [f"THK1::{w}" for w in ws_t1]
            + [f"THK2::{w}" for w in ws_t2]
            + [f"THKBG::{ws_t1[k]}_{ws_t1[k+1]}" for k in range(min(150, len(ws_t1) - 1))]
        )
        return bag

    def fit(
        self,
        records: Sequence[Mapping[str, Any]],
        think_recalls: Sequence[str],
        prec_raw_texts: Sequence[str],
        med_vocab: MedVocab,
    ) -> "ReasoningAndRecentHistoryEncoder":
        n = len(records)
        df: Counter[str] = Counter()
        for r, t1, t2 in zip(records, think_recalls, prec_raw_texts):
            for tok in set(self._extract_tokens(r, t1, t2, med_vocab)):
                df[tok] += 1

        kept = sorted(
            [(t, c) for t, c in df.items() if self.min_df <= c <= int(0.95 * n)],
            key=lambda x: (-x[1], x[0]),
        )[: self.max_features]
        self.vocab = {t: i for i, (t, _) in enumerate(kept)}
        self.idf = np.array(
            [1.0 + math.log((n + 1.0) / (c + 1.0)) for _, c in kept],
            dtype=np.float32,
        )
        return self

    def transform(
        self,
        records: Sequence[Mapping[str, Any]],
        think_recalls: Sequence[str],
        prec_raw_texts: Sequence[str],
        med_vocab: MedVocab,
    ) -> np.ndarray:
        assert self.idf is not None
        mat = np.zeros((len(records), len(self.vocab)), dtype=np.float32)
        for i, (r, t1, t2) in enumerate(zip(records, think_recalls, prec_raw_texts)):
            bag = self._extract_tokens(r, t1, t2, med_vocab)
            tf = Counter(self.vocab[t] for t in bag if t in self.vocab)
            if not tf:
                continue
            nsq = 0.0
            for idx, cnt in tf.items():
                v = (1.0 + math.log(float(cnt))) * float(self.idf[idx])
                mat[i, idx] = v
                nsq += v * v
            if nsq > 1e-12:
                mat[i] /= math.sqrt(nsq)
        return mat


class BinaryICDSetEncoder:
    """Fit-on-train-only binary indicator encoder over exact `curr_diagnosis` & `curr_procedures`."""

    def __init__(self, min_df: int = 2) -> None:
        self.min_df = min_df
        self.vocab: dict[str, int] = {}

    def fit(self, records: Sequence[Mapping[str, Any]]) -> "BinaryICDSetEncoder":
        df: Counter[str] = Counter()
        for r in records:
            s = {f"D::{d.lower().strip()}" for d in parse_list_field(r.get("curr_diagnosis"))} | {
                f"P::{p.lower().strip()}" for p in parse_list_field(r.get("curr_procedures"))
            }
            for tok in s:
                df[tok] += 1
        kept = sorted(t for t, c in df.items() if c >= self.min_df)
        self.vocab = {t: i for i, t in enumerate(kept)}
        return self

    def transform(self, records: Sequence[Mapping[str, Any]]) -> np.ndarray:
        mat = np.zeros((len(records), len(self.vocab)), dtype=np.float32)
        for i, r in enumerate(records):
            for d in parse_list_field(r.get("curr_diagnosis")):
                k = f"D::{d.lower().strip()}"
                idx = self.vocab.get(k)
                if idx is not None:
                    mat[i, idx] = 1.0
            for p in parse_list_field(r.get("curr_procedures")):
                k = f"P::{p.lower().strip()}"
                idx = self.vocab.get(k)
                if idx is not None:
                    mat[i, idx] = 1.0
        return mat


try:
    import torch

    def tanimoto_similarity_kernel(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """Exact Positive-Definite Tanimoto / MinMax Jaccard Kernel `<a, b> / (||a||^2 + ||b||^2 - <a, b>)`."""
        ab = a @ b.T
        na = (a * a).sum(dim=-1, keepdim=True)
        nb = (b * b).sum(dim=-1, keepdim=True).T
        denom = (na + nb - ab).clamp(min=1e-6)
        return ab / denom

    def compute_tanimoto_multiview_rkhs_kernel(
        h_a: torch.Tensor,
        x_a: torch.Tensor,
        xt_a: torch.Tensor,
        icd_a: torch.Tensor,
        dp_a: torch.Tensor,
        h_b: torch.Tensor,
        x_b: torch.Tensor,
        xt_b: torch.Tensor,
        icd_b: torch.Tensor,
        dp_b: torch.Tensor,
    ) -> torch.Tensor:
        """Composite Mercer Kernel combining Cosine, Positive-Definite Tanimoto, Poly-2/3, and RBF."""
        k_cos = 0.30 * (h_a @ h_b.T) + 0.36 * (x_a @ x_b.T) + 0.14 * (xt_a @ xt_b.T)
        k_tan_d = tanimoto_similarity_kernel(dp_a, dp_b)
        k_tan_icd = tanimoto_similarity_kernel(icd_a, icd_b)
        k_tan_x = tanimoto_similarity_kernel(x_a.clamp(min=0.0), x_b.clamp(min=0.0))

        k_base = (k_cos + 0.16 * k_tan_d + 0.12 * k_tan_icd + 0.12 * k_tan_x) / 1.20
        k_p2 = (k_base.clamp(min=0.0)) ** 2
        k_p3 = (k_base.clamp(min=0.0)) ** 3
        k_rbf = torch.exp(3.2 * (k_base - 1.0))
        return 0.40 * k_base + 0.28 * k_p2 + 0.12 * k_p3 + 0.20 * k_rbf

except ImportError:
    pass
