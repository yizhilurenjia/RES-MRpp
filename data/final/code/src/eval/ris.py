"""RES-MR Risk-Index Score (RIS) evaluator using Same-Space Centered DFD VIB (Mode B).

Formula (RES-MR, arXiv:2610.14474):
    RIS = (1 / |U|) * sum_{i in U} (1 / |m_hat_i|) * sum_{d in m_hat_i}
          max(0, cos(mu_risk(d), v_neg_i) - B_i) / (1 - B_i)

Mode B (Same-Space Centered DFD VIB):
  - Drug risk embeddings `mu_risk(d)` come from `drug_dual_factor_cache.pt`
    (centered isotropic 128-dim DFD VIB projections from `Qwen3-Embedding-8B`,
    covering 593/593 MIMIC-III drugs and matching Stage 2 `C_risk` training).
  - Patient negative risk prototype `v_neg_i` is computed strictly in the SAME
    cache space as the L2-normalized mean of `mu_risk(d')` over `rag_negative`.
  - Personalized risk boundary `B_i` comes from each sample's `risk_boundary`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

from src.format.parser import MedVocab, parse_generation
from src.stage2.rapo_reward import DrugRiskVectorCache

_DRUG_LIST_KEYS = ("pred_drugs", "predicted_drugs", "drugs", "meds", "prediction_drugs")
_TEXT_GEN_KEYS = ("generation", "prediction", "raw_output", "output")


def _dedup_clean_drugs(items: Sequence[Any]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        s = str(item).strip()
        if not s:
            continue
        k = s.lower()
        if k not in seen:
            seen.add(k)
            out.append(s)
    return out


def extract_drug_list(
    record: Any,
    vocab: MedVocab | None = None,
    field: str | None = None,
) -> list[str]:
    """Extract a deduplicated drug list from a prediction record or raw generation."""
    if isinstance(record, list):
        return _dedup_clean_drugs(record)
    if isinstance(record, str):
        if vocab is not None:
            return list(parse_generation(record, vocab).exact_unique_drugs)
        return _dedup_clean_drugs([x.strip() for x in record.split(";") if x.strip()])
    if not isinstance(record, dict):
        raise TypeError(f"Unsupported prediction record type: {type(record)}")

    if field is not None:
        if field not in record:
            raise KeyError(f"Requested field {field!r} not found in record keys: {list(record.keys())}")
        val = record[field]
        return extract_drug_list(val, vocab=vocab, field=None)

    for k in _DRUG_LIST_KEYS:
        if k in record and isinstance(record[k], list):
            return _dedup_clean_drugs(record[k])

    for k in _TEXT_GEN_KEYS:
        if k in record and isinstance(record[k], str):
            return extract_drug_list(record[k], vocab=vocab, field=None)

    if "target" in record and isinstance(record["target"], list):
        return _dedup_clean_drugs(record["target"])

    raise KeyError(
        f"Could not locate drug list or generation text in record keys: {list(record.keys())}. "
        "Pass --field explicitly if using a custom key."
    )


def load_prediction_file(
    path: str | Path,
    vocab: MedVocab | None = None,
    field: str | None = None,
) -> list[list[str]]:
    """Load predicted drug sets from a `.jsonl` or `.json` file."""
    p = Path(path)
    if p.suffix.lower() == ".json":
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, list):
            raise ValueError(f"Expected JSON list in {p}, got {type(data)}")
        return [extract_drug_list(rec, vocab=vocab, field=field) for rec in data]

    out: list[list[str]] = []
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            out.append(extract_drug_list(json.loads(line), vocab=vocab, field=field))
    return out


def compute_ris_metrics(
    records: Sequence[dict[str, Any]],
    pred_drug_lists: Sequence[Sequence[str]],
    risk_cache: DrugRiskVectorCache,
    *,
    default_boundary: float = 0.50,
) -> dict[str, Any]:
    """Compute RES-MR RIS under Mode B (centered DFD VIB cache, same-space `v_neg`)."""
    if len(records) != len(pred_drug_lists):
        raise ValueError(
            f"Length mismatch: data split has {len(records)} records, "
            f"but predictions have {len(pred_drug_lists)} entries."
        )
    if not risk_cache.risk_vecs:
        raise ValueError("risk_cache has empty risk_vecs; check drug_dual_factor_cache.pt path.")

    ris_all: list[float] = []
    ris_nonempty_neg: list[float] = []
    c_risk_all: list[float] = []
    viol_all = 0
    viol_nonempty_neg = 0
    matched_meds_per_patient: list[int] = []
    total_pred_meds = 0
    total_matched_meds = 0

    for rec, raw_drugs in zip(records, pred_drug_lists):
        b_raw = rec.get("risk_boundary")
        boundary = float(default_boundary if b_raw is None else b_raw)
        denom = max(1e-8, 1.0 - boundary)

        # Strictly compute v_neg in the SAME centered VIB risk vector space from `rag_negative`.
        rag_neg = rec.get("rag_negative") or []
        v_neg = risk_cache._mean_normalized(rag_neg, risk_cache.risk_vecs)

        drugs = _dedup_clean_drugs(raw_drugs)
        total_pred_meds += len(drugs)

        matched_vecs = []
        for d in drugs:
            dv = risk_cache.risk_vecs.get(d.strip().lower())
            if dv is not None:
                matched_vecs.append(dv)
        total_matched_meds += len(matched_vecs)
        matched_meds_per_patient.append(len(matched_vecs))

        if v_neg is None:
            ris_all.append(0.0)
            c_risk_all.append(0.0)
            continue

        if not matched_vecs:
            ris_all.append(0.0)
            ris_nonempty_neg.append(0.0)
            c_risk_all.append(0.0)
            continue

        norm_terms: list[float] = []
        raw_excesses: list[float] = []
        for dv in matched_vecs:
            sim = sum(a * b for a, b in zip(dv, v_neg))
            excess = max(0.0, float(sim) - boundary)
            raw_excesses.append(excess)
            norm_terms.append(excess / denom)

        p_ris = sum(norm_terms) / float(len(norm_terms))
        p_max_excess = max(raw_excesses)
        ris_all.append(p_ris)
        ris_nonempty_neg.append(p_ris)
        c_risk_all.append(p_max_excess)
        if p_max_excess > 0.0:
            viol_all += 1
            viol_nonempty_neg += 1

    n_all = len(records)
    n_neg = len(ris_nonempty_neg)
    return {
        "mode": "centered_vib_samespace_modeB",
        "n_patients": n_all,
        "n_nonempty_neg": n_neg,
        "ris": float(sum(ris_all) / max(1, n_all)),
        "ris_nonempty_neg": float(sum(ris_nonempty_neg) / max(1, n_neg)),
        "violation_rate_all": float(viol_all / max(1, n_all)),
        "violation_rate_nonempty_neg": float(viol_nonempty_neg / max(1, n_neg)),
        "mean_c_risk_max": float(sum(c_risk_all) / max(1, n_all)),
        "mean_matched_meds": float(sum(matched_meds_per_patient) / max(1, n_all)),
        "drug_match_rate": float(total_matched_meds / max(1, total_pred_meds)),
    }
