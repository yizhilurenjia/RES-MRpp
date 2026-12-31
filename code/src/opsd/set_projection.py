from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence


@dataclass(frozen=True)
class ProjectionResult:
    sigma_star: list[str]
    y_hit: list[str]
    y_miss: list[str]
    tp_first_indices: list[int]
    fp_indices: list[int]
    dup_indices: list[int]


def static_lex_permutation(gold_drugs: Iterable[str]) -> list[str]:
    """Return canonical alphabetical order `sigma_0(Y*) = sort_lex(Y*)`."""
    return sorted({d.strip() for d in gold_drugs if d and d.strip()})


def project_nearest_permutation(
    emitted_drugs: Sequence[str],
    gold_drugs: Iterable[str],
) -> ProjectionResult:
    """Project `Y*` onto its permutation nearest to the on-policy rollout `emitted_drugs`."""
    gold_set = {d.strip() for d in gold_drugs if d and d.strip()}

    seen_any: set[str] = set()
    seen_tp: set[str] = set()
    y_hit: list[str] = []
    tp_first_indices: list[int] = []
    fp_indices: list[int] = []
    dup_indices: list[int] = []

    for idx, raw_drug in enumerate(emitted_drugs):
        d = raw_drug.strip()
        if not d:
            continue
        if d in seen_any:
            dup_indices.append(idx)
            continue
        seen_any.add(d)
        if d in gold_set:
            seen_tp.add(d)
            y_hit.append(d)
            tp_first_indices.append(idx)
        else:
            fp_indices.append(idx)

    y_miss = sorted(gold_set - seen_tp)
    sigma_star = y_hit + y_miss

    if len(sigma_star) != len(gold_set) or set(sigma_star) != gold_set:
        raise AssertionError("Internal error: sigma_star is not a valid permutation of gold_set")

    return ProjectionResult(
        sigma_star=sigma_star,
        y_hit=y_hit,
        y_miss=y_miss,
        tp_first_indices=tp_first_indices,
        fp_indices=fp_indices,
        dup_indices=dup_indices,
    )
