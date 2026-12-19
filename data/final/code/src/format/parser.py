"""Output format parser and 593-medication vocabulary matcher for Stage 1 Set-OPSD.

Enforces:
- Hard XML tag validation on `<think>...</think>` and `<answer>...</answer>` only
  (3-part structure inside `<think>` remains a soft prompt guide).
- Semicolon (`;`) splitting inside `<answer>` so comma-containing medication names
  (e.g., `Sodium phosphate, monobasic`) are never corrupted.
- Exact-case and case-insensitive matching against `meta/meds.txt` (593 medications).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

SPECIAL_EOS_MARKERS = (
    "<|eot_id|>",
    "<|end_of_text|>",
    "<|eom_id|>",
    "</s>",
)

STRICT_WRAPPER_RE = re.compile(
    r"^\s*<think>(?P<think>.*?)</think>\s*<answer>(?P<answer>.*?)</answer>\s*$",
    re.DOTALL,
)
THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
ANSWER_BLOCK_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
FORBIDDEN_INNER_TAG_RE = re.compile(r"</?(?:think|answer)>", re.IGNORECASE)

PRIVILEGED_LEAK_PATTERNS = (
    re.compile(r"\bverified\s+(?:target\s+)?prescription\b", re.IGNORECASE),
    re.compile(r"\bprivileged\s+(?:teacher|context|reference|sequence|hint)\b", re.IGNORECASE),
    re.compile(r"\bprovided\s+(?:target\s+)?sequence\b", re.IGNORECASE),
    re.compile(r"\bgiven\s+(?:target\s+)?(?:answer|prescription\s+sequence)\b", re.IGNORECASE),
    re.compile(r"\breference\s+sequence\s+above\b", re.IGNORECASE),
)


class MedVocab:
    """593-medication canonical vocabulary with exact & case-insensitive lookup."""

    def __init__(
        self,
        meds: Iterable[str],
        name2idx: Mapping[str, int] | None = None,
    ) -> None:
        cleaned = [m.strip() for m in meds if m and m.strip()]
        # Preserve unique canonical strings in input order while providing sorted list
        seen: set[str] = set()
        ordered: list[str] = []
        for m in cleaned:
            if m not in seen:
                seen.add(m)
                ordered.append(m)

        self.meds_list: list[str] = ordered
        self.sorted_meds: list[str] = sorted(ordered)
        self.exact_set: frozenset[str] = frozenset(ordered)
        self.lower_to_canonical: dict[str, str] = {}
        for m in ordered:
            low = m.lower()
            if low not in self.lower_to_canonical:
                self.lower_to_canonical[low] = m

        if name2idx is not None:
            self.name2idx: dict[str, int] = {str(k): int(v) for k, v in name2idx.items()}
        else:
            self.name2idx = {m: i for i, m in enumerate(ordered)}

    @classmethod
    def from_files(
        cls,
        meds_txt_path: str | Path,
        name2idx_json_path: str | Path | None = None,
    ) -> "MedVocab":
        with open(meds_txt_path, "r", encoding="utf-8") as f:
            meds = [line.strip() for line in f if line.strip()]
        name2idx = None
        if name2idx_json_path is not None:
            with open(name2idx_json_path, "r", encoding="utf-8") as f:
                name2idx = json.load(f)
        return cls(meds=meds, name2idx=name2idx)

    def __len__(self) -> int:
        return len(self.meds_list)

    def is_exact_valid(self, name: str) -> bool:
        return name in self.exact_set

    def normalize_case(self, name: str) -> str | None:
        return self.lower_to_canonical.get(name.strip().lower())


@dataclass
class ParsedGeneration:
    raw_text: str
    cleaned_text: str
    format_ok: bool
    has_think_tags: bool
    has_answer_tags: bool
    think_text: str
    answer_text: str
    raw_items: list[str]
    exact_valid_seq: list[str]
    exact_unique_drugs: list[str]
    exact_oov_items: list[str]
    ci_valid_seq: list[str]
    ci_unique_drugs: list[str]
    ci_oov_items: list[str]
    raw_duplicate_count: int
    exact_duplicate_count: int


def strip_special_eos(text: str) -> str:
    out = text
    changed = True
    while changed:
        changed = False
        stripped = out.rstrip()
        for marker in SPECIAL_EOS_MARKERS:
            if stripped.endswith(marker):
                out = stripped[: -len(marker)]
                changed = True
                break
    return out.strip()


def canonicalize_drug_set(drugs: Iterable[str]) -> list[str]:
    """Deduplicate and sort medication names in canonical lexicographical order."""
    return sorted({d.strip() for d in drugs if d and d.strip()})


def format_answer_block(drugs: Sequence[str], leading_space: bool = True) -> str:
    """Format medication sequence as `<answer> Med1; Med2</answer>`."""
    cleaned = [d.strip() for d in drugs if d and d.strip()]
    if not cleaned:
        return "<answer></answer>"
    prefix = "<answer> " if leading_space else "<answer>"
    return f"{prefix}{'; '.join(cleaned)}</answer>"


def split_answer_items(answer_body: str) -> list[str]:
    """Split `<answer>` body strictly on `;` while preserving internal commas."""
    if not answer_body or not answer_body.strip():
        return []
    items: list[str] = []
    for chunk in answer_body.split(";"):
        s = chunk.strip()
        if s:
            items.append(s)
    return items


def check_privileged_leakage(think_text: str) -> bool:
    """Return True if `<think>` leaks references to the privileged teacher sequence."""
    if not think_text:
        return False
    return any(pat.search(think_text) is not None for pat in PRIVILEGED_LEAK_PATTERNS)


def parse_generation(
    text: str,
    vocab: MedVocab | Iterable[str] | None = None,
) -> ParsedGeneration:
    """Parse model output, check `<think>/<answer>` contract, and match 593-drug vocab."""
    if vocab is not None and not isinstance(vocab, MedVocab):
        med_vocab: MedVocab | None = MedVocab(vocab)
    else:
        med_vocab = vocab

    cleaned = strip_special_eos(text or "")
    strict_m = STRICT_WRAPPER_RE.match(cleaned)

    if strict_m is not None:
        think_body = strict_m.group("think")
        answer_body = strict_m.group("answer")
        nested_bad = (
            FORBIDDEN_INNER_TAG_RE.search(think_body) is not None
            or FORBIDDEN_INNER_TAG_RE.search(answer_body) is not None
        )
        has_think_tags = True
        has_answer_tags = True
        format_ok = (not nested_bad) and bool(think_body.strip())
    else:
        think_matches = THINK_BLOCK_RE.findall(cleaned)
        answer_matches = ANSWER_BLOCK_RE.findall(cleaned)
        has_think_tags = len(think_matches) > 0
        has_answer_tags = len(answer_matches) > 0
        think_body = think_matches[0] if has_think_tags else ""
        answer_body = answer_matches[-1] if has_answer_tags else ""
        format_ok = False

    raw_items = split_answer_items(answer_body) if has_answer_tags else []

    seen_raw_lower: set[str] = set()
    raw_dup_count = 0
    for item in raw_items:
        low = item.lower()
        if low in seen_raw_lower:
            raw_dup_count += 1
        else:
            seen_raw_lower.add(low)

    exact_valid_seq: list[str] = []
    exact_unique_drugs: list[str] = []
    exact_oov_items: list[str] = []
    ci_valid_seq: list[str] = []
    ci_unique_drugs: list[str] = []
    ci_oov_items: list[str] = []

    if med_vocab is None:
        exact_valid_seq = list(raw_items)
        seen_ex: set[str] = set()
        for item in exact_valid_seq:
            if item not in seen_ex:
                seen_ex.add(item)
                exact_unique_drugs.append(item)
        ci_valid_seq = list(exact_valid_seq)
        ci_unique_drugs = list(exact_unique_drugs)
    else:
        seen_ex = set()
        seen_ci: set[str] = set()
        for item in raw_items:
            if med_vocab.is_exact_valid(item):
                exact_valid_seq.append(item)
                if item not in seen_ex:
                    seen_ex.add(item)
                    exact_unique_drugs.append(item)
            else:
                exact_oov_items.append(item)

            canon = med_vocab.normalize_case(item)
            if canon is not None:
                ci_valid_seq.append(canon)
                if canon not in seen_ci:
                    seen_ci.add(canon)
                    ci_unique_drugs.append(canon)
            else:
                ci_oov_items.append(item)

    exact_dup_count = len(exact_valid_seq) - len(exact_unique_drugs)

    return ParsedGeneration(
        raw_text=text,
        cleaned_text=cleaned,
        format_ok=format_ok,
        has_think_tags=has_think_tags,
        has_answer_tags=has_answer_tags,
        think_text=think_body.strip(),
        answer_text=answer_body.strip(),
        raw_items=raw_items,
        exact_valid_seq=exact_valid_seq,
        exact_unique_drugs=exact_unique_drugs,
        exact_oov_items=exact_oov_items,
        ci_valid_seq=ci_valid_seq,
        ci_unique_drugs=ci_unique_drugs,
        ci_oov_items=ci_oov_items,
        raw_duplicate_count=raw_dup_count,
        exact_duplicate_count=exact_dup_count,
    )
