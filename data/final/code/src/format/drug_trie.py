"""593-Medication BPE Prefix Tries & Residual Frontier Calibration for Set-OPSD.

Handles the Llama-3 BPE boundary pitfall empirically identified on `meds.txt`:
- When `<answer>` touches the first drug (`<answer>Aspirin`), Llama-3 merges `>`
  with the drug's initial character on 346/593 drugs (`>A`, `>S`, etc.), whereas
  `; ` and `</answer>` have 0/593 merges.
- Canonical Stage 1 serialization therefore uses `<answer> Drug1; Drug2</answer>`
  (single space after `<answer>`), under which ALL slots (slot 1 AND slots 2..m)
  use the identical `" " + drug` BPE sequence (`trie_spaced`) with 0/593 merges.
- In addition, `DrugTrieIndex` also builds `trie_gt` (`">" + drug`) and
  `trie_plain` (`drug`) so unconstrained 0-shot or on-policy rollouts that omit
  the space after `<answer>` (`<answer>Drug1; Drug2</answer>`) are still aligned,
  parsed, and frontier-calibrated with 0 failures!

Bitmask acceleration:
- Every `TrieNode` stores arbitrary-precision Python `int` bitmasks (`terminal_bit`,
  `descendant_mask`, `full_mask`) over the 593 drugs, enabling exact subset
  frontier queries `NextTokens(Trie(R_t), u_t)` in microseconds, including all 17
  strict token-prefix drug pairs (e.g., `Calcium` vs `Calcium acetate`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

from .parser import SPECIAL_EOS_MARKERS


@dataclass
class TrieNode:
    children: dict[int, "TrieNode"] = field(default_factory=dict)
    terminal_drug_idx: int | None = None
    terminal_bit: int = 0
    descendant_mask: int = 0
    full_mask: int = 0


class PrefixTrie:
    """Token-level prefix trie with 593-bit integer subset reachability masks."""

    def __init__(self) -> None:
        self.root = TrieNode()
        self.drug_idx_to_tokens: dict[int, tuple[int, ...]] = {}
        self.tokens_to_drug_idx: dict[tuple[int, ...], int] = {}

    def insert(self, drug_idx: int, token_ids: Sequence[int]) -> None:
        seq = tuple(int(t) for t in token_ids)
        if not seq:
            raise ValueError(f"Empty token sequence for drug_idx={drug_idx}")
        if seq in self.tokens_to_drug_idx and self.tokens_to_drug_idx[seq] != drug_idx:
            other = self.tokens_to_drug_idx[seq]
            raise ValueError(
                f"Duplicate token sequence {seq} between drug_idx={drug_idx} and {other}"
            )

        bit = 1 << drug_idx
        self.drug_idx_to_tokens[drug_idx] = seq
        self.tokens_to_drug_idx[seq] = drug_idx

        path: list[TrieNode] = [self.root]
        node = self.root
        for tid in seq:
            child = node.children.get(tid)
            if child is None:
                child = TrieNode()
                node.children[tid] = child
            node = child
            path.append(node)

        node.terminal_drug_idx = drug_idx
        node.terminal_bit = bit
        node.full_mask = node.terminal_bit | node.descendant_mask

        # Propagate descendant_mask upward along ancestors
        for ancestor in reversed(path[:-1]):
            ancestor.descendant_mask |= bit
            ancestor.full_mask = ancestor.terminal_bit | ancestor.descendant_mask

    def match_exact(self, token_ids: Sequence[int]) -> int | None:
        return self.tokens_to_drug_idx.get(tuple(int(t) for t in token_ids))


@dataclass(frozen=True)
class SlotTokenSpan:
    """Token span `[start_tok, end_tok)` of one `;`-separated slot inside `<answer>`."""

    slot_idx: int
    start_tok: int
    end_tok: int
    token_ids: tuple[int, ...]
    raw_text: str
    matched_drug: str | None
    kind: str  # "tp_first" | "tp_dup" | "fp_dup" | "fp_vocab" | "oov"


@dataclass(frozen=True)
class StepFrontier:
    """Per-token Set-OPSD frontier calibration state inside `<answer>...</answer>`."""

    tok_pos: int
    emitted_token_id: int
    frontier_token_ids: tuple[int, ...]
    weight_mask: float
    state: str


@dataclass(frozen=True)
class AnswerWalkResult:
    found_answer_span: bool
    merged_open_gt: bool
    think_token_range: tuple[int, int] | None
    answer_content_start_tok: int | None
    answer_close_start_tok: int | None
    answer_close_end_tok: int | None
    slots: list[SlotTokenSpan]
    step_frontiers: list[StepFrontier]
    completed_tp_drugs: list[str]
    remaining_missed_drugs: list[str]
    # True when `</answer>` was emitted at/after the slot cap under `stop_at_slot_cap`, so the
    # close suffix and trailing `<|eot_id|>` are supervised as a valid termination.
    stop_supervised: bool = False


class DrugTrieIndex:
    """Prebuilt 593-drug BPE tries (`trie_spaced`, `trie_gt`, `trie_plain`) and scanner."""

    def __init__(self, meds: Iterable[str], tokenizer: Any) -> None:
        cleaned = [m.strip() for m in meds if m and m.strip()]
        seen: set[str] = set()
        ordered: list[str] = []
        for m in cleaned:
            if m not in seen:
                seen.add(m)
                ordered.append(m)
        if not ordered:
            raise ValueError("meds list must be non-empty")

        self.meds: list[str] = ordered
        self.drug_to_idx: dict[str, int] = {m: i for i, m in enumerate(ordered)}
        self.lower_to_canonical: dict[str, str] = {m.lower(): m for m in ordered}
        self.tokenizer = tokenizer
        self._piece_cache: dict[int, str] = {}

        semi_ids = self._encode(";")
        if len(semi_ids) != 1:
            raise ValueError(f"Expected ';' to tokenize to 1 token, got {semi_ids}")
        self.semi_token_id: int = semi_ids[0]

        gt_ids = self._encode(">")
        if len(gt_ids) != 1:
            raise ValueError(f"Expected '>' to tokenize to 1 token, got {gt_ids}")
        self.gt_token_id: int = gt_ids[0]

        end_ids = tuple(self._encode("</answer>"))
        if not end_ids:
            raise ValueError("Failed to tokenize '</answer>'")
        self.end_answer_token_ids: tuple[int, ...] = end_ids

        self.trie_spaced = PrefixTrie()  # Canonical: `" " + drug` (after `<answer>` or `;`)
        self.trie_gt = PrefixTrie()      # Tight fallback: `">" + drug` (after `<answer`)
        self.trie_plain = PrefixTrie()   # Unspaced fallback: `drug`

        for idx, drug in enumerate(self.meds):
            self.trie_spaced.insert(idx, self._encode(" " + drug))
            self.trie_gt.insert(idx, self._encode(">" + drug))
            self.trie_plain.insert(idx, self._encode(drug))

    def _encode(self, text: str) -> list[int]:
        return [int(t) for t in self.tokenizer.encode(text, add_special_tokens=False)]

    def _decode_piece(self, token_id: int) -> str:
        tid = int(token_id)
        cached = self._piece_cache.get(tid)
        if cached is not None:
            return cached
        try:
            piece = self.tokenizer.decode([tid], clean_up_tokenization_spaces=False)
        except TypeError:
            piece = self.tokenizer.decode([tid])
        if piece in SPECIAL_EOS_MARKERS:
            piece = ""
        self._piece_cache[tid] = piece
        return piece

    def gold_bitmask(self, gold_drugs: Iterable[str]) -> int:
        mask = 0
        for d in gold_drugs:
            idx = self.drug_to_idx.get(d.strip())
            if idx is not None:
                mask |= 1 << idx
        return mask

    def mask_to_sorted_drugs(self, mask: int) -> list[str]:
        out: list[str] = []
        for idx, name in enumerate(self.meds):
            if (mask >> idx) & 1:
                out.append(name)
        return sorted(out)

    def verify_zero_bpe_conflicts(self) -> dict[str, Any]:
        """Exhaustively audit all 593 drugs for BPE boundary merges & delimiter collisions."""
        p_canon = self._encode("</think><answer>")
        p_canon_nl = self._encode("</think>\n<answer>")
        p_tight = self._encode("</think><answer")
        asp_sp = self._encode(" Aspirin")
        end_ids = list(self.end_answer_token_ids)
        semi = [self.semi_token_id]

        canon_single_conflicts: list[str] = []
        canon_chain_conflicts: list[str] = []
        canon_nl_conflicts: list[str] = []
        tight_gt_conflicts: list[str] = []
        tight_gt_merged_count = 0
        delimiter_inside_drug: list[str] = []

        for idx, drug in enumerate(self.meds):
            sp_toks = list(self.trie_spaced.drug_idx_to_tokens[idx])
            gt_toks = list(self.trie_gt.drug_idx_to_tokens[idx])
            pl_toks = list(self.trie_plain.drug_idx_to_tokens[idx])

            # Check canonical `<answer> {drug}</answer>`
            if self._encode(f"</think><answer> {drug}</answer>") != p_canon + sp_toks + end_ids:
                canon_single_conflicts.append(drug)
            if (
                self._encode(f"</think><answer> {drug}; Aspirin</answer>")
                != p_canon + sp_toks + semi + asp_sp + end_ids
            ):
                canon_chain_conflicts.append(drug)
            if (
                self._encode(f"</think>\n<answer> {drug}</answer>")
                != p_canon_nl + sp_toks + end_ids
            ):
                canon_nl_conflicts.append(drug)

            # Check tight `<answer>{drug}</answer>` via `trie_gt`
            if self._encode(f"</think><answer>{drug}</answer>") != p_tight + gt_toks + end_ids:
                tight_gt_conflicts.append(drug)
            if gt_toks[0] != self.gt_token_id:
                tight_gt_merged_count += 1

            # Check delimiter absence inside drug sequences
            for seq in (sp_toks, gt_toks, pl_toks):
                if self.semi_token_id in seq or self.end_answer_token_ids[0] in seq:
                    delimiter_inside_drug.append(drug)
                    break

        ok = (
            len(canon_single_conflicts) == 0
            and len(canon_chain_conflicts) == 0
            and len(canon_nl_conflicts) == 0
            and len(tight_gt_conflicts) == 0
            and len(delimiter_inside_drug) == 0
        )
        return {
            "num_meds": len(self.meds),
            "all_zero_conflicts": ok,
            "canon_single_conflicts": canon_single_conflicts,
            "canon_chain_conflicts": canon_chain_conflicts,
            "canon_nl_conflicts": canon_nl_conflicts,
            "tight_gt_conflicts": tight_gt_conflicts,
            "tight_gt_merged_count": tight_gt_merged_count,
            "delimiter_inside_drug": delimiter_inside_drug,
        }

    def locate_tag_token_spans(self, response_token_ids: Sequence[int]) -> dict[str, Any]:
        """Locate `<think>...</think>` and `<answer>...</answer>` exact token indices."""
        pieces = [self._decode_piece(t) for t in response_token_ids]
        char_starts: list[int] = []
        char_ends: list[int] = []
        cursor = 0
        for p in pieces:
            char_starts.append(cursor)
            cursor += len(p)
            char_ends.append(cursor)
        full_str = "".join(pieces)

        # Locate `<think>...</think>` if present
        think_range: tuple[int, int] | None = None
        t_open_c = full_str.find("<think>")
        t_close_c = full_str.find("</think>", t_open_c + 7) if t_open_c != -1 else -1
        if t_open_c != -1 and t_close_c != -1:
            t_body_start_c = t_open_c + len("<think>")
            t_start_tok = next(
                (i for i, ce in enumerate(char_ends) if ce > t_body_start_c),
                None,
            )
            t_end_tok = next(
                (i for i, cs in enumerate(char_starts) if cs >= t_close_c),
                len(response_token_ids),
            )
            if t_start_tok is not None and t_start_tok <= t_end_tok:
                think_range = (t_start_tok, t_end_tok)

        # Locate last `<answer>...</answer>` (after `</think>` if present)
        search_from = (t_close_c + len("</think>")) if t_close_c != -1 else 0
        a_open_c = full_str.find("<answer>", search_from)
        if a_open_c == -1:
            a_open_c = full_str.find("<answer>")
        if a_open_c == -1:
            return {
                "found": False,
                "think_range": think_range,
            }

        a_body_c0 = a_open_c + len("<answer>")
        a_gt_c = a_body_c0 - 1  # exact char index of `>` in `<answer>`
        a_close_c0 = full_str.find("</answer>", a_body_c0)
        if a_close_c0 == -1:
            return {
                "found": False,
                "think_range": think_range,
            }
        a_close_c1 = a_close_c0 + len("</answer>")

        # Determine whether `>` ended cleanly on a token boundary or merged into first drug token
        merged_open_gt = False
        content_start_tok: int | None = None
        for i, (cs, ce) in enumerate(zip(char_starts, char_ends)):
            if cs == a_body_c0:
                content_start_tok = i
                merged_open_gt = False
                break
            if cs <= a_gt_c < ce and ce > a_body_c0:
                # `>` merged with the initial character(s) of `<answer>` body!
                content_start_tok = i
                merged_open_gt = True
                break

        # Locate closing `</answer>` start and end tokens
        # Note: `" </answer>"` in Llama-3 merges `" </"` into token 694 (`cs == a_close_c0 - 1` with piece `" </"`)
        close_start_tok: int | None = None
        for i, (cs, ce) in enumerate(zip(char_starts, char_ends)):
            if cs == a_close_c0:
                close_start_tok = i
                break
            if cs < a_close_c0 < ce and pieces[i].lstrip(" ") == "</":
                close_start_tok = i
                break
        if close_start_tok is None:
            for i, (cs, ce) in enumerate(zip(char_starts, char_ends)):
                if cs <= a_close_c0 < ce:
                    close_start_tok = i
                    break

        close_end_tok: int = len(response_token_ids)
        for i, (cs, ce) in enumerate(zip(char_starts, char_ends)):
            if ce >= a_close_c1:
                close_end_tok = i + 1
                break

        if content_start_tok is None:
            content_start_tok = close_start_tok

        if content_start_tok is None or close_start_tok is None or content_start_tok > close_start_tok:
            return {
                "found": False,
                "think_range": think_range,
            }

        return {
            "found": True,
            "merged_open_gt": merged_open_gt,
            "think_range": think_range,
            "content_start_tok": content_start_tok,
            "close_start_tok": close_start_tok,
            "close_end_tok": close_end_tok,
            "pieces": pieces,
        }

    def _match_slot_tokens(
        self,
        slot_tokens: Sequence[int],
        is_first_slot: bool,
        merged_open_gt: bool,
    ) -> str | None:
        if not slot_tokens:
            return None
        if is_first_slot and merged_open_gt:
            idx = self.trie_gt.match_exact(slot_tokens)
            if idx is not None:
                return self.meds[idx]
        idx = self.trie_spaced.match_exact(slot_tokens)
        if idx is not None:
            return self.meds[idx]
        if is_first_slot:
            idx = self.trie_plain.match_exact(slot_tokens)
            if idx is not None:
                return self.meds[idx]
        # Fallback: decode & strip whitespace (handles e.g. newline or double space around valid exact drug)
        text = "".join(self._decode_piece(t) for t in slot_tokens)
        if is_first_slot and merged_open_gt and text.startswith(">"):
            text = text[1:]
        stripped = text.strip()
        if stripped in self.drug_to_idx:
            return stripped
        return None

    def _valid_frontier_at_node(
        self,
        node: TrieNode,
        active_trie: PrefixTrie,
        r_mask: int,
    ) -> tuple[int, ...]:
        """Compute valid next token IDs `F_t` given current Trie node and remaining gold `r_mask`."""
        if r_mask == 0:
            return (self.end_answer_token_ids[0],)

        valid: list[int] = [
            tid for tid, child in node.children.items() if (child.full_mask & r_mask) != 0
        ]

        if node is not active_trie.root and (node.terminal_bit & r_mask) != 0:
            r_after = r_mask & ~node.terminal_bit
            if r_after != 0:
                valid.append(self.semi_token_id)
            else:
                valid.append(self.end_answer_token_ids[0])

        valid.sort()
        return tuple(valid)

    def walk_answer_tokens(
        self,
        response_token_ids: Sequence[int],
        gold_drugs: Iterable[str],
        penalize_premature_stop: bool = True,
        stop_at_slot_cap: bool = False,
        slot_cap_ratio: float = 1.0,
    ) -> AnswerWalkResult:
        """Extract slot spans and compute Set-OPSD per-token frontier schedule & masks.

        `stop_at_slot_cap` (`s1-v1.4.0`): once the student has emitted
        `ceil(slot_cap_ratio * |Y*|)` slots, the frontier at every slot boundary
        (`;` after a TP or FP slot, or `</answer>` start) becomes `("</",)` even when
        gold drugs remain. Without it, the frontier never contains `</` while
        `Y_miss != {}`, so Term A pushes the student to keep listing drugs at every
        boundary and never teaches it to stop.
        """
        gold_set = {d.strip() for d in gold_drugs if d and d.strip()}
        if stop_at_slot_cap:
            target_slot_cap = max(1, math.ceil(slot_cap_ratio * len(gold_set)))
        else:
            target_slot_cap = max(1, len(gold_set))
        close_tok = self.end_answer_token_ids[0]
        cap_closed = False
        r_init_mask = self.gold_bitmask(gold_set)

        span_info = self.locate_tag_token_spans(response_token_ids)
        if not span_info["found"]:
            return AnswerWalkResult(
                found_answer_span=False,
                merged_open_gt=False,
                think_token_range=span_info.get("think_range"),
                answer_content_start_tok=None,
                answer_close_start_tok=None,
                answer_close_end_tok=None,
                slots=[],
                step_frontiers=[],
                completed_tp_drugs=[],
                remaining_missed_drugs=sorted(gold_set),
            )

        merged_open_gt: bool = span_info["merged_open_gt"]
        c_start: int = span_info["content_start_tok"]
        close_start: int = span_info["close_start_tok"]
        close_end: int = span_info["close_end_tok"]
        pieces: list[str] = span_info["pieces"]

        # 1. Extract `;`-delimited slot token spans in `[c_start, close_start)`
        slots: list[SlotTokenSpan] = []
        slot_start = c_start
        slot_idx = 0
        seen_drugs: set[str] = set()

        for pos in range(c_start, close_start + 1):
            is_boundary = (pos == close_start) or (int(response_token_ids[pos]) == self.semi_token_id)
            if not is_boundary:
                continue
            tok_slice = tuple(int(t) for t in response_token_ids[slot_start:pos])
            if tok_slice:
                raw_txt = "".join(pieces[slot_start:pos])
                if slot_idx == 0 and merged_open_gt and raw_txt.startswith(">"):
                    raw_txt = raw_txt[1:]
                matched = self._match_slot_tokens(
                    tok_slice,
                    is_first_slot=(slot_idx == 0),
                    merged_open_gt=merged_open_gt,
                )
                if matched is not None:
                    if matched in seen_drugs:
                        kind = "tp_dup" if matched in gold_set else "fp_dup"
                    else:
                        seen_drugs.add(matched)
                        kind = "tp_first" if matched in gold_set else "fp_vocab"
                else:
                    kind = "oov"

                slots.append(
                    SlotTokenSpan(
                        slot_idx=slot_idx,
                        start_tok=slot_start,
                        end_tok=pos,
                        token_ids=tok_slice,
                        raw_text=raw_txt.strip(),
                        matched_drug=matched,
                        kind=kind,
                    )
                )
                slot_idx += 1
            slot_start = pos + 1

        # 2. Walk `[c_start, close_end)` token-by-token for Set-OPSD frontier calibration
        r_mask = r_init_mask
        completed_tp: list[str] = []

        # Determine initial slot trie
        if merged_open_gt:
            active_trie = self.trie_gt
        elif (
            c_start < close_start
            and int(response_token_ids[c_start]) in self.trie_plain.root.children
            and int(response_token_ids[c_start]) not in self.trie_spaced.root.children
        ):
            active_trie = self.trie_plain
        else:
            active_trie = self.trie_spaced

        curr_node = active_trie.root
        in_corrupted_slot = False
        closing_idx: int | None = None
        emitted_slots_seen = 0
        step_frontiers: list[StepFrontier] = []

        for t in range(c_start, close_end):
            y_t = int(response_token_ids[t])

            # Inside `</answer>` suffix tokens (`answer`, `>`)
            if closing_idx is not None:
                expected_tok = (
                    self.end_answer_token_ids[closing_idx]
                    if closing_idx < len(self.end_answer_token_ids)
                    else self.gt_token_id
                )
                if r_mask == 0 or cap_closed:
                    step_frontiers.append(
                        StepFrontier(
                            tok_pos=t,
                            emitted_token_id=y_t,
                            frontier_token_ids=(expected_tok,),
                            weight_mask=1.0,
                            state="valid_close_suffix",
                        )
                    )
                else:
                    step_frontiers.append(
                        StepFrontier(
                            tok_pos=t,
                            emitted_token_id=y_t,
                            frontier_token_ids=(expected_tok,),
                            weight_mask=0.0,
                            state="premature_close_suffix",
                        )
                    )
                closing_idx += 1
                continue

            # Inside corrupted (FP / duplicate / OOV) slot suffix before `;` or `</answer>`
            if in_corrupted_slot:
                if t == close_start:
                    if r_mask == 0:
                        step_frontiers.append(
                            StepFrontier(
                                tok_pos=t,
                                emitted_token_id=y_t,
                                frontier_token_ids=(self.end_answer_token_ids[0],),
                                weight_mask=1.0,
                                state="valid_close_after_fp",
                            )
                        )
                    elif stop_at_slot_cap and emitted_slots_seen + 1 >= target_slot_cap:
                        cap_closed = True
                        step_frontiers.append(
                            StepFrontier(
                                tok_pos=t,
                                emitted_token_id=y_t,
                                frontier_token_ids=(close_tok,),
                                weight_mask=1.0,
                                state="cap_close_after_fp",
                            )
                        )
                    else:
                        step_frontiers.append(
                            StepFrontier(
                                tok_pos=t,
                                emitted_token_id=y_t,
                                frontier_token_ids=(self.semi_token_id,),
                                weight_mask=1.0 if penalize_premature_stop else 0.0,
                                state="premature_close_after_fp",
                            )
                        )
                    closing_idx = 1
                elif y_t == self.semi_token_id:
                    emitted_slots_seen += 1
                    if r_mask == 0 or (
                        (stop_at_slot_cap or not penalize_premature_stop)
                        and emitted_slots_seen >= target_slot_cap
                    ):
                        step_frontiers.append(
                            StepFrontier(
                                tok_pos=t,
                                emitted_token_id=y_t,
                                frontier_token_ids=(self.end_answer_token_ids[0],),
                                weight_mask=1.0,
                                state="trailing_corrupted_delimiter_stop",
                            )
                        )
                    else:
                        step_frontiers.append(
                            StepFrontier(
                                tok_pos=t,
                                emitted_token_id=y_t,
                                frontier_token_ids=(),
                                weight_mask=0.0,
                                state="corrupted_slot_delimiter",
                            )
                        )
                    in_corrupted_slot = False
                    active_trie = self.trie_spaced
                    curr_node = active_trie.root
                else:
                    step_frontiers.append(
                        StepFrontier(
                            tok_pos=t,
                            emitted_token_id=y_t,
                            frontier_token_ids=(),
                            weight_mask=0.0,
                            state="corrupted_slot_suffix",
                        )
                    )
                continue

            # Valid prefix path (`in_corrupted_slot == False`): compute valid frontier `F_t`
            frontier = self._valid_frontier_at_node(curr_node, active_trie, r_mask)

            if t == close_start:
                # Transition into `</answer>`
                just_completed_tp = False
                if curr_node is not active_trie.root and (curr_node.terminal_bit & r_mask) != 0:
                    d_idx = curr_node.terminal_drug_idx
                    assert d_idx is not None
                    completed_tp.append(self.meds[d_idx])
                    r_mask &= ~curr_node.terminal_bit
                    just_completed_tp = True
                    state = "valid_close_start" if r_mask == 0 else "premature_close_start"
                elif curr_node is active_trie.root and r_mask == 0:
                    state = "valid_close_start"
                else:
                    state = "premature_close_start"

                if state == "premature_close_start" and stop_at_slot_cap:
                    # Count the slot being closed (a completed TP); a bare close right after
                    # `;` adds no slot. A mid-drug close stays premature.
                    slots_incl = emitted_slots_seen + (1 if just_completed_tp else 0)
                    if (just_completed_tp or curr_node is active_trie.root) and slots_incl >= target_slot_cap:
                        cap_closed = True
                        state = "cap_close_start"
                        frontier = (close_tok,)

                step_frontiers.append(
                    StepFrontier(
                        tok_pos=t,
                        emitted_token_id=y_t,
                        frontier_token_ids=frontier,
                        weight_mask=(
                            1.0
                            if (
                                state in ("valid_close_start", "cap_close_start")
                                or penalize_premature_stop
                            )
                            else 0.0
                        ),
                        state=state,
                    )
                )
                closing_idx = 1
                continue

            # Advance along valid remaining drug token
            child = curr_node.children.get(y_t)
            if r_mask != 0 and child is not None and (child.full_mask & r_mask) != 0:
                step_frontiers.append(
                    StepFrontier(
                        tok_pos=t,
                        emitted_token_id=y_t,
                        frontier_token_ids=frontier,
                        weight_mask=1.0,
                        state="valid_drug_token",
                    )
                )
                curr_node = child
                continue

            # Complete a remaining TP drug at `;`
            if (
                y_t == self.semi_token_id
                and curr_node is not active_trie.root
                and (curr_node.terminal_bit & r_mask) != 0
            ):
                d_idx = curr_node.terminal_drug_idx
                assert d_idx is not None
                completed_tp.append(self.meds[d_idx])
                emitted_slots_seen += 1
                r_mask &= ~curr_node.terminal_bit
                # Note: if `r_mask == 0` now, `frontier` was `('</',)` so `;` gets penalized as trailing continuation!
                state = "valid_drug_delimiter" if r_mask != 0 else "trailing_delimiter_after_complete"
                if r_mask != 0 and stop_at_slot_cap and emitted_slots_seen >= target_slot_cap:
                    # Slot cap reached after a TP: `</` instead of `;`, even with gold remaining.
                    state = "cap_stop_after_tp"
                    frontier = (close_tok,)
                step_frontiers.append(
                    StepFrontier(
                        tok_pos=t,
                        emitted_token_id=y_t,
                        frontier_token_ids=frontier,
                        weight_mask=1.0,
                        state=state,
                    )
                )
                active_trie = self.trie_spaced
                curr_node = active_trie.root
                continue

            # Divergence step (FP, duplicate, OOV, or premature `;` mid-drug)
            step_frontiers.append(
                StepFrontier(
                    tok_pos=t,
                    emitted_token_id=y_t,
                    frontier_token_ids=frontier,
                    weight_mask=1.0,
                    state="divergence_step",
                )
            )
            if y_t == self.semi_token_id:
                active_trie = self.trie_spaced
                curr_node = active_trie.root
                in_corrupted_slot = False
            else:
                in_corrupted_slot = True

        remaining_missed = self.mask_to_sorted_drugs(r_mask)
        return AnswerWalkResult(
            found_answer_span=True,
            merged_open_gt=merged_open_gt,
            think_token_range=span_info.get("think_range"),
            answer_content_start_tok=c_start,
            answer_close_start_tok=close_start,
            answer_close_end_tok=close_end,
            slots=slots,
            step_frontiers=step_frontiers,
            completed_tp_drugs=completed_tp,
            remaining_missed_drugs=remaining_missed,
            stop_supervised=cap_closed,
        )


def calibrate_teacher_logits(
    teacher_logits: Any,
    frontier_token_ids: Sequence[int],
) -> Any:
    """Project teacher step logits onto `frontier_token_ids` via log-space renormalization.

    Computes `p_tilde(v) = p_T(v) * I[v in F_t] / sum_{v' in F_t} p_T(v')`
    directly as masked softmax over `F_t`, which is algebraically identical to
    Design Doc §4.3 Eq. (1) while remaining numerically exact even when
    `sum_{v' in F_t} p_T(v')` would underflow in bf16/fp32.

    Supports both `torch.Tensor` (1D `[vocab_size]`) and Python sequence / NumPy array.
    """
    f_ids = [int(i) for i in frontier_token_ids]
    if not f_ids:
        raise ValueError("frontier_token_ids must be non-empty when weight_mask > 0")

    if hasattr(teacher_logits, "new_zeros") and hasattr(teacher_logits, "softmax"):
        import torch

        logits_f32 = teacher_logits.float()
        probs = torch.zeros_like(logits_f32)
        idx_tensor = torch.tensor(f_ids, dtype=torch.long, device=logits_f32.device)
        sub_probs = torch.softmax(logits_f32.index_select(0, idx_tensor), dim=0)
        probs.index_copy_(0, idx_tensor, sub_probs)
        return probs

    # Pure Python / NumPy fallback for lightweight CPU tests
    vals = [float(x) for x in teacher_logits]
    sub_vals = [vals[i] for i in f_ids]
    m = max(sub_vals)
    exps = [math.exp(v - m) for v in sub_vals]
    z = sum(exps)
    out = [0.0] * len(vals)
    for idx, e in zip(f_ids, exps):
        out[idx] = e / z
    return out
