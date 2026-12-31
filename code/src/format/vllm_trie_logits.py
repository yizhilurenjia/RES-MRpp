"""593-Drug BPE Prefix-Trie Constrained Decoding & Trajectory-MBR Selection.

Provides:
1. `DrugTrieRequestConstraint`: Framework-agnostic, incremental token-by-token
   state machine enforcing 593-drug closed vocabulary (`0%` OOV) and uniqueness
   (`0%` duplicates) inside `<answer>...</answer>` strictly after `</think>`,
   ending cleanly with `</answer><|eot_id|>`.
2. `DrugTrieV1AdapterLogitsProcessor`: `vLLM` V1 (`0.10.x`) `AdapterLogitsProcessor`
   activated per-request via `SamplingParams(extra_args={"enforce_drug_trie": True})`.
3. `select_trajectory_mbr`: Minimum Bayes Risk (MBR) consensus selection over `K`
   native autoregressive trajectories `(z^(k), Y^(k))`, returning the exact
   verbatim trajectory maximizing expected set Jaccard.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Sequence

from src.eval.metrics import compute_set_metrics_single
from src.format.drug_trie import DrugTrieIndex, PrefixTrie, TrieNode
from src.format.parser import MedVocab, parse_generation


class DrugTrieRequestConstraint:
    """Incremental `<answer>...</answer>` 593-drug BPE prefix-trie constraint."""

    def __init__(
        self,
        trie_index: DrugTrieIndex,
        eot_token_id: int = 128009,
        space_token_id: int | None = None,
    ) -> None:
        self.trie = trie_index
        self.eot_token_id = int(eot_token_id)
        if space_token_id is None:
            sp_ids = trie_index._encode(" ")
            self.space_token_id: int | None = sp_ids[0] if len(sp_ids) == 1 else None
        else:
            self.space_token_id = int(space_token_id)

        self.all_meds_mask: int = (1 << len(trie_index.meds)) - 1
        self.gt_token_id: int = int(trie_index.gt_token_id)
        self.semi_token_id: int = int(trie_index.semi_token_id)
        self.end_answer_token_ids: tuple[int, ...] = tuple(
            int(t) for t in trie_index.end_answer_token_ids
        )
        self._gt_or_trie_cache: tuple[int, ...] = tuple(
            sorted({self.gt_token_id, *self.trie.trie_gt.root.children.keys()})
        )

        # Request-local incremental state
        self.processed_len: int = 0
        self.text_buf: str = ""
        self.seen_close_think: bool = False
        self.phase: str = "FREE"  # FREE -> IN_ANSWER -> CLOSING -> POST_ANSWER
        self.awaiting_gt: bool = False
        self.active_trie: PrefixTrie = self.trie.trie_spaced
        self.curr_node: TrieNode = self.active_trie.root
        self.used_mask: int = 0
        self.closing_idx: int = 0

    def _step_token(self, tid: int) -> None:
        y_t = int(tid)
        if self.phase == "FREE":
            self.text_buf += self.trie._decode_piece(y_t)
            if not self.seen_close_think:
                t_close = self.text_buf.find("</think>")
                if t_close == -1:
                    return
                self.seen_close_think = True

            t_close = self.text_buf.find("</think>")
            post_think = self.text_buf[t_close + len("</think>") :]
            if post_think.endswith("<answer>"):
                self.phase = "IN_ANSWER"
                self.awaiting_gt = False
                self.active_trie = self.trie.trie_spaced
                self.curr_node = self.active_trie.root
                self.used_mask = 0
            elif post_think.endswith("<answer"):
                self.phase = "IN_ANSWER"
                self.awaiting_gt = True
                self.used_mask = 0
            return

        if self.phase == "IN_ANSWER":
            if self.awaiting_gt:
                self.awaiting_gt = False
                if y_t == self.gt_token_id:
                    self.active_trie = self.trie.trie_spaced
                    self.curr_node = self.active_trie.root
                elif y_t in self.trie.trie_gt.root.children:
                    self.active_trie = self.trie.trie_gt
                    self.curr_node = self.trie.trie_gt.root.children[y_t]
                else:
                    self.active_trie = self.trie.trie_spaced
                    self.curr_node = self.active_trie.root
                return

            allowed_mask = self.all_meds_mask & ~self.used_mask
            if self.curr_node is self.active_trie.root:
                if (
                    self.used_mask == 0
                    and self.space_token_id is not None
                    and y_t == self.space_token_id
                    and self.active_trie is self.trie.trie_spaced
                ):
                    self.active_trie = self.trie.trie_plain
                    self.curr_node = self.active_trie.root
                elif self.used_mask != 0 and y_t == self.end_answer_token_ids[0]:
                    self.phase = "CLOSING" if len(self.end_answer_token_ids) > 1 else "POST_ANSWER"
                    self.closing_idx = 1
                elif y_t in self.curr_node.children:
                    self.curr_node = self.curr_node.children[y_t]
                return

            # Currently traversing inside a drug prefix
            if (
                y_t == self.semi_token_id
                and (self.curr_node.terminal_bit & allowed_mask) != 0
            ):
                self.used_mask |= self.curr_node.terminal_bit
                self.active_trie = self.trie.trie_spaced
                self.curr_node = self.active_trie.root
                return

            if (
                y_t == self.end_answer_token_ids[0]
                and (self.curr_node.terminal_bit & allowed_mask) != 0
            ):
                self.used_mask |= self.curr_node.terminal_bit
                self.phase = "CLOSING" if len(self.end_answer_token_ids) > 1 else "POST_ANSWER"
                self.closing_idx = 1
                return

            if y_t in self.curr_node.children:
                self.curr_node = self.curr_node.children[y_t]
            return

        if self.phase == "CLOSING":
            if y_t == self.end_answer_token_ids[self.closing_idx]:
                self.closing_idx += 1
                if self.closing_idx >= len(self.end_answer_token_ids):
                    self.phase = "POST_ANSWER"
            return

    def advance_to(self, output_ids: Sequence[int]) -> None:
        n = len(output_ids)
        while self.processed_len < n:
            self._step_token(output_ids[self.processed_len])
            self.processed_len += 1

    def get_allowed_token_ids(self, output_ids: Sequence[int]) -> tuple[int, ...] | None:
        """Return tuple of valid next token IDs, or `None` when outside `<answer>`."""
        self.advance_to(output_ids)

        if self.phase == "FREE":
            return None
        if self.phase == "POST_ANSWER":
            return (self.eot_token_id,)
        if self.phase == "CLOSING":
            if self.closing_idx < len(self.end_answer_token_ids):
                return (self.end_answer_token_ids[self.closing_idx],)
            return (self.eot_token_id,)

        if self.awaiting_gt:
            return self._gt_or_trie_cache

        allowed_mask = self.all_meds_mask & ~self.used_mask
        if allowed_mask == 0:
            if self.curr_node is not self.active_trie.root:
                return (self.end_answer_token_ids[0],)
            return (self.end_answer_token_ids[0],)

        valid: list[int] = [
            tid
            for tid, child in self.curr_node.children.items()
            if (child.full_mask & allowed_mask) != 0
        ]

        if self.curr_node is self.active_trie.root:
            if (
                self.used_mask == 0
                and self.space_token_id is not None
                and self.active_trie is self.trie.trie_spaced
            ):
                valid.append(self.space_token_id)
        else:
            if (self.curr_node.terminal_bit & allowed_mask) != 0:
                rem_after = allowed_mask & ~self.curr_node.terminal_bit
                if rem_after != 0:
                    valid.append(self.semi_token_id)
                valid.append(self.end_answer_token_ids[0])

        if not valid:
            return (self.end_answer_token_ids[0],)
        return tuple(valid)


def apply_allowed_token_mask(logits: Any, allowed_ids: Sequence[int]) -> Any:
    """In-place mask `logits` tensor outside `allowed_ids` while keeping valid logits exact."""
    import torch

    idx_t = torch.tensor(allowed_ids, dtype=torch.long, device=logits.device)
    kept = logits.index_select(-1, idx_t)
    logits.fill_(float("-inf"))
    logits.index_copy_(-1, idx_t, kept)
    return logits


def select_trajectory_mbr(
    candidate_texts: Sequence[str],
    vocab: MedVocab,
) -> dict[str, Any]:
    """Select the verbatim trajectory maximizing mean pairwise set Jaccard (MBR)."""
    if not candidate_texts:
        return {
            "selected_text": "",
            "selected_idx": 0,
            "consensus_jaccard": 0.0,
            "num_valid": 0,
        }

    parsed_list = [parse_generation(t, vocab=vocab) for t in candidate_texts]
    drug_sets = [set(p.exact_unique_drugs) for p in parsed_list]
    valid_idxs = [i for i, (p, s) in enumerate(zip(parsed_list, drug_sets)) if p.format_ok and s]
    if not valid_idxs:
        valid_idxs = [i for i, s in enumerate(drug_sets) if s]
    if not valid_idxs:
        return {
            "selected_text": candidate_texts[0],
            "selected_idx": 0,
            "consensus_jaccard": 0.0,
            "num_valid": 0,
        }

    n_valid = len(valid_idxs)
    best_idx = valid_idxs[0]
    best_score = -1.0
    scores_by_idx: dict[int, float] = {}

    for i in valid_idxs:
        s_i = drug_sets[i]
        total_j = 0.0
        for j in valid_idxs:
            total_j += compute_set_metrics_single(s_i, drug_sets[j])["jaccard"]
        mean_j = total_j / float(n_valid)
        scores_by_idx[i] = mean_j
        if mean_j > best_score + 1e-12:
            best_score = mean_j
            best_idx = i

    return {
        "selected_text": candidate_texts[best_idx],
        "selected_idx": best_idx,
        "consensus_jaccard": float(best_score),
        "num_valid": n_valid,
        "candidate_scores": scores_by_idx,
    }


try:
    from vllm.v1.sample.logits_processor import AdapterLogitsProcessor as _VLLMAdapterBase
except ImportError:  # Local CPU environments without vLLM installed
    _VLLMAdapterBase = object


class DrugTrieV1AdapterLogitsProcessor(_VLLMAdapterBase):  # type: ignore[misc]
    """Top-level vLLM V1 `AdapterLogitsProcessor` enforcing the 593-drug BPE prefix trie."""

    def __init__(self, vllm_config: Any, device: Any, is_pin_memory: bool) -> None:
        if _VLLMAdapterBase is object:
            raise ImportError("vllm>=0.10.2 with V1 AdapterLogitsProcessor is required")
        super().__init__(vllm_config, device, is_pin_memory)
        from transformers import AutoTokenizer

        model_path = str(vllm_config.model_config.model)
        root_env = os.environ.get("RORES_PROJECT_ROOT", "")
        if root_env:
            project_root = Path(root_env)
        else:
            p = Path(model_path).resolve()
            if (p.parent.parent / "data/mimic4/mimic4/meds.txt").exists():
                project_root = p.parent.parent
            else:
                project_root = Path(__file__).resolve().parents[2]

        meta_env = os.environ.get("RORES_META_DIR", "").strip()
        meta_dir = Path(meta_env) if meta_env else (project_root / "data/mimic4/mimic4")
        vocab = MedVocab.from_files(meta_dir / "meds.txt", meta_dir / "med_name2idx.json")
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.trie_index = DrugTrieIndex(vocab.meds_list, tokenizer)
        eot_raw = tokenizer.convert_tokens_to_ids("<|eot_id|>")
        self.eot_token_id = (
            int(eot_raw)
            if isinstance(eot_raw, int) and eot_raw >= 0
            else int(tokenizer.eos_token_id)
        )
        sp_ids = self.trie_index._encode(" ")
        self.space_token_id = sp_ids[0] if len(sp_ids) == 1 else None

    def is_argmax_invariant(self) -> bool:
        return False

    def new_req_logits_processor(self, params: Any) -> Any | None:
        extra = getattr(params, "extra_args", None) or {}
        if not extra.get("enforce_drug_trie", False):
            return None

        constraint = DrugTrieRequestConstraint(
            trie_index=self.trie_index,
            eot_token_id=self.eot_token_id,
            space_token_id=self.space_token_id,
        )

        def _apply_req(output_ids: list[int], logits: Any) -> Any:
            allowed = constraint.get_allowed_token_ids(output_ids)
            if allowed is None:
                return logits
            return apply_allowed_token_mask(logits, allowed)

        return _apply_req
