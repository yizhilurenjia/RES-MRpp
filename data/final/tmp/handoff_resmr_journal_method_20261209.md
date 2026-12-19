# Handoff: RES-MR Journal Extension — Methodology Refinement

**Date:** 2026-12-09  
**Next Session Focus:** Read the original RES-MR LaTeX manuscript and reference papers, verify exact math against the archived `final/code/` implementation, and draft/optimize the **Methodology (Section 4)** for the **journal extension (扩刊)** of RES-MR.

---

## 1. Core Task & User Requirements

- **Paper Positioning:** Journal extension of the user's SIGIR '26 paper **RES-MR** (*Risk-Aware Reasoning for Explainable and Safe Medication Recommendation*).
- **Core Methodological Continuity:** Keep RES-MR's **two-stage training paradigm** (`Stage 1` + `Stage 2` + `Inference`) and consistent notation ($\mathbf{m}_t, \hat{\mathbf{m}}_t, \mathcal{G}_{\text{ret}}, \boldsymbol{\mu}_{\text{eff}}, \boldsymbol{\mu}_{\text{risk}}, \mathbf{v}_{\text{pos}}, \mathbf{v}_{\text{neg}}, B, \rho_t$).
- **Key Writing Rule (Explicitly Emphasized by User):**
  - **Do NOT over-specify engineering or hyperparameter-tuning details in the Method section.**
  - Only present the **essential training pipeline and core technical innovations** cleanly and concisely (comparable to the ~2.5-page, ~15-equation Method pacing in `RES-MR` and `Disco`).
  - Omit warmup step counts, anchor-cache plumbing, Stage 2A vs. 2B split/hyperparameter schedules, learning rates, clip-eps, early-stopping patience, and vLLM deployment details from the Method prose — summarize those briefly in Implementation Details and refer readers to the code repository.

---

## 2. Agreed Method Framing (Journal Upgrades over SIGIR '26 RES-MR)

1. **Stage 1 — Replace Offline Fixed-Order SFT with Set-Aware On-Policy Self-Distillation (`Canon-Set-OPSD`):**
   - Replaces offline sequence SFT ($\mathcal{L}_{\text{SFT}}$ on static orderings) to address *permutation bias* and *exposure bias* on unordered medication sets.
   - Core mechanisms: lightweight cold-start warmup (1 sentence only) -> Privileged Self-Teacher -> **Nearest-Permutation Set Projection** ($\sigma^*(\hat{\mathbf{a}}, \mathbf{m}_t) = \mathbf{m}_{\text{hit}}(\hat{\mathbf{a}}) \oplus \operatorname{sort}_{\text{lex}}(\mathbf{m}_t \setminus \mathbf{m}_{\text{hit}}(\hat{\mathbf{a}}))$) -> Trie-calibrated on-policy Reverse-KL + canonical completion (with decoupled stop weighting) + `<think>` anchor regularization.
2. **Stage 2 — Upgrade Sequence-Level GSPO RAPO to Balanced Slot-Credit Set-RAPO:**
   - Retains RES-MR's Dual-Factor Disentanglement, Patient Prototypes, Personalized Risk Boundary $B$, dynamic accuracy-gated $\rho_t$, and unified 4-reward shaping + asymmetric clipping.
   - Replaces trajectory-level scalar GSPO (which induces *safe-drug dilution hacking*, *collateral punishment of essential TPs*, and *reasoning degradation / negative-advantage drift*) with:
     1. **Drug-Slot Marginal Conflict Credit Assignment** (Trie-aligned drug spans; hard anti-dilution FP cap $\le 0$, heavier penalty on DDI-inducing FPs, TP shield $\ge 0$, cardinality stop-token attribution on `;` / `</answer>`).
     2. **Sign-Preserving Bilateral Zero-Mean Balancing** (scales positive/negative weighted advantage masses $P_g, N_g \to M_g = \min(P_g, N_g)$ so $\sum w_t \tilde{A}_t \equiv 0$ with 100% sign preservation).
     3. **Decoupled Reasoning Lock & FP-Masked Safe Self-Imitation (SIL)** ($w_{\text{think}} = 0$ + asymmetric strong KL lock on `<think>`; lightweight SIL on the group's best safe trajectory with FP slots masked out).
   - **Important:** Present Stage 2A and Stage 2B as a **single unified Stage 2 method** in Section 4 (at most 1 sentence in Implementation Details noting a coarse-to-polish KL re-anchoring schedule).
3. **Inference — Closed-Vocabulary BPE Drug-Trie Decoding & Trajectory-Level MBR Consensus:**
   - Native LM-head Trie masking (0% OOV, 0% duplicates, ~100% parse validity, zero test-time DDI lookup or post-hoc editing of `<think>`).
   - Trajectory-level MBR over $K$ complete native samples $(\hat{\mathcal{T}}_t^{(k)}, \hat{\mathbf{m}}_t^{(k)})$ maximizing expected set Jaccard while preserving rationale–prescription faithfulness.

---

## 3. Environment, Files & Canonical Artifacts (Reference by Path)

- **Local Workspace:** `/Users/wangcong/project/mywork`
- **Remote Server:** Direct passwordless SSH is configured and verified via `ssh es5090` (alias `es_5090` also works in `~/.ssh/config`).
- **Original Manuscript & Reference Papers** (identical copies stored in both locations):
  - Local: `/Users/wangcong/project/mywork/papers/`
  - Remote: `es5090:/home/qluai/RORES-MR2_wc/final/papers/`
  - Files:
    - `RES-MR_Risk-Aware_Reasoning_MedRec.tex` & `.pdf` — Original SIGIR '26 paper (base manuscript)
    - `Disco_Steering_Diffusion_Credible_Rec.pdf` — Reference paper (ICLR 2026)
    - `EvoMedAgent_Auditable_Reasoning_Memory_MedRec.tex` — Reference paper (LLM MedRec reasoning)
    - `Fair_LLM_Recommender_without_Retraining.tex` — Reference paper
    - `Generating_for_Fairness_Modality-Diffused_Counterfactual_Rec.tex` — Reference paper
    - `Revealing_Multimodal_Causality_with_LLMs.tex` — Reference paper
- **Self-Contained Remote Code & Logs Archive (`es5090:/home/qluai/RORES-MR2_wc/final/`):**
  - Summary, stage timelines, 2A/2B diffs, and full `val-7797` / `test-7797` results: `es5090:/home/qluai/RORES-MR2_wc/final/README.md`
  - Verified runnable code snapshot (`PYTHONPATH=/home/qluai/RORES-MR2_wc/final/code`):
    - Entry scripts: `final/code/scripts/mimic4/{run_mimic4_3b_pipeline.sh, run_s1_mimic4_canon_set_opsd.py, run_s2_mimic4_balanced_slot_rapo.py}`, `final/code/scripts/stage1/eval_stage1_test.py`, `final/code/scripts/vllm_lora_server.py`
    - Core math modules to verify formulas against:
      - Stage 1 OPSD: `final/code/src/opsd/{set_projection.py, loss.py}`, `final/code/src/format/{drug_trie.py, parser.py, vllm_trie_logits.py}`
      - Stage 2 RAPO & Slot-Credit: `final/code/src/stage2/{rapo_reward.py, rapo_reward_4.py, slot_credit_rapo.py}`
  - Design notes: `es5090:/home/qluai/RORES-MR2_wc/final/docs/{pure_ar_set_opsd_rapo_design.md, s2-v2.2.2_balanced_slot_rapo.md}`
  - Training/eval logs & JSON reports (weights remain in `../runs/mimic-IV/pipeline_3b_v222/`): `es5090:/home/qluai/RORES-MR2_wc/final/logs/`

---

## 4. Key Experimental & Code Details to Keep Accurate

- **MIMIC-IV 3B (`pipeline_3b_v222`) Finished Successfully (2026-12-09 05:57):**
  - Best Stage 2B checkpoint (`step 800`, early-stopped at `1200`) on `test-7797`: Trie-Greedy J `35.24%`, F1 `49.94%`, DDI `8.28%`, Parse `99.94%`; MBR@16 J `35.92%`, F1 `50.64%`, DDI `8.16%` (vs. Stage 1 DDI `16.07%` / `16.16%`). See `final/README.md` for full tables.
- **MIMIC-III vs. MIMIC-IV Reward Nuance:**
  - `src/stage2/rapo_reward.py` (MIMIC-III) implements the full 4-reward formulation with DFD prototypes (`v_pos`, `v_neg`) and personalized boundary `B_p`.
  - `src/stage2/rapo_reward_4.py` (MIMIC-IV `pipeline_3b_v222`) runs the streamlined Jaccard + hinged DDI reward without online KG retrieval. Ensure the Method section clearly distinguishes the full personalized-boundary formulation vs. retrieval-free generalization if discussed.
- **Future Experiment Alignment Notes (Not Blocking Method Drafting):**
  - SIGIR '26 RES-MR evaluated MIMIC-IV under a transfer setting (1 epoch RAPO from MIMIC-III SFT), whereas `pipeline_3b_v222` trained from scratch on MIMIC-IV.
  - `RIS` (`src/eval/ris.py`) and `BLEURT` have not yet been computed for `pipeline_3b_v222/final_evals/`.
  - No raw eICU CSV data exists on `es5090` (only `eICU.py` preprocessing scripts in sibling directories).

---

## 5. Immediate Next Steps for the Next Agent

1. Confirm with the user (if not provided in their next prompt):
   - Target journal (e.g., ACM TOIS / IEEE TKDE) and new framework name (e.g., `RES-MR` extension name).
   - Output format: direct English LaTeX replacement for Section 4 of `RES-MR_Risk-Aware_Reasoning_MedRec.tex`, or a structured outline/draft first.
2. Read Section 3–4 of `/Users/wangcong/project/mywork/papers/RES-MR_Risk-Aware_Reasoning_MedRec.tex` and the Methodology sections of the 5 reference papers in `/Users/wangcong/project/mywork/papers/` to match their academic writing style, motivation-to-method flow, and equation clarity.
3. Read the exact remaining lines of `es5090:/home/qluai/RORES-MR2_wc/final/code/src/opsd/loss.py` and `slot_credit_rapo.py` so every symbol and equation in the drafted Section 4 matches the implemented algorithm without over-exposing tuning details.
4. Draft the refined Methodology section (and optionally a clean updated Figure 2 specification highlighting the journal-extension deltas).

---

## 6. Suggested Skills

- **None strictly required** for LaTeX academic paper editing and reading local/remote files.
- Optionally invoke **`research`** if verifying external citations or checking journal-specific formatting/related-work claims.
