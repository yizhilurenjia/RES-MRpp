#!/usr/bin/env bash
# End-to-end 3B MIMIC-IV pipeline mirroring the winning MIMIC-III pure single-head AR workflow:
#   Stage 1  : s1-v1.3.2 Canon-Set-OPSD (from-scratch 3B LoRA + MIMIC-IV warmup + OPSD)
#   Stage 2a : s2-v2.2.0 Balanced Slot-Credit Set-RAPO (Jaccard+DDI, push DDI into safe regime)
#   Stage 2b : s2-v2.2.2 Balanced Slot-Credit Set-RAPO polish (strong think KL lock, refine Pareto)
#   Eval     : Full val-7797 & test-7797 audit (Raw / Trie / MBR@8 / MBR@16) on GPU 0
#
# Usage:
#   bash scripts/mimic4/run_mimic4_3b_pipeline.sh [all|stage1|stage2a|stage2b|eval_all]

set -euo pipefail

PROJECT_ROOT="/home/qluai/RORES-MR2_wc"
PY="/home/qluai/miniconda3/envs/py3.12/bin/python"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
export RORES_PROJECT_ROOT="${PROJECT_ROOT}"
export PYTHONUNBUFFERED=1

MODE="${1:-all}"
VLLM_GPU="${VLLM_GPU:-0}"
TRAIN_GPU="${TRAIN_GPU:-1}"

PIPELINE_ROOT="${PIPELINE_ROOT:-${PROJECT_ROOT}/runs/mimic-IV/pipeline_3b_v222}"
S1_DIR="${PIPELINE_ROOT}/stage1_s1_v132_canon_set_opsd"
S2A_DIR="${PIPELINE_ROOT}/stage2a_s2_v220_slot_credit_rapo"
S2B_DIR="${PIPELINE_ROOT}/stage2b_s2_v222_balanced_slot_rapo"
EVAL_DIR="${PIPELINE_ROOT}/final_evals"
ANCHOR_CACHE="${PROJECT_ROOT}/runs/stage1/cache_self3b_canon_anchors_v12.jsonl"

mkdir -p "${PIPELINE_ROOT}" "${S1_DIR}" "${S2A_DIR}" "${S2B_DIR}" "${EVAL_DIR}"
echo "$$" > "${PIPELINE_ROOT}/pipeline.pid"

log() {
  echo "[$(date '+%Y-%m-%d %H:%M:%S')][MIMIC4-3B-PIPELINE] $*"
}

run_stage1() {
  log "=== STAGE 1: s1-v1.3.2-mimic4 Canon-Set-OPSD (GPU ${VLLM_GPU} vLLM + GPU ${TRAIN_GPU} Learner) ==="
  "$PY" -u "${PROJECT_ROOT}/scripts/mimic4/run_s1_mimic4_canon_set_opsd.py" \
    --version-tag s1-v1.3.2-mimic4 \
    --project-root "${PROJECT_ROOT}" \
    --run-dir "${S1_DIR}" \
    --anchor-cache "${ANCHOR_CACHE}" \
    --vllm-gpu "${VLLM_GPU}" \
    --train-gpu "${TRAIN_GPU}" \
    --vllm-port 29591 \
    --lora-r 64 --lora-alpha 128 \
    --warmup-steps 400 --warmup-batch-size 16 --warmup-subbatch 4 \
    --warmup-lr 1e-4 --w-think-warmup 1.0 --w-stop-warmup 1.0 \
    --opsd-steps 4000 --opsd-batch-size 16 \
    --opsd-lr 4.5e-5 --opsd-min-lr 3e-6 \
    --alpha-onpolicy-kl 0.15 --think-kl-weight 0.0 --beta-canon-comp 0.60 \
    --proj-target sigma_star --w-stop-decision 0.80 --no-stop-at-slot-cap \
    --gamma-think-anchor 0.25 --w-think-anchor 1.0 --anchor-subbatch 4 \
    --val-eval-size 1000 \
    --early-stop-min-step 1000 --early-stop-patience 6 --early-stop-min-delta 0.0015 \
    --save-every 200 \
    --test-eval-mode off --no-auto-test \
    --seed 44 \
    > "${S1_DIR}/train.log" 2>&1
  log "=== STAGE 1 DONE (best_ckpt: ${S1_DIR}/best_ckpt) ==="
  sleep 8
}

run_stage2a() {
  local s1_ckpt="${S1_CKPT:-${S1_DIR}/best_ckpt}"
  if [[ ! -f "${s1_ckpt}/adapter_config.json" ]]; then
    log "ERROR: Missing Stage 1 adapter at ${s1_ckpt}"
    exit 1
  fi
  log "=== STAGE 2A: s2-v2.2.0-mimic4 Balanced Slot-Credit Set-RAPO (from ${s1_ckpt}) ==="
  "$PY" -u "${PROJECT_ROOT}/scripts/mimic4/run_s2_mimic4_balanced_slot_rapo.py" \
    --version-tag s2-v2.2.0-mimic4 \
    --project-root "${PROJECT_ROOT}" \
    --stage1-ckpt "${s1_ckpt}" \
    --run-dir "${S2A_DIR}" \
    --vllm-gpu "${VLLM_GPU}" \
    --train-gpu "${TRAIN_GPU}" \
    --vllm-port 29592 \
    --test-eval-mode off --no-auto-test \
    --reward-mode formal_rapo \
    --structured-reconcile \
    --max-steps 2000 \
    --batch-size 8 --group-size 12 --subbatch-size 4 --ppo-epochs 1 --clip-eps 0.20 \
    --lr 5e-6 --min-lr 1e-6 --lr-warmup-steps 25 --beta-kl 0.06 \
    --w-think 0.0 --kl-w-think 1.20 --max-grad-norm 0.5 \
    --ddi-target 0.085 --lambda-ddi-hinge 2.50 --lambda-ddi-soft 0.05 \
    --tau0 0.28 --tau1 0.32 --tau-warmup-steps 800 \
    --slot-weight 0.45 --fp-base-pen 0.35 --fp-ddi-mult 2.80 --tp-shield-bonus 0.30 --tp-ddi-scale 1.60 \
    --sil-weight 0.06 --sil-ddi-cap 0.095 --sil-min-jaccard 0.25 --feas-ddi-cap 0.096 \
    --min-raw-parse 0.95 --min-trie-parse 0.98 \
    --val-eval-size 1000 --eval-fast-every 50 --eval-full-every 100 --save-every 100 \
    --early-stop-min-step 600 --early-stop-patience 6 --early-stop-min-delta 0.0015 \
    --seed 46 \
    > "${S2A_DIR}/train.log" 2>&1
  log "=== STAGE 2A DONE ==="
  sleep 8
}

run_stage2b() {
  local init_ckpt="${S2A_CKPT:-}"
  if [[ -z "${init_ckpt}" ]]; then
    if [[ -f "${S2A_DIR}/best_ckpt/adapter_config.json" ]]; then
      init_ckpt="${S2A_DIR}/best_ckpt"
    elif [[ -f "${S2A_DIR}/best_overall_ckpt/adapter_config.json" ]]; then
      init_ckpt="${S2A_DIR}/best_overall_ckpt"
    else
      log "ERROR: Missing Stage 2a checkpoint under ${S2A_DIR}"
      exit 1
    fi
  fi
  log "=== STAGE 2B: s2-v2.2.2-mimic4 Balanced Slot-Credit Set-RAPO Polish (from ${init_ckpt}) ==="
  "$PY" -u "${PROJECT_ROOT}/scripts/mimic4/run_s2_mimic4_balanced_slot_rapo.py" \
    --version-tag s2-v2.2.2-mimic4 \
    --project-root "${PROJECT_ROOT}" \
    --stage1-ckpt "${init_ckpt}" \
    --run-dir "${S2B_DIR}" \
    --vllm-gpu "${VLLM_GPU}" \
    --train-gpu "${TRAIN_GPU}" \
    --vllm-port 29593 \
    --test-eval-mode off --no-auto-test \
    --reward-mode formal_rapo \
    --structured-reconcile \
    --max-steps 2500 \
    --batch-size 8 --group-size 12 --subbatch-size 4 --ppo-epochs 1 --clip-eps 0.15 \
    --lr 3.0e-6 --min-lr 8e-7 --lr-warmup-steps 25 --beta-kl 0.05 \
    --w-think 0.0 --kl-w-think 1.50 --max-grad-norm 0.5 \
    --ddi-target 0.082 --lambda-ddi-hinge 2.80 --lambda-ddi-soft 0.0 \
    --tau0 0.28 --tau1 0.31 --tau-warmup-steps 500 \
    --slot-weight 0.45 --fp-base-pen 0.35 --fp-ddi-mult 3.00 --tp-shield-bonus 0.30 --tp-ddi-scale 1.70 \
    --sil-weight 0.06 --sil-ddi-cap 0.092 --sil-min-jaccard 0.27 --feas-ddi-cap 0.096 \
    --min-raw-parse 0.95 --min-trie-parse 0.98 \
    --val-eval-size 1000 --eval-fast-every 50 --eval-full-every 100 --save-every 100 \
    --early-stop-min-step 600 --early-stop-patience 6 --early-stop-min-delta 0.0015 \
    --seed 48 \
    > "${S2B_DIR}/train.log" 2>&1
  log "=== STAGE 2B DONE ==="
  sleep 8
}

run_eval_all() {
  local s2b_ckpt=""
  if [[ -f "${S2B_DIR}/best_ckpt/adapter_config.json" ]]; then
    s2b_ckpt="${S2B_DIR}/best_ckpt"
  elif [[ -f "${S2B_DIR}/best_overall_ckpt/adapter_config.json" ]]; then
    s2b_ckpt="${S2B_DIR}/best_overall_ckpt"
  fi

  if [[ -n "${s2b_ckpt}" ]]; then
    log "=== FULL EVAL: Stage 2b best (${s2b_ckpt}) on val-7797 & test-7797 (GPU ${VLLM_GPU}) ==="
    "$PY" -u "${PROJECT_ROOT}/scripts/stage1/eval_stage1_test.py" \
      --version-tag s2-v2.2.2-mimic4-best \
      --ckpt-dir "${s2b_ckpt}" \
      --out-dir "${EVAL_DIR}/s2_v222_val7797" \
      --project-root "${PROJECT_ROOT}" \
      --split val --gpu "${VLLM_GPU}" --vllm-port 29594 --seed 44 \
      > "${EVAL_DIR}/s2_v222_val7797.log" 2>&1
    sleep 5
    "$PY" -u "${PROJECT_ROOT}/scripts/stage1/eval_stage1_test.py" \
      --version-tag s2-v2.2.2-mimic4-best \
      --ckpt-dir "${s2b_ckpt}" \
      --out-dir "${EVAL_DIR}/s2_v222_test7797" \
      --project-root "${PROJECT_ROOT}" \
      --split test --gpu "${VLLM_GPU}" --vllm-port 29594 --seed 44 \
      > "${EVAL_DIR}/s2_v222_test7797.log" 2>&1
    sleep 5
  fi

  if [[ -f "${S1_DIR}/best_ckpt/adapter_config.json" ]]; then
    log "=== FULL EVAL: Stage 1 best (${S1_DIR}/best_ckpt) on test-7797 (GPU ${VLLM_GPU}) ==="
    "$PY" -u "${PROJECT_ROOT}/scripts/stage1/eval_stage1_test.py" \
      --version-tag s1-v1.3.2-mimic4-best \
      --ckpt-dir "${S1_DIR}/best_ckpt" \
      --out-dir "${EVAL_DIR}/s1_v132_test7797" \
      --project-root "${PROJECT_ROOT}" \
      --split test --gpu "${VLLM_GPU}" --vllm-port 29594 --seed 44 \
      > "${EVAL_DIR}/s1_v132_test7797.log" 2>&1
  fi
  log "=== ALL FULL EVALUATIONS COMPLETED ==="
}

log "Starting MIMIC-IV 3B pipeline (mode=${MODE}, VLLM_GPU=${VLLM_GPU}, TRAIN_GPU=${TRAIN_GPU}, root=${PIPELINE_ROOT})"
case "${MODE}" in
  all)
    run_stage1
    run_stage2a
    run_stage2b
    run_eval_all
    ;;
  stage1)  run_stage1 ;;
  stage2a) run_stage2a ;;
  stage2b) run_stage2b ;;
  eval_all) run_eval_all ;;
  *)
    echo "Usage: bash $0 [all|stage1|stage2a|stage2b|eval_all]"
    exit 1
    ;;
esac
log "PIPELINE FINISHED SUCCESSFULLY."
