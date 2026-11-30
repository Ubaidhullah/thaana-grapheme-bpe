#!/usr/bin/env bash
# ==============================================================================
# AutoDL 24GB GPU Master Execution Pipeline (Mainland China Region Optimized)
# Manuscript ID: TALLIP-26-0797 (Dhivehi-Bench v2.0 Resubmission)
# ==============================================================================
set -euo pipefail

export PATH="/root/miniconda3/bin:${PATH}"
export WORKSPACE_DIR="${WORKSPACE_DIR:-/root/autodl-tmp/dhivehi-bench-v2}"
export HF_HOME="${HF_HOME:-/root/autodl-tmp/hf_cache}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export PIP_INDEX_URL="${PIP_INDEX_URL:-https://pypi.tuna.tsinghua.edu.cn/simple}"
export TOKENIZERS_PARALLELISM="false"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export AUTO_SHUTDOWN="${AUTO_SHUTDOWN:-1}"

mkdir -p "${WORKSPACE_DIR}/results/checkpoints/flags" "${HF_HOME}"
cd "${WORKSPACE_DIR}"

echo "=================================================================="
echo "[AutoDL GPU Runner] Starting Dhivehi-Bench v2.0 GPU Pipeline"
echo "  Workspace     : ${WORKSPACE_DIR}"
echo "  HF_ENDPOINT   : ${HF_ENDPOINT}"
echo "  HF_HOME       : ${HF_HOME}"
echo "  AUTO_SHUTDOWN : ${AUTO_SHUTDOWN}"
echo "  Timestamp     : $(date '+%Y-%m-%d %H:%M:%S %Z')"
echo "=================================================================="

nvidia-smi || true

# 1. WP1 Part B: Min-K% (K=20%) Pre-Training Contamination Audit (Constitutional vs. Saruna OCR)
if [ ! -f "results/checkpoints/flags/02_mink.done" ]; then
    echo "[Stage 1/5] Running WP1 Part B: 02_mink_contamination_audit.py ..."
    python3 scripts/02_mink_contamination_audit.py --device cuda --k-percent 20.0
    touch "results/checkpoints/flags/02_mink.done"
else
    echo "[Stage 1/5] Skipping 02_mink_contamination_audit.py (already completed)."
fi

# 2. WP3 Part B1: Cross-Lingual Embedding Initialization (Mean, WECHSEL, FOCUS/TokAlign)
if [ ! -f "results/checkpoints/flags/05_init.done" ]; then
    echo "[Stage 2/5] Running WP3 Part B1: 05_focus_tokalign_init.py (Mean, WECHSEL, FOCUS) ..."
    python3 scripts/05_focus_tokalign_init.py --device cuda --init-method mean
    python3 scripts/05_focus_tokalign_init.py --device cuda --init-method wechsel
    python3 scripts/05_focus_tokalign_init.py --device cuda --init-method focus_tokalign
    touch "results/checkpoints/flags/05_init.done"
else
    echo "[Stage 2/5] Skipping 05_focus_tokalign_init.py (already completed)."
fi

# 3. WP3 Part B2: Two-Stage Adaptation across M0..M5 Ablation Matrix
if [ ! -f "results/checkpoints/flags/06_train.done" ]; then
    echo "[Stage 3/5] Running WP3 Part B2: 06_train_stage1_stage2.py (M0..M5) ..."
    python3 scripts/06_train_stage1_stage2.py --device cuda --ablation-id M0 --stage 1
    for ABL in M1 M2 M3; do
        python3 scripts/06_train_stage1_stage2.py --device cuda --ablation-id "${ABL}" --stage 1
        python3 scripts/06_train_stage1_stage2.py --device cuda --ablation-id "${ABL}" --stage 2
    done
    python3 scripts/06_train_stage1_stage2.py --device cuda --ablation-id M4 --stage 1
    python3 scripts/06_train_stage1_stage2.py --device cuda --ablation-id M5 --stage 1
    python3 scripts/06_train_stage1_stage2.py --device cuda --ablation-id M5 --stage 2 --write-ablation-table
    touch "results/checkpoints/flags/06_train.done"
else
    echo "[Stage 3/5] Skipping 06_train_stage1_stage2.py (already completed)."
fi

# 4. WP2: Mechanistic Interpretability Probing (Attention Entropy, Modulo-3 Mass, Logit-Lens)
if [ ! -f "results/checkpoints/flags/03_mech.done" ]; then
    echo "[Stage 4/5] Running WP2: 03_mechanistic_entropy_logitlens.py ..."
    python3 scripts/03_mechanistic_entropy_logitlens.py --device cuda --condition all
    touch "results/checkpoints/flags/03_mech.done"
else
    echo "[Stage 4/5] Skipping 03_mechanistic_entropy_logitlens.py (already completed)."
fi

# 5. WP5 Part B: Neural Semantic Equivalence (multilingual-e5-large-instruct)
if [ ! -f "results/checkpoints/flags/08_neural.done" ]; then
    echo "[Stage 5/5] Running WP5 Part B: 08_multiref_norm_eval.py --run-neural ..."
    python3 scripts/08_multiref_norm_eval.py --device cuda --run-neural
    touch "results/checkpoints/flags/08_neural.done"
else
    echo "[Stage 5/5] Skipping 08_multiref_norm_eval.py --run-neural (already completed)."
fi

# 6. Bundle all generated LaTeX tables, PDF figures, and JSON metrics into /root/autodl-tmp/autodl_gpu_results.tar.gz
RESULTS_ARCHIVE="/root/autodl-tmp/autodl_gpu_results.tar.gz"
tar -czf "${RESULTS_ARCHIVE}" \
    results/tables/*.tex \
    results/figures/*.pdf \
    results/*.json \
    results/logs/*.log \
    results/checkpoints/*/training_metrics.json \
    results/checkpoints/*/init_metadata.json

touch "/root/autodl-tmp/ALL_DONE.flag"

echo "=================================================================="
echo "[AutoDL GPU Runner] ALL STAGES COMPLETE at $(date '+%Y-%m-%d %H:%M:%S %Z')!"
echo "Results Archive Ready: ${RESULTS_ARCHIVE} ($(du -h "${RESULTS_ARCHIVE}" | cut -f1))"
echo "=================================================================="

if [ "${AUTO_SHUTDOWN}" = "1" ]; then
    echo "[AutoDL GPU Runner] Waiting 60s grace period before powering off instance to stop GPU billing..."
    sleep 60
    /sbin/shutdown -h now || shutdown -h now
fi
