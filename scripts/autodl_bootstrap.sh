#!/usr/bin/env bash
# ==============================================================================
# AutoDL 24GB GPU Bootstrap & Execution Script (Dhivehi-Bench v2.0)
# Designed for China AutoDL / Seetacloud servers using HF & PyPI mirrors
# Usage on AutoDL: bash scripts/autodl_bootstrap.sh [setup|wp1_mink|wp2|wp3|wp5|all]
# ==============================================================================
set -euo pipefail

export TZ="Asia/Shanghai"
export AUTODL_TMP="/root/autodl-tmp"
export PROJECT_DIR="${AUTODL_TMP}/dhivehi-bench-v2"
export HF_HOME="${AUTODL_TMP}/hf_cache"
export HF_DATASETS_CACHE="${AUTODL_TMP}/hf_cache/datasets"
export HF_ENDPOINT="https://hf-mirror.com"
export PIP_INDEX_URL="https://pypi.tuna.tsinghua.edu.cn/simple"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

mkdir -p "${HF_HOME}" "${HF_DATASETS_CACHE}" results/tables results/figures results/logs results/checkpoints

echo "================================================================"
echo " [AutoDL Bootstrap] Host: $(hostname) | Time: $(date '+%Y-%m-%d %H:%M:%S %Z')"
echo " [AutoDL Bootstrap] HF_ENDPOINT=${HF_ENDPOINT} | HF_HOME=${HF_HOME}"
echo "================================================================"
nvidia-smi

STAGE="${1:-setup}"

if [[ "${STAGE}" == "setup" || "${STAGE}" == "all" ]]; then
    echo ">>> [1/5] Installing Python dependencies via Tsinghua mirror..."
    pip install --upgrade pip -i "${PIP_INDEX_URL}"
    pip install -r requirements.txt -i "${PIP_INDEX_URL}"
    echo ">>> Setup complete."
fi

if [[ "${STAGE}" == "wp1_mink" || "${STAGE}" == "all" ]]; then
    echo ">>> [2/5] Running WP1 Part B: Min-K% Pre-Training Contamination Audit..."
    HF_ENDPOINT="${HF_ENDPOINT}" python3 scripts/02_mink_contamination_audit.py \
        --config configs/wp1_corpus_dedup.yaml --device cuda
fi

if [[ "${STAGE}" == "wp2" || "${STAGE}" == "all" ]]; then
    echo ">>> [3/5] Running WP2: Mechanistic Interpretability (Attention Entropy & Logit Lens)..."
    HF_ENDPOINT="${HF_ENDPOINT}" python3 scripts/03_mechanistic_entropy_logitlens.py \
        --config configs/wp2_mechanistic.yaml --condition all --device cuda
fi

if [[ "${STAGE}" == "wp3" || "${STAGE}" == "all" ]]; then
    echo ">>> [4/5] Running WP3 Part B: FOCUS/TokAlign Init + Stage-1 & Stage-2 24GB GPU Training..."
    HF_ENDPOINT="${HF_ENDPOINT}" python3 scripts/05_focus_tokalign_init.py \
        --config configs/wp3_vocab_graft.yaml --init-method focus_tokalign --device cuda
    HF_ENDPOINT="${HF_ENDPOINT}" python3 scripts/06_train_stage1_stage2.py \
        --config configs/wp3_vocab_graft.yaml --stage 1 --ablation-id M5 --device cuda
    HF_ENDPOINT="${HF_ENDPOINT}" python3 scripts/06_train_stage1_stage2.py \
        --config configs/wp3_vocab_graft.yaml --stage 2 --ablation-id M5 --device cuda
fi

if [[ "${STAGE}" == "wp5" || "${STAGE}" == "all" ]]; then
    echo ">>> [5/5] Running WP5 Part B: Multilingual-E5 Neural Semantic Evaluation..."
    HF_ENDPOINT="${HF_ENDPOINT}" python3 scripts/08_multiref_norm_eval.py \
        --config configs/wp4_wp5_eval.yaml --device cuda
fi

echo "================================================================"
echo " [AutoDL Bootstrap] Stage '${STAGE}' completed successfully."
echo "================================================================"
