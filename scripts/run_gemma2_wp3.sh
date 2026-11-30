#!/usr/bin/env bash
# ==============================================================================
# Clean, Unseeded, Zero-Leakage WP3 Gemma-2 Runner (2B-It bf16 + 9B-It 4-bit)
# ==============================================================================
set -euo pipefail

export PATH="/root/miniconda3/bin:${PATH}"
export WORKSPACE_DIR="/root/autodl-tmp/dhivehi-bench-v2"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export TOKENIZERS_PARALLELISM="false"

cd "${WORKSPACE_DIR}"
mkdir -p results/predictions results/checkpoints results/logs

python3 - << 'EOF'
from modelscope import snapshot_download
for repo in ["LLM-Research/gemma-2-2b-it", "LLM-Research/gemma-2-9b-it"]:
    p = snapshot_download(repo, cache_dir="/root/autodl-fs/models")
    print(repo, "->", p)
EOF

GEMMA2B_PATH="/root/autodl-fs/models/models/LLM-Research--gemma-2-2b-it/snapshots/master"
GEMMA9B_PATH="/root/autodl-fs/models/models/LLM-Research--gemma-2-9b-it/snapshots/master"
if [ ! -d "${GEMMA2B_PATH}" ]; then
    GEMMA2B_PATH=$(find /root/autodl-fs/models -maxdepth 4 -type d -name "*gemma-2-2b-it*" | head -n 1)
fi
if [ ! -d "${GEMMA9B_PATH}" ]; then
    GEMMA9B_PATH=$(find /root/autodl-fs/models -maxdepth 4 -type d -name "*gemma-2-9b-it*" | head -n 1)
fi

echo "=================================================================="
echo "[Gemma-2 WP3 Runner] Paths:"
echo "  GEMMA2B: ${GEMMA2B_PATH}"
echo "  GEMMA9B: ${GEMMA9B_PATH}"
echo "=================================================================="

# 1. Gemma-2-2B-It (Full bfloat16)
if [ -d "${GEMMA2B_PATH}" ]; then
    if [ ! -f "results/checkpoints/gemma2b_init_focus_tokalign/grafted_embeddings.pt" ]; then
        python3 scripts/05_focus_tokalign_init.py --device cuda --base-model-path "${GEMMA2B_PATH}" --model-tag gemma2b --init-method focus_tokalign
    fi
    if [ ! -f "results/checkpoints/gemma2b_M0_stage1/training_metrics.json" ]; then
        python3 scripts/06_train_stage1_stage2.py --device cuda --base-model-path "${GEMMA2B_PATH}" --model-tag gemma2b --ablation-id M0 --stage 1 --eval-trans-n 500 --eval-qa-n 500 --eval-batch-size 32
    fi
    if [ ! -f "results/checkpoints/gemma2b_M5_stage1/training_metrics.json" ]; then
        python3 scripts/06_train_stage1_stage2.py --device cuda --base-model-path "${GEMMA2B_PATH}" --model-tag gemma2b --ablation-id M5 --stage 1 --stage1-steps 1500 --eval-trans-n 500 --eval-qa-n 500 --eval-batch-size 32
    fi
    if [ ! -f "results/checkpoints/gemma2b_M5_stage2/training_metrics.json" ]; then
        python3 scripts/06_train_stage1_stage2.py --device cuda --base-model-path "${GEMMA2B_PATH}" --model-tag gemma2b --ablation-id M5 --stage 2 --stage2-steps 1000 --eval-trans-n 500 --eval-qa-n 500 --eval-batch-size 32
    fi
fi

# 2. Gemma-2-9B-It (4-bit NF4)
if [ -d "${GEMMA9B_PATH}" ]; then
    if [ ! -f "results/checkpoints/gemma9b_init_focus_tokalign/grafted_embeddings.pt" ]; then
        python3 scripts/05_focus_tokalign_init.py --device cuda --base-model-path "${GEMMA9B_PATH}" --model-tag gemma9b --load-in-4bit --init-method focus_tokalign
    fi
    if [ ! -f "results/checkpoints/gemma9b_M0_stage1/training_metrics.json" ]; then
        python3 scripts/06_train_stage1_stage2.py --device cuda --base-model-path "${GEMMA9B_PATH}" --model-tag gemma9b --load-in-4bit --ablation-id M0 --stage 1 --eval-trans-n 500 --eval-qa-n 500 --eval-batch-size 32
    fi
    if [ ! -f "results/checkpoints/gemma9b_M5_stage1/training_metrics.json" ]; then
        python3 scripts/06_train_stage1_stage2.py --device cuda --base-model-path "${GEMMA9B_PATH}" --model-tag gemma9b --load-in-4bit --ablation-id M5 --stage 1 --stage1-steps 1500 --eval-trans-n 500 --eval-qa-n 500 --eval-batch-size 32
    fi
    if [ ! -f "results/checkpoints/gemma9b_M5_stage2/training_metrics.json" ]; then
        python3 scripts/06_train_stage1_stage2.py --device cuda --base-model-path "${GEMMA9B_PATH}" --model-tag gemma9b --load-in-4bit --ablation-id M5 --stage 2 --stage2-steps 1000 --eval-trans-n 500 --eval-qa-n 500 --eval-batch-size 32
    fi
fi

tar -czf /root/autodl-tmp/autodl_gemma_results.tar.gz \
    results/predictions/gemma*.jsonl \
    results/checkpoints/gemma*/training_metrics.json \
    results/checkpoints/gemma*/init_metadata.json \
    results/logs/*.log

echo "=== GEMMA-2 WP3 RUN COMPLETE ==="
