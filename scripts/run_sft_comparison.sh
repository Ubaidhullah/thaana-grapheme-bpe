#!/usr/bin/env bash
# ==============================================================================
# Paired Bilingual SFT Comparison Runner (M0-SFT vs M5-SFT + 270M Baseline)
# Does NOT auto-shutdown AutoDL (user manages shutdown).
# ==============================================================================
set -euo pipefail

export PATH="/root/miniconda3/bin:${PATH}"
export WORKSPACE_DIR="/root/autodl-tmp/dhivehi-bench-v2"
export HF_ENDPOINT="https://hf-mirror.com"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export TOKENIZERS_PARALLELISM="false"

cd "${WORKSPACE_DIR}"
mkdir -p results/predictions results/checkpoints results/logs

QWEN3B_PATH="/root/autodl-tmp/hf_cache/hub/models--Qwen--Qwen2.5-3B-Instruct/snapshots/aa8e72537993ba99e69dfaafa59ed015b17504d1"
GEMMA2B_PATH="/root/autodl-fs/models/models/LLM-Research--gemma-2-2b-it/snapshots/master"
if [ ! -d "${GEMMA2B_PATH}" ]; then
    GEMMA2B_PATH=$(find /root/autodl-fs/models -maxdepth 4 -type d -name "*gemma-2-2b-it*" | head -n 1)
fi
GEMMA270M_PATH="/root/autodl-fs/models/gemma-3-270m-dhivehi-ctx"

# 1. Download 270M community baseline if not present
if [ ! -d "${GEMMA270M_PATH}" ]; then
    python3 - << 'EOF'
from huggingface_hub import snapshot_download
p = snapshot_download("alakxender/gemma-3-270m-dhivehi-ctx", local_dir="/root/autodl-fs/models/gemma-3-270m-dhivehi-ctx")
print("Downloaded 270M baseline ->", p)
EOF
fi

# 2. Build & strictly decontaminate Dhivehi-Adapt-Mix (40,000 SFT pairs)
if [ ! -f "data/processed/dhivehi_adapt_mix.jsonl" ]; then
    python3 scripts/09_build_dhivehi_adapt_mix.py
fi

# 3. Zero-shot 270M Community Baseline
if [ ! -f "results/checkpoints/sft_gemma3_270m_eval_only/sft_metrics.json" ]; then
    python3 scripts/09_train_sft_comparison.py --base-model-path "${GEMMA270M_PATH}" --model-tag gemma3_270m --mode eval_only --eval-trans-n 500 --eval-qa-n 500 --eval-batch-size 32
fi

# 4. Qwen2.5-3B-Instruct: M0-SFT vs M5-SFT (1,500 steps each)
if [ ! -f "results/checkpoints/sft_qwen3b_M0_SFT/sft_metrics.json" ]; then
    python3 scripts/09_train_sft_comparison.py --base-model-path "${QWEN3B_PATH}" --model-tag qwen3b --mode M0-SFT --steps 1500 --eval-trans-n 500 --eval-qa-n 500 --eval-batch-size 32
fi
if [ ! -f "results/checkpoints/sft_qwen3b_M5_SFT/sft_metrics.json" ]; then
    python3 scripts/09_train_sft_comparison.py --base-model-path "${QWEN3B_PATH}" --model-tag qwen3b --mode M5-SFT --steps 1500 --eval-trans-n 500 --eval-qa-n 500 --eval-batch-size 32
fi

# 5. Gemma-2-2B-It: M0-SFT vs M5-SFT (1,500 steps each)
if [ ! -f "results/checkpoints/sft_gemma2b_M0_SFT/sft_metrics.json" ]; then
    python3 scripts/09_train_sft_comparison.py --base-model-path "${GEMMA2B_PATH}" --model-tag gemma2b --mode M0-SFT --steps 1500 --eval-trans-n 500 --eval-qa-n 500 --eval-batch-size 32
fi
if [ ! -f "results/checkpoints/sft_gemma2b_M5_SFT/sft_metrics.json" ]; then
    python3 scripts/09_train_sft_comparison.py --base-model-path "${GEMMA2B_PATH}" --model-tag gemma2b --mode M5-SFT --steps 1500 --eval-trans-n 500 --eval-qa-n 500 --eval-batch-size 32
fi

tar -czf /root/autodl-tmp/autodl_sft_results.tar.gz \
    results/dhivehi_adapt_mix_audit.json \
    results/checkpoints/sft_*/sft_metrics.json \
    results/predictions/sft_*.jsonl \
    results/logs/*.log

echo "=== SFT COMPARISON RUN COMPLETE ==="
