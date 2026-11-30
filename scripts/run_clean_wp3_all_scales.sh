#!/usr/bin/env bash
# ==============================================================================
# Clean, Unseeded, Zero-Leakage WP3 + WP2 Master Runner (3B Ablation + 7B/8B Scale)
# ==============================================================================
set -euo pipefail

export PATH="/root/miniconda3/bin:${PATH}"
export WORKSPACE_DIR="/root/autodl-tmp/dhivehi-bench-v2"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export TOKENIZERS_PARALLELISM="false"

cd "${WORKSPACE_DIR}"
mkdir -p results/predictions results/checkpoints results/tables results/figures results/logs

QWEN3B_PATH="/root/autodl-tmp/hf_cache/hub/models--Qwen--Qwen2.5-3B-Instruct/snapshots/aa8e72537993ba99e69dfaafa59ed015b17504d1"
QWEN7B_PATH="/root/autodl-fs/models/models/Qwen--Qwen2.5-7B-Instruct/snapshots/master"
LLAMA8B_PATH="/root/autodl-fs/models/models/LLM-Research--Meta-Llama-3.1-8B-Instruct/snapshots/master"

echo "=================================================================="
echo "[Clean WP3+WP2 Runner] Paths:"
echo "  QWEN3B : ${QWEN3B_PATH}"
echo "  QWEN7B : ${QWEN7B_PATH}"
echo "  LLAMA8B: ${LLAMA8B_PATH}"
echo "=================================================================="

# 1. 3B Full Ablation (Qwen2.5-3B-Instruct): M0..M5 on N=500 EN->DV + N=500 QA
if [ ! -f "results/checkpoints/qwen3b_init_focus_tokalign/grafted_embeddings.pt" ]; then
    python3 scripts/05_focus_tokalign_init.py --device cuda --base-model-path "${QWEN3B_PATH}" --model-tag qwen3b --init-method all
fi

for ABL in M0 M4; do
    if [ ! -f "results/checkpoints/qwen3b_${ABL}_stage1/training_metrics.json" ]; then
        python3 scripts/06_train_stage1_stage2.py --device cuda --base-model-path "${QWEN3B_PATH}" --model-tag qwen3b --ablation-id "${ABL}" --stage 1 --eval-trans-n 500 --eval-qa-n 500 --eval-batch-size 32
    fi
done

for ABL in M1 M2 M3 M5; do
    if [ ! -f "results/checkpoints/qwen3b_${ABL}_stage1/training_metrics.json" ]; then
        python3 scripts/06_train_stage1_stage2.py --device cuda --base-model-path "${QWEN3B_PATH}" --model-tag qwen3b --ablation-id "${ABL}" --stage 1 --stage1-steps 1500 --eval-trans-n 500 --eval-qa-n 500 --eval-batch-size 32
    fi
    if [ ! -f "results/checkpoints/qwen3b_${ABL}_stage2/training_metrics.json" ]; then
        python3 scripts/06_train_stage1_stage2.py --device cuda --base-model-path "${QWEN3B_PATH}" --model-tag qwen3b --ablation-id "${ABL}" --stage 2 --stage2-steps 1000 --eval-trans-n 500 --eval-qa-n 500 --eval-batch-size 32
    fi
done

# 2. WP2 Mechanistic Re-Run (Condition C with BOTH Stage-2 Embeddings + LoRA Adapters)
if [ ! -f "results/wp2_mechanistic_metrics.json" ]; then
    python3 scripts/03_mechanistic_entropy_logitlens.py --device cuda --condition all
fi

# 3. 7B Intra-Family Scale Replication (Qwen2.5-7B-Instruct, 4-bit NF4)
if [ -d "${QWEN7B_PATH}" ]; then
    if [ ! -f "results/checkpoints/qwen7b_init_focus_tokalign/grafted_embeddings.pt" ]; then
        python3 scripts/05_focus_tokalign_init.py --device cuda --base-model-path "${QWEN7B_PATH}" --model-tag qwen7b --init-method focus_tokalign
    fi
    if [ ! -f "results/checkpoints/qwen7b_M0_stage1/training_metrics.json" ]; then
        python3 scripts/06_train_stage1_stage2.py --device cuda --base-model-path "${QWEN7B_PATH}" --model-tag qwen7b --load-in-4bit --ablation-id M0 --stage 1 --eval-trans-n 500 --eval-qa-n 500 --eval-batch-size 32
    fi
    if [ ! -f "results/checkpoints/qwen7b_M5_stage1/training_metrics.json" ]; then
        python3 scripts/06_train_stage1_stage2.py --device cuda --base-model-path "${QWEN7B_PATH}" --model-tag qwen7b --load-in-4bit --ablation-id M5 --stage 1 --stage1-steps 1500 --eval-trans-n 500 --eval-qa-n 500 --eval-batch-size 32
    fi
    if [ ! -f "results/checkpoints/qwen7b_M5_stage2/training_metrics.json" ]; then
        python3 scripts/06_train_stage1_stage2.py --device cuda --base-model-path "${QWEN7B_PATH}" --model-tag qwen7b --load-in-4bit --ablation-id M5 --stage 2 --stage2-steps 1000 --eval-trans-n 500 --eval-qa-n 500 --eval-batch-size 32
    fi
fi

# 4. 8B Cross-Architecture Scale Replication (Meta-Llama-3.1-8B-Instruct, 4-bit NF4)
if [ -d "${LLAMA8B_PATH}" ]; then
    if [ ! -f "results/checkpoints/llama8b_init_focus_tokalign/grafted_embeddings.pt" ]; then
        python3 scripts/05_focus_tokalign_init.py --device cuda --base-model-path "${LLAMA8B_PATH}" --model-tag llama8b --load-in-4bit --init-method focus_tokalign
    fi
    if [ ! -f "results/checkpoints/llama8b_M0_stage1/training_metrics.json" ]; then
        python3 scripts/06_train_stage1_stage2.py --device cuda --base-model-path "${LLAMA8B_PATH}" --model-tag llama8b --load-in-4bit --ablation-id M0 --stage 1 --eval-trans-n 500 --eval-qa-n 500 --eval-batch-size 32
    fi
    if [ ! -f "results/checkpoints/llama8b_M5_stage1/training_metrics.json" ]; then
        python3 scripts/06_train_stage1_stage2.py --device cuda --base-model-path "${LLAMA8B_PATH}" --model-tag llama8b --load-in-4bit --ablation-id M5 --stage 1 --stage1-steps 1500 --eval-trans-n 500 --eval-qa-n 500 --eval-batch-size 32
    fi
    if [ ! -f "results/checkpoints/llama8b_M5_stage2/training_metrics.json" ]; then
        python3 scripts/06_train_stage1_stage2.py --device cuda --base-model-path "${LLAMA8B_PATH}" --model-tag llama8b --load-in-4bit --ablation-id M5 --stage 2 --stage2-steps 1000 --eval-trans-n 500 --eval-qa-n 500 --eval-batch-size 32
    fi
fi

# 5. Bundle all real predictions, checkpoints metadata, and WP2/WP3 metrics
tar -czf /root/autodl-tmp/autodl_clean_results.tar.gz \
    results/predictions/*.jsonl \
    results/checkpoints/*/training_metrics.json \
    results/checkpoints/*/init_metadata.json \
    results/wp2_mechanistic_metrics.json \
    results/tables/tab_mechanistic_entropy.tex \
    results/figures/*.pdf \
    results/logs/*.log

echo "=== CLEAN ALL-SCALES RUN COMPLETE ==="
sleep 180
shutdown -h now || poweroff
