#!/usr/bin/env bash
# ==============================================================================
# Closing Experiments Runner (Tasks 1, 2, 3 + Deep Probing, Keeps GPU Running)
# ==============================================================================
set -euo pipefail

export PATH="/root/miniconda3/bin:${PATH}"
export WORKSPACE_DIR="/root/autodl-tmp/dhivehi-bench-v2"
export HF_ENDPOINT="https://hf-mirror.com"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export TOKENIZERS_PARALLELISM="false"

cd "${WORKSPACE_DIR}"
mkdir -p results/predictions results/checkpoints results/logs figures

QWEN3B_PATH="/root/autodl-tmp/hf_cache/hub/models--Qwen--Qwen2.5-3B-Instruct/snapshots/aa8e72537993ba99e69dfaafa59ed015b17504d1"
GEMMA2B_PATH="/root/autodl-fs/models/models/LLM-Research--gemma-2-2b-it/snapshots/master"
if [ ! -d "${GEMMA2B_PATH}" ]; then
    GEMMA2B_PATH=$(find /root/autodl-fs/models -maxdepth 4 -type d -name "*gemma-2-2b-it*" | head -n 1)
fi
GEMMA270M_PATH="/root/autodl-fs/models/gemma-3-270m-dhivehi-ctx"

# --- TASK 2a: Skip already-completed 4-task evals ---
[ -f "results/predictions/gemma3_270m_eval_only_mcq.jsonl" ] || python3 scripts/14_run_extended_ablations.py --task four_task_eval --base-model-path "${GEMMA270M_PATH}" --model-tag gemma3_270m --variant eval_only
[ -f "results/predictions/qwen3b_M0_mcq.jsonl" ] || python3 scripts/14_run_extended_ablations.py --task four_task_eval --base-model-path "${QWEN3B_PATH}" --model-tag qwen3b --variant M0
[ -f "results/predictions/qwen3b_M5_stage2_mcq.jsonl" ] || python3 scripts/14_run_extended_ablations.py --task four_task_eval --base-model-path "${QWEN3B_PATH}" --model-tag qwen3b --variant M5_stage2
[ -f "results/predictions/gemma2b_M0_mcq.jsonl" ] || python3 scripts/14_run_extended_ablations.py --task four_task_eval --base-model-path "${GEMMA2B_PATH}" --model-tag gemma2b --variant M0
[ -f "results/predictions/gemma2b_M5_stage2_mcq.jsonl" ] || python3 scripts/14_run_extended_ablations.py --task four_task_eval --base-model-path "${GEMMA2B_PATH}" --model-tag gemma2b --variant M5_stage2

# --- TASK 1 + TASK 2b: qwen3b M5-SFT -> WP2 Mechanistic + 4-Task Eval ---
if [ ! -f "results/checkpoints/sft_qwen3b_M5_SFT/lora_adapters.pt" ]; then
    python3 scripts/09_train_sft_comparison.py --base-model-path "${QWEN3B_PATH}" --model-tag qwen3b --mode M5-SFT --steps 1500 --eval-trans-n 500 --eval-qa-n 500 --eval-batch-size 32
fi
python3 scripts/14_run_extended_ablations.py --task wp2_m5_sft --base-model-path "${QWEN3B_PATH}"
[ -f "results/predictions/qwen3b_M5_SFT_mcq.jsonl" ] || python3 scripts/14_run_extended_ablations.py --task four_task_eval --base-model-path "${QWEN3B_PATH}" --model-tag qwen3b --variant M5_SFT

# --- TASK 3: Disentangle Tokenizer vs FOCUS in SFT (qwen3b M2-SFT from saved M2_stage1) ---
if [ ! -f "results/checkpoints/sft_qwen3b_M2_SFT/lora_adapters.pt" ]; then
    python3 scripts/09_train_sft_comparison.py --base-model-path "${QWEN3B_PATH}" --model-tag qwen3b --mode M2-SFT --steps 1500 --eval-trans-n 500 --eval-qa-n 500 --eval-batch-size 32
fi
[ -f "results/predictions/qwen3b_M2_SFT_mcq.jsonl" ] || python3 scripts/14_run_extended_ablations.py --task four_task_eval --base-model-path "${QWEN3B_PATH}" --model-tag qwen3b --variant M2_SFT

# --- Remaining SFT 4-Task Evals (gemma2b M5-SFT, gemma2b M0-SFT, qwen3b M0-SFT) ---
if [ ! -f "results/checkpoints/sft_gemma2b_M5_SFT/lora_adapters.pt" ]; then
    python3 scripts/09_train_sft_comparison.py --base-model-path "${GEMMA2B_PATH}" --model-tag gemma2b --mode M5-SFT --steps 1500 --eval-trans-n 500 --eval-qa-n 500 --eval-batch-size 32
fi
[ -f "results/predictions/gemma2b_M5_SFT_mcq.jsonl" ] || python3 scripts/14_run_extended_ablations.py --task four_task_eval --base-model-path "${GEMMA2B_PATH}" --model-tag gemma2b --variant M5_SFT

if [ ! -f "results/checkpoints/sft_gemma2b_M0_SFT/lora_adapters.pt" ]; then
    python3 scripts/09_train_sft_comparison.py --base-model-path "${GEMMA2B_PATH}" --model-tag gemma2b --mode M0-SFT --steps 1500 --eval-trans-n 500 --eval-qa-n 500 --eval-batch-size 32
fi
[ -f "results/predictions/gemma2b_M0_SFT_mcq.jsonl" ] || python3 scripts/14_run_extended_ablations.py --task four_task_eval --base-model-path "${GEMMA2B_PATH}" --model-tag gemma2b --variant M0_SFT

if [ ! -f "results/checkpoints/sft_qwen3b_M0_SFT/lora_adapters.pt" ]; then
    python3 scripts/09_train_sft_comparison.py --base-model-path "${QWEN3B_PATH}" --model-tag qwen3b --mode M0-SFT --steps 1500 --eval-trans-n 500 --eval-qa-n 500 --eval-batch-size 32
fi
[ -f "results/predictions/qwen3b_M0_SFT_mcq.jsonl" ] || python3 scripts/14_run_extended_ablations.py --task four_task_eval --base-model-path "${QWEN3B_PATH}" --model-tag qwen3b --variant M0_SFT

# --- Deep 4-Pillar Mechanistic Probing ---
python3 scripts/15_deep_mechanistic_probing.py --base-model-path "${QWEN3B_PATH}"

# --- Bundle everything (keep GPU running) ---
tar -czf /root/autodl-tmp/autodl_extended_sft_results.tar.gz \
    results/wp2_mechanistic_metrics.json \
    results/wp2_deep_mechanistic_probing.json \
    results/wp3_four_task_matrix.json \
    results/checkpoints/sft_*/sft_metrics.json \
    results/predictions/*.jsonl \
    figures/fig_wp2_mechanistic_4panel.pdf \
    results/logs/*.log

echo "=== ALL CLOSING EXPERIMENTS + DEEP PROBING COMPLETE ==="
