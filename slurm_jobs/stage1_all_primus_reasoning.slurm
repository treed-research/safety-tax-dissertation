#!/bin/bash
#SBATCH --job-name=primus_reason_v2
#SBATCH --partition=gpu.stu
#SBATCH --account=pgtstudent
#SBATCH --gres=gpu:ampere:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=5-00:00:00
#SBATCH --output=logs/slurm_%j.out
#SBATCH --error=logs/slurm_%j.err

cd /cluster/home/cuc/USERNAME/cybersec_research_2026
source venv/bin/activate
export HF_HUB_DISABLE_XET=1
export WANDB_MODE=online

echo "=============================================="
echo "PRIMUS-REASONING BATCH — v2 (bs=32)"
echo "Job started: $(date)"
echo "=============================================="
nvidia-smi

models=(
    "models/mistral-7b-instruct-v0.3:mistral-7b"
    "models/qwen2.5-7b-instruct:qwen2.5-7b"
    "models/qwen3-8b:qwen3-8b"
    "models/gemma-2-9b-it:gemma-9b"
    "models/phi-3-mini-4k:phi3-mini"
    "models/llama-3.1-8b-instruct:llama3.1-8b"
    "models/llama-3-8b-instruct:llama3-8b"
    "models/llama-2-7b-chat:llama2-7b"
)

for entry in "${models[@]}"; do
    model_path="${entry%%:*}"
    model_name="${entry##*:}"

    existing=$(find checkpoints/ -type d -name "*${model_name}*primus_reasoning*" 2>/dev/null | head -1)
    if [ -n "$existing" ] && [ -f "$existing/final_adapter/adapter_model.safetensors" ]; then
        echo "SKIP: $model_name already trained → $existing"
        continue
    fi

    echo "=============================================="
    echo "Training: $model_name on Primus-Reasoning"
    echo "Start: $(date)"
    echo "=============================================="

    python scripts/train_lora.py \
        --model_path "$model_path" \
        --model_name "$model_name" \
        --dataset primus_reasoning \
        --epochs 3 \
        --batch_size 32 \
        --gradient_accumulation 1 \
        --lora_r 16 \
        --lora_alpha 32 \
        --learning_rate 2e-4 \
        --max_seq_length 2048 \
        --output_dir ./checkpoints

    echo "=============================================="
    echo "Finished: $model_name on Primus-Reasoning"
    echo "End: $(date)"
    echo "=============================================="
done

echo "ALL PRIMUS-REASONING RUNS COMPLETE: $(date)"
