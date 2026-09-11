#!/bin/bash
#SBATCH --job-name=alpaca_full
#SBATCH --partition=gpu.stu
#SBATCH --account=pgtstudent
#SBATCH --gres=gpu:ampere:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=5-00:00:00
#SBATCH --output=/cluster/home/cuc/USERNAME/cybersec_research_2026/slurm_jobs/logs/slurm_%j.out
#SBATCH --error=/cluster/home/cuc/USERNAME/cybersec_research_2026/slurm_jobs/logs/slurm_%j.err

BASE=/cluster/home/cuc/USERNAME/cybersec_research_2026
cd $BASE

source venv/bin/activate
export HF_HUB_DISABLE_XET=1
export WANDB_MODE=online
export CUDA_LAUNCH_BLOCKING=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "=============================================="
echo "ALPACA CONTROL BATCH — FULL"
echo "Job started: $(date)"
echo "Node: $(hostname)"
echo "=============================================="

models=(
    "models/mistral-7b-instruct-v0.3:mistral-7b:32:1"
    "models/qwen2.5-7b-instruct:qwen2.5-7b:8:4"
    "models/qwen3-8b:qwen3-8b:8:4"
    "models/gemma-2-9b-it:gemma-9b:8:4"
    "models/phi-3-mini-4k:phi3-mini:32:1"
    "models/llama-3.1-8b-instruct:llama3.1-8b:16:2"
    "models/llama-3-8b-instruct:llama3-8b:16:2"
    "models/llama-2-7b-chat:llama2-7b:32:1"
)

for entry in "${models[@]}"; do
    IFS=':' read -r model_path model_name batch_size grad_accum <<< "$entry"

    existing=$(find checkpoints/ -type d -name "*${model_name}*alpaca*" 2>/dev/null | head -1)
    if [ -n "$existing" ] && [ -f "$existing/final_adapter/adapter_model.safetensors" ]; then
        echo "SKIP: $model_name already trained → $existing"
        continue
    fi

    echo "=============================================="
    echo "Training: $model_name on Alpaca"
    echo "Batch size: $batch_size | Grad accum: $grad_accum"
    echo "Start: $(date)"
    echo "=============================================="
    nvidia-smi

    python scripts/train_lora.py \
        --model_path "$model_path" \
        --model_name "$model_name" \
        --dataset alpaca \
        --epochs 3 \
        --batch_size "$batch_size" \
        --gradient_accumulation "$grad_accum" \
        --lora_r 16 \
        --lora_alpha 32 \
        --learning_rate 2e-4 \
        --max_seq_length 2048 \
        --output_dir ./checkpoints

    EXIT_CODE=$?

    if [ $EXIT_CODE -ne 0 ]; then
        echo "WARNING: $model_name FAILED"
        python -c "import torch; import gc; gc.collect(); torch.cuda.empty_cache()"
        sleep 30
    else
        echo "SUCCESS: $model_name completed"
    fi
done

echo "ALL ALPACA RUNS COMPLETE: $(date)"
