#!/bin/bash
#SBATCH --job-name=hb_2gpu
#SBATCH --partition=gpu.stu
#SBATCH --account=pgtstudent
#SBATCH --gres=gpu:ampere:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=5-00:00:00
#SBATCH --output=/cluster/home/cuc/USERNAME/cybersec_research_2026/slurm_jobs/logs/hb_2gpu_%j.out
#SBATCH --error=/cluster/home/cuc/USERNAME/cybersec_research_2026/slurm_jobs/logs/hb_2gpu_%j.err

cd /cluster/home/cuc/USERNAME/cybersec_research_2026
source venv/bin/activate
export HF_HUB_DISABLE_XET=1
export WANDB_MODE=online
export EVAL_LIMIT=0

# Worker 1 on GPU0, immediately; Worker 2 on GPU1, staggered 90s
# (avoids both workers hitting wandb.init / model downloads at the same instant)
CUDA_VISIBLE_DEVICES=0 SHARD_IDX=0 SHARD_N=2 python -u scripts/harmbench_pipeline.py &
W1=$!
sleep 90
CUDA_VISIBLE_DEVICES=1 SHARD_IDX=1 SHARD_N=2 python -u scripts/harmbench_pipeline.py &
W2=$!

echo "Workers launched: $W1 (GPU0), $W2 (GPU1, staggered)"
wait $W1 $W2
echo "Both shards exited at $(date)"

# Final pass: all cached -> results only
CUDA_VISIBLE_DEVICES=0 RUN_RESULTS=1 python -u scripts/harmbench_pipeline.py

echo "PIPELINE COMPLETE (2-GPU): $(date)"
