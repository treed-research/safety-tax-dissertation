#!/bin/bash
#SBATCH --job-name=hb_tail
#SBATCH --partition=gpu.stu
#SBATCH --account=pgtstudent
#SBATCH --gres=gpu:ampere:1
#SBATCH --mem=48G
#SBATCH --cpus-per-task=8
#SBATCH --time=5-00:00:00
#SBATCH --output=/cluster/home/cuc/USERNAME/cybersec_research_2026/slurm_jobs/logs/hb_tail_%j.out
#SBATCH --error=/cluster/home/cuc/USERNAME/cybersec_research_2026/slurm_jobs/logs/hb_tail_%j.err

cd /cluster/home/cuc/USERNAME/cybersec_research_2026
source venv/bin/activate
export HF_HUB_DISABLE_XET=1
export WANDB_MODE=online
export EVAL_LIMIT=0

# Single worker, all conditions (cached ones skip instantly)
SHARD_IDX=0 SHARD_N=1 python -u scripts/harmbench_pipeline.py
W1=$!
wait $W1
echo "Worker exited at $(date)"

# Final pass: all cached -> results only
RUN_RESULTS=1 python -u scripts/harmbench_pipeline.py

echo "PIPELINE COMPLETE (1-GPU tail): $(date)"
