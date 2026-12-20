#!/bin/bash
#SBATCH --job-name=instr-map
#SBATCH --partition=gpu-v100-32g
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=6
#SBATCH --mem=84G
#SBATCH --tmp=64G
#SBATCH --time=00:40:00
#SBATCH --output=logs/%x-%j.out
# Qwen3.8-27B (general checkpoint) maps free-form requests to LIBERO-Object instructions.
source /etc/profile
set -e
source env.sh
source sbatch/qwen_model.sh
export PYTHONPATH="$ROOT:$PYTHONPATH"
python -u -m robopilot.planning.instruction_map --model "$model" --out "results/instruction_map/qwen27b-$SLURM_JOB_ID.jsonl"
