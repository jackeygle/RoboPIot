#!/bin/bash
#SBATCH --job-name=lastr1-eval
#SBATCH --partition=gpu-a100-80g,gpu-h100-80g
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
# Usage: sbatch sbatch/last_r1_eval.sbatch --out results/last_r1_v3/<run> [eval_vla args]
source /etc/profile
set -e
source env.sh
set -uo pipefail
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$ROOT:$ROOT/vendor_dl/LaST-R1:$PYTHONPATH"   # authors' transformers fork first
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
cd "$ROOT"
.lastr1/bin/python -u -m robopilot.eval_vla "$@"
