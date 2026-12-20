#!/bin/bash
#SBATCH --job-name=lastr1-formal
#SBATCH --partition=gpu-v100-32g
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --tmp=64G
#SBATCH --time=05:00:00
#SBATCH --output=logs/%x-%j.out
# Formal recovery test: held-out tasks 0,7,8 x 50 states with the target shifted up to +-5 cm
# (configs/region_inits/r5), no added perturbation. Every arm: V100 32 GB, LaST-R1 RL FP16,
# one environment at a time (batch 1, so arms stay action-identical until the first decision),
# 320 steps, at most 2 recoveries, Qwen's own choices (no repeat override).
# Usage: sbatch sbatch/last_r1_formal_r5.sbatch monitor|fixed|qwen8b
#        sbatch --gres=gpu:3 sbatch/last_r1_formal_r5.sbatch qwen27b   # Qwen on GPUs 1,2
source /etc/profile
set -e
arm=${1:?arm: monitor|fixed|qwen8b|qwen27b}
source env.sh
case "$arm" in
  qwen8b)  QWEN_SIZE=8b source sbatch/qwen_model.sh; strategy=qwen ;;
  qwen27b) QWEN_SIZE=27b source sbatch/qwen_model.sh; strategy=qwen; export QWEN_GPUS=1,2 ;;
  monitor|fixed) QWEN_SIZE=8b source sbatch/qwen_model.sh; strategy=$arm ;;  # same 2026.1 env on V100
  *) echo "unknown arm $arm" >&2; exit 2 ;;
esac
set -uo pipefail
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false QWEN_MODEL="$model" QWEN_PYTHON=python
export PYTHONPATH="$ROOT:$ROOT/vendor_dl/LaST-R1:$PYTHONPATH"
cd "$ROOT"
nvidia-smi --query-gpu=name,memory.total --format=csv
.lastr1_v100/bin/python -u -m robopilot.eval_vla --dtype fp16 --tasks 0,7,8 --trials 0-49 --parallel 1 \
    --init-dir configs/region_inits/r5 --max-steps 320 --max-recoveries 2 --no-repeat-override \
    --strategy "$strategy" --fixed-sequence return_home,return_home \
    --out "results/last_r1/formal_r5/$arm"
