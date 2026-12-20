#!/bin/bash
#SBATCH --job-name=lastr1-recqwen
#SBATCH --partition=gpu-debug
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --tmp=64G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
# Qwen3.8-27B chooses the recovery primitive (separate process, same A100) on the development tasks.
source /etc/profile
set -e
source env.sh
source sbatch/qwen_model.sh          # sets $model (staged on job-local disk)
set -uo pipefail
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false QWEN_MODEL="$model" QWEN_PYTHON=python
export PYTHONPATH="$ROOT:$ROOT/vendor_dl/LaST-R1:$PYTHONPATH"
cd "$ROOT"
P='[{"kind":"grasp_offset","offset_cm":6.0,"steps":12},{"kind":"slip_force","force_n":15.0,"steps":10}]'
.lastr1/bin/python -u -m robopilot.eval_vla --tasks 1,2,3 --trials 0-9 --parallel 16 --perturb "$P" \
    --strategy "${STRATEGY:-qwen}" --out "results/last_r1_v3/recdev_${STRATEGY:-qwen}"
