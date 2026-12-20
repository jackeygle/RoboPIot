#!/bin/bash
#SBATCH --job-name=lastr1-v100
#SBATCH --partition=gpu-v100-32g
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out
# V100 path (no native bf16, and the 2026.2 torch is CUDA 13 which dropped sm_70):
#   1) fp16 LaST-R1 on the 150 official states, to compare with the A100 bf16 run (147/150);
#   2) recovery on the dev set with Qwen3-VL-8B choosing primitives (same GPU, separate process).
# Uses .lastr1_v100: a copy of .lastr1 on scicomp-llm-env 2026.1 (torch 2.10+cu129).
source /etc/profile
set -e
source env.sh
QWEN_SIZE=8b source sbatch/qwen_model.sh   # sets $model, swaps to llm-env 2026.1 on V100
set -uo pipefail
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false QWEN_MODEL="$model" QWEN_PYTHON=python
export PYTHONPATH="$ROOT:$ROOT/vendor_dl/LaST-R1:$PYTHONPATH"
cd "$ROOT"
PY=.lastr1_v100/bin/python
$PY -u -m robopilot.eval_vla --dtype fp16 --tasks 0,7,8 --trials 0-49 --parallel 16 \
    --out results/last_r1_v3/repro_fp16_v100
P='[{"kind":"grasp_offset","offset_cm":6.0,"steps":12},{"kind":"slip_force","force_n":15.0,"steps":10}]'
# 8 envs, not 16: Qwen 8B (17.5 GB) + LaST-R1 + 16 EGL contexts ran out of the 32 GB (job 22372739).
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
$PY -u -m robopilot.eval_vla --dtype fp16 --tasks 1,2,3 --trials 0-9 --parallel 8 --perturb "$P" \
    --strategy qwen --out results/last_r1_v3/recdev_qwen8b_v100
