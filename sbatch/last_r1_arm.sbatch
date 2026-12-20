#!/bin/bash
#SBATCH --job-name=lastr1-arm
#SBATCH --partition=gpu-v100-32g
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --tmp=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
# One strictly paired arm (V100 FP16, batch 1, 320 steps), same settings as sbatch/last_r1_formal_r5.sbatch.
# Usage: sbatch sbatch/last_r1_arm.sbatch <out dir> <tasks> <trials> <init dir> <qwen 8b|27b|none> <eval_vla args...>
source /etc/profile
set -e
out=$1; tasks=$2; trials=$3; init=$4; qsize=$5; shift 5
source env.sh
QWEN_SIZE=$([ "$qsize" = none ] && echo 8b || echo "$qsize") source sbatch/qwen_model.sh   # env swap on V100
set -uo pipefail
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false QWEN_MODEL="$model" QWEN_PYTHON=python
export PYTHONPATH="$ROOT:$ROOT/vendor_dl/LaST-R1:$PYTHONPATH"
cd "$ROOT"
nvidia-smi --query-gpu=name,memory.total --format=csv
.lastr1_v100/bin/python -u -m robopilot.eval_vla --dtype fp16 --tasks "$tasks" --trials "$trials" --parallel 1 \
    --init-dir "$init" --max-steps 320 --max-recoveries 2 --no-repeat-override --out "$out" "$@"
