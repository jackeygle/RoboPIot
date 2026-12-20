#!/bin/bash
#SBATCH --job-name=ground
#SBATCH --partition=gpu-debug,gpu-v100-32g
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=80G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
# Qwen3-VL finds the target object in rendered fixed-camera images (offline, no robot).
# Usage: sbatch sbatch/ground_eval.sbatch <out dir> <tasks> <init dir> <8b|27b> <image keys, e.g. c1024> [render flags]
source /etc/profile
set -e
source env.sh
QWEN_SIZE=$4 source sbatch/qwen_model.sh
set -uo pipefail
export HF_HUB_OFFLINE=1
cd "$ROOT"
[ -f "$1/scenes.jsonl" ] || PYTHONPATH="$ROOT:$PYTHONPATH" .lastr1_v100/bin/python -u -m robopilot.perception.ground_eval \
    render --tasks "$2" --init-dir "$3" --out "$1" ${6:-}
PYTHONPATH="$ROOT" python -u -m robopilot.perception.ground_eval ground --model "$model" --tag "qwen$4_$5" --keys "$5" --out "$1"
