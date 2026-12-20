#!/bin/bash
#SBATCH --job-name=ground-dv
#SBATCH --partition=gpu-debug
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=120G
#SBATCH --tmp=64G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
# Detect-then-verify grounding (offline). Usage: sbatch sbatch/ground_dv.sbatch <out dir> <tasks> <init dir> <8b|27b>
source /etc/profile
set -e
source env.sh
QWEN_SIZE=$4 source sbatch/qwen_model.sh
set -uo pipefail
export HF_HUB_OFFLINE=1
cd "$ROOT"
[ -f "$1/scenes.jsonl" ] || PYTHONPATH="$ROOT:$PYTHONPATH" .lastr1_v100/bin/python -u -m robopilot.perception.ground_eval \
    render --tasks "$2" --init-dir "$3" --out "$1" --crop --hires 2048
PYTHONPATH="$ROOT" python -u -m robopilot.perception.ground_eval ground_dv --model "$model" --tag "qwen$4_dv" --out "$1"
