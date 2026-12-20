#!/bin/bash
#SBATCH --job-name=lastr1-gen
#SBATCH --partition=gpu-debug
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
# Held-out generalization: target object shifted inside (r2.5) / beyond (r5) its declared BDDL region.
# Resumable: queue several copies with afterany.
source /etc/profile
set -e
source env.sh
set -uo pipefail
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$ROOT:$ROOT/vendor_dl/LaST-R1:$PYTHONPATH"
cd "$ROOT"
PY=.lastr1/bin/python
RL=models/last_r1/LaST-R1-RL/last-r1-rl-libero_object
SFT=models/last_r1/LaST-R1-Warmup/last-r1-warmup-libero_object-oneshot
for r in 2.5 5; do
  $PY -u -m robopilot.eval_vla --checkpoint $RL --out results/last_r1_v3/gen_rl_r$r --init-dir configs/region_inits/r$r --tasks 0,7,8 --trials 0-49
done
$PY -u -m robopilot.eval_vla --checkpoint $SFT --out results/last_r1_v3/gen_sft_official --tasks 0,7,8 --trials 0-49
for r in 2.5 5; do
  $PY -u -m robopilot.eval_vla --checkpoint $SFT --out results/last_r1_v3/gen_sft_r$r --init-dir configs/region_inits/r$r --tasks 0,7,8 --trials 0-49
done
