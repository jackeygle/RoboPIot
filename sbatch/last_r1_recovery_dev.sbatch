#!/bin/bash
#SBATCH --job-name=lastr1-recdev
#SBATCH --partition=gpu-debug
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
# Recovery strategies on the development tasks (1,2,3 x states 0-9) under the two frozen perturbations.
source /etc/profile
set -e
source env.sh
set -uo pipefail
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$ROOT:$ROOT/vendor_dl/LaST-R1:$PYTHONPATH"
cd "$ROOT"
PY=.lastr1/bin/python
P='[{"kind":"grasp_offset","offset_cm":6.0,"steps":12},{"kind":"slip_force","force_n":15.0,"steps":10}]'
common="--tasks 1,2,3 --trials 0-9 --parallel 16 --perturb $P"
$PY -u -m robopilot.eval_vla $common --strategy monitor --out results/last_r1_v3/recdev_monitor
$PY -u -m robopilot.eval_vla $common --strategy fixed --fixed-sequence return_home,return_home --out results/last_r1_v3/recdev_fixed_home
$PY -u -m robopilot.eval_vla $common --strategy fixed --fixed-sequence lift_open,lift_open --out results/last_r1_v3/recdev_fixed_lift
