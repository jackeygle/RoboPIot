#!/bin/bash
#SBATCH --job-name=lastr1-week1
#SBATCH --partition=gpu-debug
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
# Week-1 chain step. Every step resumes: finished episodes are skipped, so the
# same script can be queued several times with afterany dependencies.
source /etc/profile
set -e
source env.sh
set -uo pipefail
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$ROOT:$ROOT/vendor_dl/LaST-R1:$PYTHONPATH"
cd "$ROOT"
nvidia-smi --query-gpu=name,memory.total --format=csv
PY=.lastr1/bin/python
# 1) Reproduction on the formal tasks: soup 0, milk 7, pudding 8 x 50 official initial states
$PY -u -m robopilot.eval_vla --out results/last_r1_v3/repro_object --tasks 0,7,8 --trials 0-49 --parallel 16
# 2) Perturbation pilot on development tasks 1,2,3 (cream cheese, salad dressing, bbq sauce), states 0-9
$PY -u -m robopilot.eval_vla --out results/last_r1_v3/pilot_dev --tasks 1,2,3 --trials 0-9 --parallel 16 --perturb '[
 {"kind":"none"},
 {"kind":"grasp_offset","offset_cm":4.0,"steps":6},
 {"kind":"grasp_offset","offset_cm":8.0,"steps":6},
 {"kind":"grasp_offset","offset_cm":12.0,"steps":6},
 {"kind":"slip_force","force_n":5.0,"steps":10},
 {"kind":"slip_force","force_n":15.0,"steps":10},
 {"kind":"slip_force","force_n":30.0,"steps":10},
 {"kind":"slip_friction","scale":0.05,"steps":10}]'
# 3) Tables (privileged object poses used for scoring only)
$PY -m robopilot.analysis.episode_metrics results/last_r1_v3/repro_object --md results/last_r1_v3/repro_object/metrics.md --jsonl results/last_r1_v3/repro_object/metrics.jsonl
$PY -m robopilot.analysis.episode_metrics results/last_r1_v3/pilot_dev --md results/last_r1_v3/pilot_dev/metrics.md --jsonl results/last_r1_v3/pilot_dev/metrics.jsonl
