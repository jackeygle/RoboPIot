#!/bin/bash
#SBATCH --job-name=rp-check
#SBATCH --partition=gpu-debug
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=110G
#SBATCH --tmp=64G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
source /etc/profile
set -e
source env.sh
export QWEN_SIZE=27b
source sbatch/qwen_model.sh
set -uo pipefail
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false QWEN_MODEL="$model" QWEN_PYTHON=python
export PYTHONPATH="$ROOT:$ROOT/vendor_dl/LaST-R1:$PYTHONPATH"
cd "$ROOT"
P='[{"kind":"grasp_offset","offset_cm":6.0,"steps":12},{"kind":"slip_force","force_n":15.0,"steps":10}]'
root=${1:-results/last_r1_v3/check}
# STRICT_PAIRS=1 keeps the policy batch fixed at one and checks every paired action.
parallel=8
checks=()
if [[ ${STRICT_PAIRS:-0} == 1 ]]; then
    parallel=1
    root=${1:-results/last_r1_v3/check_single}
    checks+=(--strict-pairs)
fi
for mode in hybrid monitor fixed; do
    .lastr1/bin/python -u -m robopilot.eval_vla --tasks 1,2 --trials 0,3,4,5 --parallel "$parallel" --perturb "$P" --strategy "$mode" --out "$root/$mode"
done
.lastr1/bin/python -m robopilot.analysis.compare_strategies "$root"/{monitor,fixed,hybrid} --md "$root/table.md" "${checks[@]}"
