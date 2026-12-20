#!/bin/bash
#SBATCH --job-name=rp-replay-smoke
#SBATCH --partition=interactive
#SBATCH --cpus-per-task=8
#SBATCH --mem=26G
#SBATCH --time=00:10:00
#SBATCH --output=logs/%x-%j.out
source /etc/profile
set -e
source env.sh
set -uo pipefail
export PYTHONPATH="$ROOT:$PYTHONPATH"
cd "$ROOT"
root=${1:-results/last_r1_v3/check}
.sim/bin/python -m robopilot.analysis.compare_strategies "$root"/{monitor,fixed,hybrid} --md "$root/table.md"
status=0
for mode in monitor fixed hybrid; do
    .sim/bin/python -m robopilot.analysis.replay_check "$root/$mode" --workers 6 --strict-pose --blas-core Zen || status=1
done
exit "$status"
