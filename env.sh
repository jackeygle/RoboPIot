# Source from bash on Triton
module load scicomp-llm-env/2026.2 || return 1
export ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export LD_LIBRARY_PATH="$(dirname "$(dirname "$(command -v python)")")/lib:${LD_LIBRARY_PATH:-}"
export PIP_CACHE_DIR="$ROOT/.cache/pip" XDG_CACHE_HOME="$ROOT/.cache"
export HF_HOME="$ROOT/.cache/hf" MPLCONFIGDIR="$ROOT/.cache/mpl" NUMBA_CACHE_DIR="$ROOT/.cache/numba"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$ROOT/vendor/LIBERO:${PYTHONPATH:-}"
export LIBERO_CONFIG_PATH="$ROOT/.cache/libero"
export HUB=/scratch/shareddata/dldata/huggingface-hub-cache/hub
mkdir -p "$LIBERO_CONFIG_PATH" "$ROOT/.cache/datasets"
