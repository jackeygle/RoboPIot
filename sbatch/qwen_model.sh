# Source after env.sh in a GPU job. Keep the 8B baseline explicit.
export HF_HUB_OFFLINE=1
case "${QWEN_SIZE:-27b}" in
  27b) model="$HUB/models--Qwen--Qwen3.8-27B/snapshots/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0" ;;
  8b) model="$HUB/models--Qwen--Qwen3-VL-8B-Instruct/snapshots/0c351dd01ed87e9c1b53cbc748cba10e6187ff3b" ;;
  *) echo "Use QWEN_SIZE=27b or QWEN_SIZE=8b" >&2; return 2 ;;
esac
test -r "$model/config.json" || { echo "Model missing: $model" >&2; return 1; }
gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
if [[ "$gpu" == *V100* ]]; then
    module swap scicomp-llm-env/2026.2 scicomp-llm-env/2026.1
    export LD_LIBRARY_PATH="$(dirname "$(dirname "$(command -v python)")")/lib:$LD_LIBRARY_PATH"
fi
echo "Model $model"
nvidia-smi --query-gpu=name,memory.total --format=csv
# Stage the pinned shards on job-local storage for distributed weight loading.
if [[ "${QWEN_SIZE:-27b}" == 27b && -n "${TMPDIR:-}" ]]; then
    staged="$TMPDIR/models--Qwen--Qwen3.8-27B/snapshots/${model##*/}"
    mkdir -p "$staged"
    find -L "$model" -maxdepth 1 -type f -print0 | xargs -0 -P 4 -n 1 cp -L -t "$staged"
    export QWEN_SNAPSHOT="$model"
    model="$staged"
    echo "Staged weight files on local storage"
fi
