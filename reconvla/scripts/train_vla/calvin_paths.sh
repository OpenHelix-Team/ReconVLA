set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
split=${CALVIN_SPLIT:-ABC_D}
case "$split" in
    ABC_D|ABCD_D) ;;
    *) echo "CALVIN_SPLIT must be ABC_D or ABCD_D" >&2; exit 2 ;;
esac
data_root=${DATA_ROOT:-/dataset}
calvin_dir="$data_root/task_$split"
stage_root="${CHECKPOINT_ROOT:-./checkpoints}/$split"

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
IFS=',' read -ra devices <<< "$CUDA_VISIBLE_DEVICES"
workers=${#devices[@]}
batch=${BATCH_PER_GPU:-8}
if [[ ! "$batch" =~ ^[1-9][0-9]*$ || ! "${GRAD_ACCUM:-1}" =~ ^[1-9][0-9]*$ ]] || (( workers < 1 )); then
    echo "Expected a GPU list and positive batch and accumulation sizes" >&2
    exit 2
fi
if [[ -z "${GRAD_ACCUM:-}" ]]; then
    if (( 512 % (workers * batch) )); then
        echo "Set GRAD_ACCUM for this batch size and GPU count" >&2
        exit 2
    fi
    GRAD_ACCUM=$((512 / (workers * batch)))
fi
