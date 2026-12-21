#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
read -ra ports <<< "${RECON_PORTS:-9097}"
IFS=',' read -ra gpus <<< "${CUDA_VISIBLE_DEVICES:-0,1}"
if (( ${#ports[@]} > ${#gpus[@]} )); then
    echo "Assign one visible GPU per server port" >&2
    exit 1
fi
pids=()
trap 'for pid in "${pids[@]}"; do kill "$pid" 2>/dev/null || true; done' EXIT
trap 'exit 130' INT TERM
for idx in "${!ports[@]}"; do
    CUDA_VISIBLE_DEVICES="${gpus[$idx]}" python ./serve/flask_server.py \
        --model-path "${MODEL_PATH:-${CHECKPOINT_ROOT:-./checkpoints}/${CALVIN_SPLIT:-ABC_D}/finetune}" \
        --action_stat ./statistics.yaml --port "${ports[$idx]}" --double_instruction True &
    pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
