#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export EGL_VISIBLE_DEVICES=${EGL_VISIBLE_DEVICES:-0}
root=${CALVIN_ROOT:-"$PWD/../reconvla/calvin"}
export PYTHONPATH="$root:$root/calvin_models:$root/calvin_env:$root/calvin_env/tacto:${PYTHONPATH:-}"
read -ra ports <<< "${RECON_PORTS:-9097}"
questions=${QUESTION_FILE:-./question.json}
start=${SEQUENCE_START:-0}
count=${NUM_SEQUENCES:-500}
log_root=${EVAL_LOG_DIR:-./log}
mkdir -p "$log_root"
run=$(mktemp -d "$log_root/run.XXXXXXXX")
echo "Evaluation directory: $run"
pids=()
trap 'for pid in "${pids[@]}"; do kill "$pid" 2>/dev/null || true; done; exit 130' INT TERM
for idx in "${!ports[@]}"; do
    python ./evaluate_policy_multiserver.py \
        --dataset_path "${DATASET_PATH:-/data/task_${CALVIN_SPLIT:-ABC_D}}" \
        --question_file "$questions" --sequence_start "$start" --num_sequences "$count" \
        --max_env_steps "${MAX_ENV_STEPS:-360}" --eval_log_dir "$run" \
        --num_chunks "${#ports[@]}" --chunk_idx "$idx" --port "${ports[$idx]}" \
        --save_dir "$run/video_$idx" --save_name result --custom_model &
    pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
if (( failed )); then echo "Worker failed, skipping summary" >&2; exit 1; fi
python ./calvin_metrics.py "$run" "$questions" --start "$start" --count "$count"
