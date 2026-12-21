#!/usr/bin/env bash
source "$(dirname "$0")/calvin_paths.sh" || exit 1
set -x
export WANDB_MODE=offline
export WANDB_DIR=./wandb

torchrun --nproc-per-node="$workers" --nnodes 1 --node_rank 0 \
    --master_addr="localhost" --master_port="20223" \
    \
    pre_train_vla_action.py \
    --per_device_train_batch_size "$batch" \
    --gradient_accumulation_steps "$GRAD_ACCUM" \
    --learning_rate 2e-5 \
    --warmup_ratio 0.03 \
    \
    --deepspeed ./scripts/zero3.json \
    --model_name_or_path "${INITIAL_MODEL:-./qwen2-7b}" \
    --output_dir "$stage_root/pretrain" \
    --vision_tower "${VISION_TOWER:-./siglip-so400m-patch14-384}" \
    --version qwen_2 \
    --mm_pixel_decoder "${VAE_PATH:-./pretrained_vae}" \
    --reconstruct_image_num 1 \
    --data_path "$calvin_dir/training_r5.json" \
    "$data_root/pretrain/bridge_pretrain.json"\
    "$data_root/pretrain/libero_pretrain.json"\
    --data_proportions 1   0.0625 1\
    --image_folder "$calvin_dir/vla_processed_r5" \
    --target_image_folder "$calvin_dir/vla_processed_r5" \
    --action_stat ./statistics.yaml\
    --mm_projector_type mlp2x_gelu \
    --mm_inv_projector_type denoiser_vit3x \
    --mm_vision_select_layer -2 \
    --mm_use_im_start_end False \
    --mm_use_im_patch_token False \
    --image_aspect_ratio pad \
    --group_by_modality_length True \
    --bf16 True \
    --num_train_epochs 2 \
    --per_device_eval_batch_size 1 \
    --evaluation_strategy "no" \
    --save_strategy "epoch" \
    --save_steps 1 \
    --save_total_limit 10 \
    --weight_decay 0. \
    --lr_scheduler_type "cosine" \
    --logging_steps 1 \
    --tf32 True \
    --model_max_length 32768 \
    --gradient_checkpointing True \
    --dataloader_num_workers 8 \
    --reconstruct_image False \
    --lazy_preprocess True
