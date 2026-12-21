#!/usr/bin/env bash

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT_DIR}/KDFlow"

MODEL="${MODEL:-Qwen/Qwen2.5-VL-7B-Instruct}"
DATASET="${DATASET:-hiyouga/geometry3k}"
TRAIN_SPLIT="${TRAIN_SPLIT:-train}"
NUM_GPUS="${NUM_GPUS:-8}"
MICRO_BATCH_SIZE="${MICRO_BATCH_SIZE:-1}"
OUTPUT_DIR="${OUTPUT_DIR:-${ROOT_DIR}/outputs/nopd_qwen2_5_vl_7b}"

python -m kdflow.cli.train_kd_on_policy \
    --num_nodes 1 \
    --num_gpus_per_node "${NUM_GPUS}" \
    --backend fsdp2 \
    --bf16 True \
    --attn_implementation flash_attention_2 \
    --gradient_checkpointing True \
    --enable_sleep True \
    --train_batch_size 32 \
    --micro_train_batch_size "${MICRO_BATCH_SIZE}" \
    --max_train_steps 100 \
    --num_epochs 2 \
    --learning_rate 1e-6 \
    --lr_scheduler constant \
    --lr_warmup_ratio 0.0 \
    --max_norm 1.0 \
    --seed 42 \
    --student_name_or_path "${MODEL}" \
    --teacher_name_or_path "${MODEL}" \
    --kd_algorithm nopd \
    --kd_loss_fn rkl \
    --kd_ratio 1.0 \
    --kd_temperature 1.0 \
    --teacher_tp_size "${NUM_GPUS}" \
    --teacher_pp_size 1 \
    --teacher_ep_size 1 \
    --teacher_update_freq 1 \
    --use_ema_teacher False \
    --teacher_mem_fraction_static 0.4 \
    --rollout_num_engines "${NUM_GPUS}" \
    --rollout_tp_size 1 \
    --rollout_mem_fraction_static 0.6 \
    --rollout_batch_size 32 \
    --n_samples_per_prompt 1 \
    --temperature 1.0 \
    --top_p 0.95 \
    --generate_max_len 2048 \
    --train_dataset_path "${DATASET}" \
    --train_split "${TRAIN_SPLIT}" \
    --input_key problem \
    --image_key images \
    --apply_chat_template True \
    --max_len 4096 \
    --prompt_max_len 2048 \
    --packing_samples False \
    --save_path "${OUTPUT_DIR}" \
    --save_steps -1 \
    --logging_steps 1 \
    --use_wandb False
