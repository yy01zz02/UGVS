#!/usr/bin/env bash

set -euo pipefail

export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
NUM_GPUS=8
MASTER_PORT=29500

PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MODEL_PATH="${MODEL_PATH:-${PROJECT_ROOT}/model/Qwen2.5-VL-7B-Instruct}"
DATA_PATH="${DATA_PATH:-${PROJECT_ROOT}/example_data/traces/example_traces.jsonl}"
DATA_ROOT="${DATA_ROOT:-${PROJECT_ROOT}/example_data}"
MAX_INSTANCES="${MAX_INSTANCES:-10}"
OUTPUT_DIR="${OUTPUT_DIR:-${PROJECT_ROOT}/output/ugvs-qwen25vl-7b-sft}"
LOG_DIR="${OUTPUT_DIR}/logs"
mkdir -p "${OUTPUT_DIR}" "${LOG_DIR}"
if [[ ! -f "${DATA_PATH}" ]]; then
    echo "Training JSONL not found: ${DATA_PATH}" >&2
    exit 1
fi

MAX_LENGTH=8192
PER_DEVICE_BATCH=4
GRADIENT_ACCUMULATION=4
NUM_EPOCHS=3
LEARNING_RATE=2e-5
WARMUP_RATIO=0.03
WEIGHT_DECAY=0.01
SAVE_STEPS=500
LOGGING_STEPS=10

DEEPSPEED_CONFIG="${OUTPUT_DIR}/ds_zero2.json"
cat > "${DEEPSPEED_CONFIG}" << 'EOF'
{
  "train_batch_size": "auto",
  "train_micro_batch_size_per_gpu": "auto",
  "gradient_accumulation_steps": "auto",
  "bf16": {"enabled": true},
  "zero_optimization": {
    "stage": 2,
    "offload_optimizer": {"device": "none"},
    "offload_param": {"device": "none"},
    "allgather_partitions": true,
    "allgather_bucket_size": 5e8,
    "overlap_comm": true,
    "reduce_scatter": true,
    "reduce_bucket_size": 5e8,
    "contiguous_gradients": true,
    "round_robin_gradients": true
  },
  "gradient_clipping": 1.0,
  "steps_per_print": 10,
  "wall_clock_breakdown": false
}
EOF

echo "=============================================="
echo " DeepSpeed SFT — Qwen2.5-VL-7B → ugvs-qwen25vl-7b-sft"
echo " GPUs:          ${NUM_GPUS} × H20 96GB"
echo " Effective BS:  $((PER_DEVICE_BATCH * GRADIENT_ACCUMULATION * NUM_GPUS))"
echo " Max length:    ${MAX_LENGTH}"
echo " DeepSpeed:     ZeRO-2 (${DEEPSPEED_CONFIG})"
echo " Model:         ${MODEL_PATH}"
echo " Data:          ${DATA_PATH}"
echo " Output:        ${OUTPUT_DIR}"
echo "=============================================="

deepspeed \
    --num_gpus="${NUM_GPUS}" \
    --master_port="${MASTER_PORT}" \
    "${PROJECT_ROOT}/ugvs/scripts/train_sft.py" \
    --deepspeed "${DEEPSPEED_CONFIG}" \
    --data_path "${DATA_PATH}" \
    --data_root "${DATA_ROOT}" \
    --max_instances "${MAX_INSTANCES}" \
    --model_path "${MODEL_PATH}" \
    --output_dir "${OUTPUT_DIR}" \
    --max_length "${MAX_LENGTH}" \
    --batch_size "${PER_DEVICE_BATCH}" \
    --gradient_accumulation_steps "${GRADIENT_ACCUMULATION}" \
    --num_epochs "${NUM_EPOCHS}" \
    --learning_rate "${LEARNING_RATE}" \
    --warmup_ratio "${WARMUP_RATIO}" \
    --weight_decay "${WEIGHT_DECAY}" \
    --save_steps "${SAVE_STEPS}" \
    --logging_steps "${LOGGING_STEPS}" \
    --seed 42 \
    2>&1 | tee "${LOG_DIR}/train_$(date +%Y%m%d_%H%M%S).log"

echo "Training complete → ${OUTPUT_DIR}"
