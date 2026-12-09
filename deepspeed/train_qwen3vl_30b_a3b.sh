#!/usr/bin/env bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
NUM_GPUS=8
MASTER_PORT=29502
PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MODEL_PATH="${MODEL_PATH:-${PROJECT_ROOT}/model/Qwen3-VL-30B-A3B-Instruct}"
DATA_PATH="${DATA_PATH:-${PROJECT_ROOT}/example_data/traces/example_traces.jsonl}"
DATA_ROOT="${DATA_ROOT:-${PROJECT_ROOT}/example_data}"
MAX_INSTANCES="${MAX_INSTANCES:-10}"
OUTPUT_DIR="${OUTPUT_DIR:-${PROJECT_ROOT}/output/ugvs-qwen3vl-30b-a3b-sft}"
LOG_DIR="${OUTPUT_DIR}/logs"
mkdir -p "${OUTPUT_DIR}" "${LOG_DIR}"
if [[ ! -f "${DATA_PATH}" ]]; then
    echo "Training JSONL not found: ${DATA_PATH}" >&2
    exit 1
fi
MAX_LENGTH=4096
PER_DEVICE_BATCH=1
GRADIENT_ACCUMULATION=4
NUM_EPOCHS=3
LEARNING_RATE=1e-5
WARMUP_RATIO=0.05
WEIGHT_DECAY=0.01
SAVE_STEPS=500
LOGGING_STEPS=10
DEEPSPEED_CONFIG="${OUTPUT_DIR}/ds_zero3.json"
cat > "${DEEPSPEED_CONFIG}" << 'EOF'
{
  "train_batch_size": "auto",
  "train_micro_batch_size_per_gpu": "auto",
  "gradient_accumulation_steps": "auto",
  "bf16": {"enabled": true},
  "zero_optimization": {
    "stage": 3,
    "offload_optimizer": {"device": "none"},
    "offload_param": {"device": "none"},
    "overlap_comm": true,
    "contiguous_gradients": true,
    "sub_group_size": 1e9,
    "reduce_bucket_size": 5e8,
    "stage3_prefetch_bucket_size": 5e8,
    "stage3_param_persistence_threshold": 1e6,
    "stage3_max_live_parameters": 1e9,
    "stage3_max_reuse_distance": 1e9,
    "stage3_gather_16bit_weights_on_model_save": true
  },
  "gradient_clipping": 1.0,
  "steps_per_print": 10,
  "wall_clock_breakdown": false,
  "activation_checkpointing": {
    "partition_activations": true,
    "cpu_checkpointing": false,
    "number_checkpoints": 4,
    "synchronize_checkpoint_boundary": false,
    "profile": false
  }
}
EOF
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
