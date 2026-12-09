#!/usr/bin/env bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MODEL_PATH="${MODEL_PATH:-${PROJECT_ROOT}/model/Qwen3-VL-8B-Instruct}"
vllm serve "${MODEL_PATH}" \
    --host 0.0.0.0 \
    --port 8001 \
    --served-model-name qwen3vl-8b-base \
    --tensor-parallel-size 1 \
    --max-model-len 32768 \
    --gpu-memory-utilization 0.92 \
    --max-num-seqs 64 \
    --trust-remote-code \
    --dtype bfloat16
