#!/usr/bin/env bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MODEL_PATH="${MODEL_PATH:-${PROJECT_ROOT}/model/Qwen3-VL-30B-A3B-Instruct}"
vllm serve "${MODEL_PATH}" \
    --host 0.0.0.0 \
    --port 8002 \
    --served-model-name qwen3vl-30b-a3b-base \
    --tensor-parallel-size 2 \
    --max-model-len 16384 \
    --gpu-memory-utilization 0.90 \
    --max-num-seqs 32 \
    --trust-remote-code \
    --dtype bfloat16
