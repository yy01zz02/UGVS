#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
MODEL_DIR="${MODEL_DIR:-${SCRIPT_DIR}/model}"

download_model() {
    local model_id="$1"
    local target_dir="$2"
    echo "=== Downloading: ${model_id} ==="
    mkdir -p "${target_dir}"
    modelscope download "${model_id}" \
        --local_dir "${target_dir}"
}

download_model "qwen/Qwen2.5-VL-7B-Instruct" \
    "${MODEL_DIR}/Qwen2.5-VL-7B-Instruct"
download_model "qwen/Qwen3-VL-8B-Instruct" \
    "${MODEL_DIR}/Qwen3-VL-8B-Instruct"
download_model "qwen/Qwen3-VL-30B-A3B-Instruct" \
    "${MODEL_DIR}/Qwen3-VL-30B-A3B-Instruct"

echo "Done. Downloaded three base models to ${MODEL_DIR}"
