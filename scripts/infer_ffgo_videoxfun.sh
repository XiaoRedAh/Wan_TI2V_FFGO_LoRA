#!/bin/bash
# TI2V-5B 推理引擎 —— 调 infer_ti2v.py
set -euo pipefail

PLATFORM="${1:-h800}"
LORA_PATH="${2:-}"
INFER_CONFIG="${3:-}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
CONFIG_FILE="${ROOT_DIR}/configs/infer_ffgo.yaml"
TRAIN_CONFIG="${ROOT_DIR}/configs/train_ffgo.yaml"

read_yaml_value() {
  local key="$1"; local file="$2"
  if [ -z "$file" ] || [ ! -f "$file" ]; then return 1; fi
  grep -E "^[[:space:]]*${key}:" "$file" | head -n1 | sed -E "s/^[[:space:]]*${key}:[[:space:]]*//" | sed 's/^[[:space:]]*//;s/[[:space:]]*$//' || true
}

MODEL_DIR="${FFGO_MODEL_NAME:-$(read_yaml_value model_dir "$TRAIN_CONFIG")}"
CONFIG_PATH="${FFGO_CONFIG_PATH:-$(read_yaml_value config_path "$TRAIN_CONFIG")}"
FRAMES="${FFGO_FRAMES:-$(read_yaml_value frames "$TRAIN_CONFIG")}"
OUTPUT_DIR="${FFGO_OUTPUT_DIR:-$(read_yaml_value output_dir "$CONFIG_FILE")}"

[ -z "$LORA_PATH" ]   && LORA_PATH="$(read_yaml_value lora_path "$CONFIG_FILE")"
[ -z "$INFER_CONFIG" ] && INFER_CONFIG="$(read_yaml_value infer_config "$CONFIG_FILE")"

FRAMES="${FRAMES:-81}"
OUTPUT_DIR="${OUTPUT_DIR:-${ROOT_DIR}/outputs/inference_results}"

# 分辨率模式
RES_MODE="${RESOLUTION_MODE:-match_source}"
EVAL_JSON="${EVAL_JSON:-}"

echo "=== TI2V-5B Inference ==="
echo "Model:        ${MODEL_DIR}"
echo "LoRA:         ${LORA_PATH}"
echo "Infer config: ${INFER_CONFIG}"
echo "Output:       ${OUTPUT_DIR}"
echo "Res mode:     ${RES_MODE}"

mkdir -p "$OUTPUT_DIR"

python "${ROOT_DIR}/scripts/infer_ti2v.py" \
  --config_path "${CONFIG_PATH}" \
  --model_dir "${MODEL_DIR}" \
  --lora_path "${LORA_PATH}" \
  --infer_config "${INFER_CONFIG}" \
  --output_dir "${OUTPUT_DIR}" \
  --height 720 --width 1280 \
  --frames "${FRAMES}" \
  --seed 42 \
  --resolution_mode "${RES_MODE}" \
  --eval_json "${EVAL_JSON}"
