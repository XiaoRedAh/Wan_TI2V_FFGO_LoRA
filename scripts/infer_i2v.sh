#!/bin/bash
# I2V-14B 推理引擎 —— 调 infer_i2v_batch.py 跑一个 batch JSON
set -euo pipefail

LORA_LOW="${1:?Usage: $0 <lora_low> <lora_high> <infer_config_json> <output_dir>}"
LORA_HIGH="${2:?}"
INFER_CONFIG="${3:?}"
OUTPUT_DIR="${4:?}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
CONFIG_FILE="${ROOT_DIR}/configs/i2v_14b.yaml"

read_yaml_value() {
  local key="$1"; local file="$2"
  if [ -z "$file" ] || [ ! -f "$file" ]; then return 1; fi
  grep -E "^[[:space:]]*${key}:" "$file" | head -n1 | sed -E "s/^[[:space:]]*${key}:[[:space:]]*//" | sed 's/^[[:space:]]*//;s/[[:space:]]*$//' || true
}

MODEL_DIR="$(read_yaml_value model_dir "$CONFIG_FILE")"
CONFIG_PATH="$(read_yaml_value config_path "$CONFIG_FILE")"
RESOLUTION="$(read_yaml_value resolution "$CONFIG_FILE")"
FRAMES="$(read_yaml_value frames "$CONFIG_FILE")"
RES_MODE="${RESOLUTION_MODE:-match_source}"
EVAL_JSON="${EVAL_JSON:-}"

RESOLUTION="${RESOLUTION:-1280x720}"
FRAMES="${FRAMES:-81}"

echo "=== I2V-14B Inference ==="
echo "LoRA low:   ${LORA_LOW}"
echo "LoRA high:  ${LORA_HIGH}"
echo "Res mode:   ${RES_MODE}"
echo "Output:     ${OUTPUT_DIR}"

mkdir -p "${OUTPUT_DIR}"

MAX_SAMPLES="${MAX_SAMPLES:-4}"

python "${ROOT_DIR}/scripts/infer_i2v_batch.py" \
  --config_path "${CONFIG_PATH}" \
  --model_dir "${MODEL_DIR}" \
  --lora_low "${LORA_LOW}" \
  --lora_high "${LORA_HIGH}" \
  --infer_config "${INFER_CONFIG}" \
  --output_dir "${OUTPUT_DIR}" \
  --resolution "${RESOLUTION}" \
  --frames "${FRAMES}" \
  --resolution_mode "${RES_MODE}" \
  --eval_json "${EVAL_JSON}" \
  --max_samples "${MAX_SAMPLES}"
