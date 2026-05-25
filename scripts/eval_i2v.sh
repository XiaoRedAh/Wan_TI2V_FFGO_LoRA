#!/bin/bash
# I2V-14B 评估 —— 遍历 batch 跑 FFGO 官方 LoRA 权重
set -euo pipefail

BATCH_ID="${1:-${BATCH_ID:-}}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
CONFIG_FILE="${ROOT_DIR}/configs/i2v_14b.yaml"

read_yaml_value() {
  local key="$1"; local file="$2"
  if [ -z "$file" ] || [ ! -f "$file" ]; then return 1; fi
  grep -E "^[[:space:]]*${key}:" "$file" | head -n1 | sed -E "s/^[[:space:]]*${key}:[[:space:]]*//" | sed 's/^[[:space:]]*//;s/[[:space:]]*$//' || true
}

BATCH_ID="${BATCH_ID:-$(read_yaml_value batch_id "$CONFIG_FILE")}"
BATCH_ID="${BATCH_ID:-0}"

LORA_LOW="${LORA_LOW:-$(read_yaml_value lora_low "$CONFIG_FILE")}"
LORA_HIGH="${LORA_HIGH:-$(read_yaml_value lora_high "$CONFIG_FILE")}"
OUTPUT_BASE="${OUTPUT_BASE:-$(read_yaml_value output_base "$CONFIG_FILE")}"
EVAL_PREPARED_DIR="${EVAL_PREPARED_DIR:-$(read_yaml_value eval_prepared_dir "$CONFIG_FILE")}"
EVAL_JSON="${EVAL_JSON:-$(read_yaml_value eval_json "$CONFIG_FILE")}"
RESOLUTION_MODE="${RESOLUTION_MODE:-$(read_yaml_value resolution_mode "$CONFIG_FILE")}"
RESOLUTION_MODE="${RESOLUTION_MODE:-match_source}"
EVAL_PREPARED_DIR="${EVAL_PREPARED_DIR:-/home/hxiaoap/pvtt_eval_ffgo_prepared/infer_configs}"

if [ -z "$LORA_LOW" ] || [ -z "$LORA_HIGH" ]; then
  echo "Missing lora_low or lora_high in configs/i2v_14b.yaml" >&2
  exit 1
fi

batch_file_for() {
  local id="$1"; local padded
  printf -v padded "%03d" "$id"
  [ -f "${EVAL_PREPARED_DIR}/batch_${padded}.json" ] && echo "${EVAL_PREPARED_DIR}/batch_${padded}.json" && return
  [ -f "${EVAL_PREPARED_DIR}/batch_${id}.json" ] && echo "${EVAL_PREPARED_DIR}/batch_${id}.json" && return
  echo ""
}

run_one_batch() {
  local id="$1"; local padded
  printf -v padded "%03d" "$id"
  local infer_config; infer_config="$(batch_file_for "$id")"
  if [ -z "$infer_config" ]; then
    echo "Missing batch config for ${id} under ${EVAL_PREPARED_DIR}" >&2
    return 1
  fi
  local out_dir="${OUTPUT_BASE}/batch_${padded}"
  mkdir -p "$out_dir"
  RESOLUTION_MODE="${RESOLUTION_MODE}" EVAL_JSON="${EVAL_JSON}" \
    bash "${ROOT_DIR}/scripts/infer_i2v.sh" "$LORA_LOW" "$LORA_HIGH" "$infer_config" "$out_dir"
}

echo "=== I2V-14B FFGO Evaluation ==="
echo "LoRA low:   ${LORA_LOW}"
echo "LoRA high:  ${LORA_HIGH}"
echo "Eval dir:   ${EVAL_PREPARED_DIR}"
echo "Output:     ${OUTPUT_BASE}"

if [ "$BATCH_ID" = "all" ]; then
  for f in "${EVAL_PREPARED_DIR}/batch_"*.json; do
    [ -e "$f" ] || continue
    fname="$(basename "$f")"
    id="${fname#batch_}"; id="${id%.json}"; id=$((10#$id))
    run_one_batch "$id"
  done
else
  run_one_batch "$BATCH_ID"
fi
