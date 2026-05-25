#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
CONFIG_FILE="${ROOT_DIR}/configs/infer_ffgo.yaml"

read_yaml_value() {
  local key="$1"
  local file="$2"
  if [ -z "$file" ] || [ ! -f "$file" ]; then return 1; fi
  # 读 YAML 值，去掉首尾空白
  grep -E "^[[:space:]]*${key}:" "$file" | head -n1 | sed -E "s/^[[:space:]]*${key}:[[:space:]]*//" | sed 's/^[[:space:]]*//;s/[[:space:]]*$//' || true
}

LORA_BASE="${LORA_BASE:-$(read_yaml_value compare_lora_base "$CONFIG_FILE")}"
OUTPUT_BASE="${OUTPUT_BASE:-$(read_yaml_value compare_output_base "$CONFIG_FILE")}"
EVAL_COMPARE_CONFIG="${EVAL_COMPARE_CONFIG:-$(read_yaml_value compare_eval_config "$CONFIG_FILE")}"
COMPARE_PLATFORM="${COMPARE_PLATFORM:-$(read_yaml_value compare_platform "$CONFIG_FILE")}"

OUTPUT_BASE="${OUTPUT_BASE:-${ROOT_DIR}/inference_compare}"
EVAL_COMPARE_CONFIG="${EVAL_COMPARE_CONFIG:-$(read_yaml_value infer_config "$CONFIG_FILE")}"
COMPARE_PLATFORM="${COMPARE_PLATFORM:-$(read_yaml_value platform "$CONFIG_FILE")}"
RESOLUTION_MODE="${RESOLUTION_MODE:-$(read_yaml_value resolution_mode "$CONFIG_FILE")}"
RESOLUTION_MODE="${RESOLUTION_MODE:-match_source}"
EVAL_JSON="${EVAL_JSON:-$(read_yaml_value eval_json "$CONFIG_FILE")}"

CHECKPOINTS_RAW="${CHECKPOINTS_RAW:-$(read_yaml_value compare_checkpoints "$CONFIG_FILE")}"
CHECKPOINTS=()
if [ -n "$CHECKPOINTS_RAW" ]; then
  # 去掉 [ ] 和空格，然后按逗号分割
  CHECKPOINTS_RAW="$(echo "$CHECKPOINTS_RAW" | sed 's/^\[//;s/\]$//;s/,/ /g')"
  for ckpt in $CHECKPOINTS_RAW; do
    ckpt="$(echo "$ckpt" | sed 's/[^0-9]//g')"
    [ -n "$ckpt" ] && CHECKPOINTS+=("$ckpt")
  done
fi
if [ ${#CHECKPOINTS[@]} -eq 0 ]; then
  CHECKPOINTS=(650 700 800)
fi

if [ -z "$LORA_BASE" ]; then
  echo "Missing compare_lora_base. Set it in configs/infer_ffgo.yaml or LORA_BASE env var." >&2
  exit 1
fi
if [ -z "$EVAL_COMPARE_CONFIG" ]; then
  echo "Missing infer_config. Set it in configs/infer_ffgo.yaml or EVAL_COMPARE_CONFIG env var." >&2
  exit 1
fi
if [ -z "$COMPARE_PLATFORM" ]; then
  echo "Missing compare_platform. Set it in configs/infer_ffgo.yaml or COMPARE_PLATFORM env var." >&2
  exit 1
fi
if [ ! -f "$EVAL_COMPARE_CONFIG" ]; then
  if [ -f "${ROOT_DIR}/eval_compare_2samples.json" ]; then
    EVAL_COMPARE_CONFIG="${ROOT_DIR}/eval_compare_2samples.json"
  else
    echo "Missing eval compare config: ${EVAL_COMPARE_CONFIG}" >&2
    exit 1
  fi
fi

mkdir -p "$OUTPUT_BASE"

echo "=== Checkpoint Compare ==="
echo "LoRA base:     ${LORA_BASE}"
echo "Output base:   ${OUTPUT_BASE}"
echo "Eval config:   ${EVAL_COMPARE_CONFIG}"
echo "Checkpoints:   ${CHECKPOINTS[@]}"

for CKPT in "${CHECKPOINTS[@]}"; do
  LORA_CKPT="${LORA_BASE}/checkpoint-${CKPT}.safetensors"
  if [ ! -f "$LORA_CKPT" ]; then
    echo "Skip missing LoRA: ${LORA_CKPT}" >&2
    continue
  fi
  OUT_DIR="${OUTPUT_BASE}/step_${CKPT}"
  echo "=== Compare checkpoint ${CKPT} ==="
  RESOLUTION_MODE="${RESOLUTION_MODE}" EVAL_JSON="${EVAL_JSON}" \
    FFGO_OUTPUT_DIR="$OUT_DIR" bash "${ROOT_DIR}/scripts/infer_ffgo_videoxfun.sh" "$COMPARE_PLATFORM" "$LORA_CKPT" "$EVAL_COMPARE_CONFIG"
  echo "Done: ${OUT_DIR}"
  echo ""
done
