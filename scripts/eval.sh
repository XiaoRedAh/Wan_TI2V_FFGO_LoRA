#!/bin/bash
set -euo pipefail

# 优先级: 命令行参数 > 环境变量 > 配置文件
BATCH_ID="${1:-${BATCH_ID:-}}"
LORA_PATH="${2:-${LORA_PATH:-}}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
CONFIG_FILE="${ROOT_DIR}/configs/eval_ffgo.yaml"

read_yaml_value() {
  local key="$1"
  local file="$2"
  if [ -z "$file" ] || [ ! -f "$file" ]; then return 1; fi
  grep -E "^[[:space:]]*${key}:" "$file" | head -n1 | sed -E "s/^[[:space:]]*${key}:[[:space:]]*//" | sed 's/^[[:space:]]*//;s/[[:space:]]*$//' || true
}

PLATFORM="${FFGO_PLATFORM:-$(read_yaml_value platform "$CONFIG_FILE")}"
OUTPUT_BASE="${FFGO_OUTPUT_BASE:-$(read_yaml_value output_base "$CONFIG_FILE")}"
EVAL_LORA_BASE="${FFGO_EVAL_LORA_BASE:-$(read_yaml_value eval_lora_base "$CONFIG_FILE")}"
EVAL_LORA_STEPS_RAW="$(read_yaml_value eval_lora_steps "$CONFIG_FILE")"
EVAL_PREPARED_DIR="${FFGO_EVAL_PREPARED_DIR:-$(read_yaml_value eval_prepared_dir "$CONFIG_FILE")}"
EVAL_JSON="${EVAL_JSON:-$(read_yaml_value eval_json "$CONFIG_FILE")}"
RESOLUTION_MODE="${RESOLUTION_MODE:-$(read_yaml_value resolution_mode "$CONFIG_FILE")}"
RESOLUTION_MODE="${RESOLUTION_MODE:-match_source}"

# 命令行参数优先，否则从配置文件读取
BATCH_ID="${BATCH_ID:-$(read_yaml_value batch_id "$CONFIG_FILE")}"
BATCH_ID="${BATCH_ID:-0}"

PLATFORM="${PLATFORM:-h800}"
OUTPUT_BASE="${OUTPUT_BASE:-${ROOT_DIR}/outputs/eval_results}"
EVAL_PREPARED_DIR="${EVAL_PREPARED_DIR:-/home/hxiaoap/pvtt_eval_ffgo_prepared/infer_configs}"
if [ ! -d "$EVAL_PREPARED_DIR" ]; then
  EVAL_PREPARED_DIR="${ROOT_DIR}/data/prepared/eval"
fi

parse_list() {
  local raw="$1"
  raw="$(echo "$raw" | sed 's/^\[//;s/\]$//;s/,/ /g')"
  for item in $raw; do
    item="$(echo "$item" | sed 's/[^0-9]//g')"
    [ -n "$item" ] && echo "$item"
  done
}

LORA_LIST=()
if [ -n "$LORA_PATH" ]; then
  LORA_LIST=("$LORA_PATH")
elif [ -n "$EVAL_LORA_BASE" ] && [ -n "$EVAL_LORA_STEPS_RAW" ]; then
  while IFS= read -r step; do
    step="$(echo "$step" | sed 's/[^0-9]//g')"
    [ -n "$step" ] && LORA_LIST+=("${EVAL_LORA_BASE}/checkpoint-${step}.safetensors")
  done < <(parse_list "$EVAL_LORA_STEPS_RAW")
fi

if [ ${#LORA_LIST[@]} -eq 0 ]; then
  echo "Missing LoRA path(s). Provide arg or set configs/eval_ffgo.yaml:eval_lora_base + eval_lora_steps" >&2
  exit 1
fi

batch_file_for() {
  local id="$1"
  local padded
  printf -v padded "%03d" "$id"
  if [ -f "${EVAL_PREPARED_DIR}/batch_${padded}.json" ]; then
    echo "${EVAL_PREPARED_DIR}/batch_${padded}.json"
    return
  fi
  if [ -f "${EVAL_PREPARED_DIR}/batch_${id}.json" ]; then
    echo "${EVAL_PREPARED_DIR}/batch_${id}.json"
    return
  fi
  echo ""
}

run_one_batch() {
  local id="$1"
  local lora_path="$2"
  local infer_config
  local padded
  printf -v padded "%03d" "$id"
  infer_config="$(batch_file_for "$id")"
  if [ -z "$infer_config" ]; then
    echo "Missing batch config for ${id} under ${EVAL_PREPARED_DIR}" >&2
    return 1
  fi
  local ckpt
  ckpt="$(basename "$lora_path")"
  ckpt="${ckpt%.safetensors}"
  if [[ "$ckpt" =~ checkpoint-([0-9]+) ]]; then
    ckpt="ckpt_${BASH_REMATCH[1]}"
  fi
  local out_dir="${OUTPUT_BASE}/${ckpt}_batch_${padded}"
  mkdir -p "$out_dir"
  RESOLUTION_MODE="${RESOLUTION_MODE}" EVAL_JSON="${EVAL_JSON}" \
    FFGO_OUTPUT_DIR="$out_dir" bash "${ROOT_DIR}/scripts/infer_ffgo_videoxfun.sh" "$PLATFORM" "$lora_path" "$infer_config"
}

if [ "$BATCH_ID" = "all" ]; then
  for lora in "${LORA_LIST[@]}"; do
    for f in "${EVAL_PREPARED_DIR}/batch_"*.json; do
      [ -e "$f" ] || continue
      fname="$(basename "$f")"
      id="${fname#batch_}"
      id="${id%.json}"
      id=$((10#$id))
      run_one_batch "$id" "$lora"
    done
  done
  exit 0
fi

for lora in "${LORA_LIST[@]}"; do
  run_one_batch "$BATCH_ID" "$lora"
done
