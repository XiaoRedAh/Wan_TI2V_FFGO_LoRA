#!/bin/bash
# Canny 实验 — 两种方案对比
# 用法: bash canny_exp/run_exp.sh [canny_alt|canny_overlay|both]
set -euo pipefail

MODE="${1:-both}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
CONFIG_FILE="${ROOT_DIR}/configs/train_ffgo.yaml"
EVAL_CONFIG="${ROOT_DIR}/configs/eval_ffgo.yaml"

read_yaml_value() {
  local key="$1"; local file="$2"
  if [ -z "$file" ] || [ ! -f "$file" ]; then return 1; fi
  grep -E "^[[:space:]]*${key}:" "$file" | head -n1 | sed -E "s/^[[:space:]]*${key}:[[:space:]]*//" | sed 's/^[[:space:]]*//;s/[[:space:]]*$//' || true
}

MODEL_DIR="$(read_yaml_value model_dir "$CONFIG_FILE")"
CONFIG_PATH="$(read_yaml_value config_path "$CONFIG_FILE")"
LORA_BASE="$(read_yaml_value eval_lora_base "$EVAL_CONFIG")"
LORA_PATH="${LORA_PATH:-${LORA_BASE}/checkpoint-650.safetensors}"
BATCH="${BATCH_ID:-0}"
PADDED=$(printf "%03d" "$BATCH")
INFER_CONFIG="/home/hxiaoap/pvtt_eval_ffgo_prepared/infer_configs/batch_${PADDED}.json"
EVAL_JSON="$(read_yaml_value eval_json "$EVAL_CONFIG")"
EVAL_JSON="${EVAL_JSON:-/home/hxiaoap/pvtt_evaluation_datasets/edit_prompt/easy.json}"
PRODUCT_DIR="/home/hxiaoap/pvtt_evaluation_datasets/product_images"

FRAMES=81
HEIGHT=720
WIDTH=1280
SEED=42

run_one() {
  local mode="$1"
  local out="${ROOT_DIR}/canny_exp/output_${mode}"
  echo "=== Mode: ${mode} ==="
  mkdir -p "$out"
  python "${SCRIPT_DIR}/infer_canny.py" \
    --config_path "$CONFIG_PATH" \
    --model_dir "$MODEL_DIR" \
    --lora_path "$LORA_PATH" \
    --infer_config "$INFER_CONFIG" \
    --output_dir "$out" \
    --mode "$mode" \
    --height "$HEIGHT" --width "$WIDTH" \
    --frames "$FRAMES" --seed "$SEED" \
    --eval_json "$EVAL_JSON" \
    --product_dir "$PRODUCT_DIR" \
    --resolution_mode fixed \
    --max_samples 4
}

if [ "$MODE" = "both" ] || [ "$MODE" = "canny_alt" ]; then
  run_one canny_alt
fi
if [ "$MODE" = "both" ] || [ "$MODE" = "canny_overlay" ]; then
  run_one canny_overlay
fi
