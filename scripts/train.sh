#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
CONFIG_FILE="${ROOT_DIR}/configs/train_ffgo.yaml"

read_yaml_value() {
  local key="$1"
  local file="$2"
  if [ -z "$file" ] || [ ! -f "$file" ]; then return 1; fi
  grep -E "^[[:space:]]*${key}:" "$file" | head -n1 | sed -E "s/^[[:space:]]*${key}:[[:space:]]*//" | sed 's/^[[:space:]]*//;s/[[:space:]]*$//' || true
}

# ---- 从 YAML 读取配置 ----
MODEL_NAME="${FFGO_MODEL_NAME:-$(read_yaml_value model_dir "$CONFIG_FILE")}"
DATASET_NAME="${FFGO_DATASET_NAME:-$(read_yaml_value dataset_dir "$CONFIG_FILE")}"
DATASET_META="${FFGO_DATASET_META_NAME:-$(read_yaml_value dataset_meta "$CONFIG_FILE")}"
CONFIG_PATH="${FFGO_CONFIG_PATH:-$(read_yaml_value config_path "$CONFIG_FILE")}"
WORKDIR="${FFGO_WORKDIR:-$(read_yaml_value workdir "$CONFIG_FILE")}"
RANK="${FFGO_RANK:-$(read_yaml_value rank "$CONFIG_FILE")}"
NETWORK_ALPHA="${FFGO_NETWORK_ALPHA:-$(read_yaml_value network_alpha "$CONFIG_FILE")}"
FRAMES="${FFGO_FRAMES:-$(read_yaml_value frames "$CONFIG_FILE")}"
EPOCHS="${FFGO_EPOCHS:-$(read_yaml_value epochs "$CONFIG_FILE")}"
OUTPUT_DIR="${FFGO_OUTPUT_DIR:-$(read_yaml_value output_dir "$CONFIG_FILE")}"

RANK="${RANK:-128}"
NETWORK_ALPHA="${NETWORK_ALPHA:-128}"
FRAMES="${FRAMES:-81}"
EPOCHS="${EPOCHS:-82}"

echo "=== FFGO LoRA 训练 ==="
echo "模型:       ${MODEL_NAME}"
echo "数据集:     ${DATASET_NAME}"
echo "输出目录:   ${OUTPUT_DIR}"
echo "LoRA rank:  ${RANK}  |  frames: ${FRAMES}  |  epochs: ${EPOCHS}"

mkdir -p "${OUTPUT_DIR}"
cd "${WORKDIR}"

accelerate launch --mixed_precision="bf16" scripts/wan2.2/train_lora_transition.py \
  --config_path="${CONFIG_PATH}" \
  --pretrained_model_name_or_path="${MODEL_NAME}" \
  --train_data_dir="${DATASET_NAME}" \
  --train_data_meta="${DATASET_META}" \
  --image_sample_size=1024 \
  --video_sample_size=1024 \
  --token_sample_size=512 \
  --video_sample_stride=1 \
  --video_sample_n_frames="${FRAMES}" \
  --train_batch_size=4 \
  --video_repeat=1 \
  --gradient_accumulation_steps=1 \
  --dataloader_num_workers=4 \
  --num_train_epochs="${EPOCHS}" \
  --checkpointing_steps=50 \
  --learning_rate=1e-04 \
  --seed=42 \
  --output_dir="${OUTPUT_DIR}" \
  --mixed_precision="bf16" \
  --adam_weight_decay=3e-2 \
  --adam_epsilon=1e-10 \
  --vae_mini_batch=1 \
  --max_grad_norm=0.05 \
  --random_hw_adapt \
  --training_with_video_token_length \
  --enable_bucket \
  --uniform_sampling \
  --boundary_type="full" \
  --train_mode="ti2v" \
  --rank="${RANK}" \
  --network_alpha="${NETWORK_ALPHA}" \
  --height=720 \
  --width=1280 \
  --gradient_checkpointing
