#!/bin/bash
#SBATCH --job-name=ffgo_infer
#SBATCH --output=logs/ffgo_infer_%j.log
#SBATCH --error=logs/ffgo_infer_err_%j.log
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --time=04:00:00
#SBATCH --partition=normal
#SBATCH --account=mscaisuperpod

# =============================================================================
# FFGO LoRA Checkpoint 对比 —— 跑2个样本对比所有权重
#
#   sbatch slurm/compare.sbatch
# =============================================================================

cd /home/hxiaoap/Wan_TI2V_FFGO_LoRA
mkdir -p logs

# 环境
module purge
module load Anaconda3/2023.09-0
module load cuda12.2/toolkit/12.2.2

ENV_PATH="/home/hxiaoap/.conda/envs/ffgo_train"
export PATH="$ENV_PATH/bin:$PATH"
export LD_LIBRARY_PATH="$ENV_PATH/lib:$LD_LIBRARY_PATH"

echo "=== 环境信息 ==="
echo "Job ID: $SLURM_JOB_ID"
echo "节点:   $(hostname)"
echo "GPU:    $(nvidia-smi --query-gpu=name --format=csv,noheader)"
python -c "import torch; print(f'PyTorch: {torch.__version__}, CUDA: {torch.version.cuda}')"

# 推理
echo ""
echo "=== 开始多Checkpoint对比推理 ==="
echo "开始时间: $(date +'%Y-%m-%d %H:%M:%S')"

START=$(date +%s)

bash scripts/compare.sh

END=$(date +%s)
DURATION=$((END - START))
MM=$((DURATION / 60))
SS=$((DURATION % 60))

echo ""
echo "============================================"
echo "推理完成！耗时: ${MM}m ${SS}s"
echo "结果目录:"
echo "  /home/hxiaoap/Wan_TI2V_FFGO_LoRA/inference_compare/step_xxx/"
echo "============================================"
