#!/bin/bash
#SBATCH --job-name=ffgo_eval
#SBATCH --output=logs/ffgo_eval_%j.log
#SBATCH --error=logs/ffgo_eval_err_%j.log
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --time=08:00:00
#SBATCH --partition=normal
#SBATCH --account=mscaisuperpod

# =============================================================================
# FFGO LoRA 评估 —— 按 batch 跑评估数据集
#
#   sbatch slurm/eval.sbatch              # 跑配置里的 batch_id
#   BATCH_ID=all sbatch slurm/eval.sbatch # 跑全量所有 batch
#   BATCH_ID=5 sbatch slurm/eval.sbatch   # 跑指定 batch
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
echo "Job ID:    $SLURM_JOB_ID"
echo "节点:      $(hostname)"
echo "GPU:       $(nvidia-smi --query-gpu=name --format=csv,noheader)"
python -c "import torch; print(f'PyTorch: {torch.__version__}, CUDA: {torch.version.cuda}')"

echo ""
echo "=== 开始 FFGO PVTT 评估 ==="
echo "开始时间: $(date +'%Y-%m-%d %H:%M:%S')"

START=$(date +%s)

bash scripts/eval.sh

END=$(date +%s)
DURATION=$((END - START))
MM=$((DURATION / 60))
SS=$((DURATION % 60))

echo ""
echo "============================================"
echo "评估完成！耗时: ${MM}m ${SS}s"
echo "============================================"
