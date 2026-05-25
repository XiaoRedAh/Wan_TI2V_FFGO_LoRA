#!/bin/bash
#SBATCH --job-name=ffgo_lora
#SBATCH --output=logs/ffgo_lora_%j.log
#SBATCH --error=logs/ffgo_lora_err_%j.log
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --time=24:00:00
#SBATCH --partition=normal
#SBATCH --account=mscaisuperpod

# =============================================================================
# FFGO LoRA 训练 Slurm 批处理脚本 (H800 superpod)
#
# 提交:  sbatch slurm/train.sbatch
# 查看:  squeue -u $USER
# 日志:  tail -f logs/ffgo_lora_*.log
# 取消:  scancel <job_id>
# =============================================================================

# =============================================================================
# 1. 环境配置
# =============================================================================

cd /home/hxiaoap/Wan_TI2V_FFGO_LoRA
mkdir -p logs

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
echo "Python:    $(which python)"
echo "版本:      $(python --version)"

if [[ "$(python --version)" != *"3.10"* ]]; then
    echo "Python 版本不匹配！预期 3.10，实际 $(python --version)"
    exit 1
fi
echo "环境检查通过: Python 3.10"
python -c "import torch; print(f'PyTorch: {torch.__version__}, CUDA: {torch.version.cuda}')"

# =============================================================================
# 2. 训练
# =============================================================================

echo ""
echo "=== 开始 FFGO LoRA 训练 (H800) ==="
echo "开始时间: $(date +'%Y-%m-%d %H:%M:%S')"

TRAIN_START=$(date +%s)

# 启动训练（配置来自 configs/train_ffgo.yaml）
bash scripts/train.sh

RET_CODE=$?

TRAIN_END=$(date +%s)
DURATION=$((TRAIN_END - TRAIN_START))
HOURS=$((DURATION / 3600))
MINUTES=$(((DURATION % 3600) / 60))
SECONDS=$((DURATION % 60))

echo ""
echo "============================================"
if [ $RET_CODE -eq 0 ]; then
    echo "训练成功完成！"
else
    echo "训练失败，退出码: $RET_CODE"
fi
echo "结束时间: $(date +'%Y-%m-%d %H:%M:%S')"
echo "总耗时: ${HOURS}h ${MINUTES}m ${SECONDS}s"
echo "============================================"
