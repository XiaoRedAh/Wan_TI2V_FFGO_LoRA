#!/bin/bash
#SBATCH --job-name=ffgo_prep
#SBATCH --output=logs/ffgo_prep_%j.log
#SBATCH --error=logs/ffgo_prep_err_%j.log
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --time=02:00:00
#SBATCH --partition=normal
#SBATCH --account=mscaisuperpod

# =============================================================================
# PVTT评估数据集预处理 (需要GPU: LaMa inpainting)
#
# 提交: sbatch prepare_eval_dataset.sbatch
# =============================================================================

cd /home/hxiaoap/wan_ti2v_ffgo
mkdir -p logs

module purge
module load Anaconda3/2023.09-0
module load cuda12.2/toolkit/12.2.2

ENV_PATH="/home/hxiaoap/.conda/envs/ffgo_train"
export PATH="$ENV_PATH/bin:$PATH"
export LD_LIBRARY_PATH="$ENV_PATH/lib:$LD_LIBRARY_PATH"

echo "=== 环境信息 ==="
echo "Job ID: $SLURM_JOB_ID"
echo "GPU:    $(nvidia-smi --query-gpu=name --format=csv,noheader)"
python -c "import torch; print(f'PyTorch: {torch.__version__}, CUDA: {torch.version.cuda}')"

echo ""
echo "=== 开始评估数据集预处理 ==="
echo "开始时间: $(date +'%Y-%m-%d %H:%M:%S')"

START=$(date +%s)

python prepare_eval_dataset.py \
    --eval_dir /home/hxiaoap/pvtt_evaluation_datasets \
    --output_dir /home/hxiaoap/pvtt_eval_ffgo_prepared \
    --batch_size 30

END=$(date +%s)
DURATION=$((END - START))
MM=$((DURATION / 60))
SS=$((DURATION % 60))

echo ""
echo "============================================"
echo "预处理完成！耗时: ${MM}m ${SS}s"
echo "============================================"
