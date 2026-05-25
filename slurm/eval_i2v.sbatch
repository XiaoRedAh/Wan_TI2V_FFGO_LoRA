#!/bin/bash
#SBATCH --job-name=ffgo_eval_i2v
#SBATCH --output=logs/ffgo_eval_i2v_%j.log
#SBATCH --error=logs/ffgo_eval_i2v_err_%j.log
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --time=12:00:00
#SBATCH --partition=normal
#SBATCH --account=mscaisuperpod

# =============================================================================
# I2V-14B FFGO 官方权重评估
#
#   sbatch slurm/eval_i2v.sbatch              # 跑配置里的 batch_id
#   BATCH_ID=all sbatch slurm/eval_i2v.sbatch # 跑全量
#   BATCH_ID=5 sbatch slurm/eval_i2v.sbatch   # 跑指定 batch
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
echo "Job ID: $SLURM_JOB_ID"
echo "节点:   $(hostname)"
echo "GPU:    $(nvidia-smi --query-gpu=name --format=csv,noheader)"
python -c "import torch; print(f'PyTorch: {torch.__version__}, CUDA: {torch.version.cuda}')"

echo ""
echo "=== 开始 I2V-14B FFGO 评估 ==="
echo "开始时间: $(date +'%Y-%m-%d %H:%M:%S')"

START=$(date +%s)

bash scripts/eval_i2v.sh

END=$(date +%s)
DURATION=$((END - START))
MM=$((DURATION / 60))
SS=$((DURATION % 60))

echo ""
echo "============================================"
echo "评估完成！耗时: ${MM}m ${SS}s"
echo "结果目录: ${OUTPUT_BASE:-$(grep output_base configs/i2v_14b.yaml | sed 's/.*: //')}"
echo "============================================"
