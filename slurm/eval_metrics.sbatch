#!/bin/bash
#SBATCH --job-name=ffgo_metrics
#SBATCH --output=logs/ffgo_metrics_%j.log
#SBATCH --error=logs/ffgo_metrics_err_%j.log
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --time=04:00:00
#SBATCH --partition=normal
#SBATCH --account=mscaisuperpod

# =============================================================================
# PVTT 量化指标评估：CLIP-I + DINO-I
#
#   默认跑 configs/eval_metrics.yaml 里配置的模型/批次
#
#   # 快速切换（环境变量覆盖配置）
#   EVAL_MODEL=i2v_14b EVAL_BATCH=0 sbatch slurm/eval_metrics.sbatch
#   EVAL_MODEL=ti2v_5b EVAL_CKPT=700 EVAL_BATCH=1 sbatch slurm/eval_metrics.sbatch
# =============================================================================

cd /home/hxiaoap/Wan_TI2V_FFGO_LoRA
mkdir -p logs

module purge
module load Anaconda3/2023.09-0
module load cuda12.2/toolkit/12.2.2

ENV_PATH="/home/hxiaoap/.conda/envs/ffgo_train"
export PATH="$ENV_PATH/bin:$PATH"
export LD_LIBRARY_PATH="$ENV_PATH/lib:$LD_LIBRARY_PATH"

echo "=== 安装依赖 ==="
pip install open_clip_torch pyyaml -q

echo ""
echo "=== 环境信息 ==="
echo "Job ID: $SLURM_JOB_ID"
echo "GPU:    $(nvidia-smi --query-gpu=name --format=csv,noheader)"
python -c "import torch; print(f'PyTorch: {torch.__version__}, CUDA: {torch.version.cuda}')"

echo ""
echo "=== 指标评估 ==="
echo "Model:  ${EVAL_MODEL:-from config}"
echo "Ckpt:   ${EVAL_CKPT:-from config}"
echo "Batch:  ${EVAL_BATCH:-from config}"
echo "开始时间: $(date +'%Y-%m-%d %H:%M:%S')"

START=$(date +%s)

python scripts/eval_metrics.py --config configs/eval_metrics.yaml

END=$(date +%s)
DURATION=$((END - START))
MM=$((DURATION / 60))
SS=$((DURATION % 60))

echo ""
echo "============================================"
echo "评估完成！耗时: ${MM}m ${SS}s"
echo "报告: /home/hxiaoap/Wan_TI2V_FFGO_LoRA/metric_reports/"
echo "============================================"
