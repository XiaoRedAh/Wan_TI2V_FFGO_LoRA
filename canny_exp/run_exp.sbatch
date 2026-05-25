#!/bin/bash
#SBATCH --job-name=canny_exp
#SBATCH --output=logs/canny_exp_%j.log
#SBATCH --error=logs/canny_exp_err_%j.log
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --time=02:00:00
#SBATCH --partition=normal
#SBATCH --account=mscaisuperpod

# =============================================================================
# Canny 控制图实验
#   sbatch canny_exp/run_exp.sbatch
# =============================================================================

cd /home/hxiaoap/Wan_TI2V_FFGO_LoRA
mkdir -p logs

module purge
module load Anaconda3/2023.09-0
module load cuda12.2/toolkit/12.2.2

ENV_PATH="/home/hxiaoap/.conda/envs/ffgo_train"
export PATH="$ENV_PATH/bin:$PATH"
export LD_LIBRARY_PATH="$ENV_PATH/lib:$LD_LIBRARY_PATH"

echo "=== Canny Experiment ==="
echo "Job ID: $SLURM_JOB_ID"
echo "GPU:    $(nvidia-smi --query-gpu=name --format=csv,noheader)"
echo "Mode:   ${MODE:-both}"
echo "Start:  $(date +'%Y-%m-%d %H:%M:%S')"

bash canny_exp/run_exp.sh "${MODE:-both}"

echo "Done:   $(date +'%Y-%m-%d %H:%M:%S')"
echo "Output: canny_exp/output_canny_alt/  +  canny_exp/output_canny_overlay/"
