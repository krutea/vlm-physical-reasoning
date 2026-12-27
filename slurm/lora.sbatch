#!/bin/bash
#SBATCH --job-name=vlmphys-lora
#SBATCH --cluster=ub-hpc
#SBATCH --partition=class
#SBATCH --qos=class
#SBATCH --account=hpc1
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
set -e
cd $SLURM_SUBMIT_DIR; mkdir -p logs results
module load gcc python
source venv/bin/activate
pip install -q peft
export HF_HOME=${HF_HOME:-$PWD/hf_cache}
DATA=${DATA:-$PWD/data/full}
python src/vlm/lora_finetune.py --model ${MODEL:-Qwen/Qwen2-VL-2B-Instruct} --data $DATA --max-train 600 --epochs 1 --max-eval 200 --out results/lora.json
