#!/bin/bash
#SBATCH --job-name=vlmphys-gear
#SBATCH --cluster=ub-hpc
#SBATCH --partition=class
#SBATCH --qos=class
#SBATCH --account=hpc1
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
set -e
cd $SLURM_SUBMIT_DIR; mkdir -p results/score
source venv/bin/activate
export HF_HOME=$PWD/hf_cache
DATA=${DATA:-$HOME/vlmphys-data}
for spec in "test_id img" "test_id txt" "test_ood img" "test_ood txt"; do
  set -- $spec
  python src/vlm/score_vlm.py --model Qwen/Qwen2-VL-2B-Instruct --data $DATA --task gear --split $1 --cond $2 --limit 60 --out results/score/Qwen2-VL-2B-Instruct_gear_$1_$2.jsonl
done
