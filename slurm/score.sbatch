#!/bin/bash
#SBATCH --job-name=vlmphys-score
#SBATCH --cluster=ub-hpc
#SBATCH --partition=class
#SBATCH --qos=class
#SBATCH --account=hpc1
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
set -e
cd $SLURM_SUBMIT_DIR; mkdir -p logs results/score
source venv/bin/activate
export HF_HOME=${HF_HOME:-$PWD/hf_cache}
DATA=${DATA:-$HOME/vlmphys-data}
MODEL=${MODEL:-Qwen/Qwen2-VL-2B-Instruct}
TAG=$(basename $MODEL)
LIM=${LIM:-100}
for spec in "block test_id img" "block test_id txt" "block test_ood img" "block test_ood txt" "block cf img" "gear test_id img" "gear test_id txt" "gear test_ood img" "block test_id both" "block test_ood both"; do
  set -- $spec
  L=$LIM; [ "$2" = "cf" ] && L=200
  python src/vlm/score_vlm.py --model $MODEL --data $DATA --task $1 --split $2 --cond $3 --limit $L --out results/score/${TAG}_$1_$2_$3.jsonl
done
