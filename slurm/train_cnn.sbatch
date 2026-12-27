#!/bin/bash
#SBATCH --job-name=vlmphys-cnn
#SBATCH --cluster=ub-hpc
#SBATCH --partition=class
#SBATCH --qos=class
#SBATCH --account=hpc1
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --array=0-2
#SBATCH --output=logs/%x-%A_%a.out
set -e
cd $SLURM_SUBMIT_DIR; mkdir -p logs results/p2
module load gcc python
source venv/bin/activate
DATA=${DATA:-$PWD/data/full}
g=$SLURM_ARRAY_TASK_ID
case $g in
 0) A="--arch cnn --width 32";;
 1) A="--arch vit";;
 2) A="--arch cnn --width 32 --drop 0.3 --mc 20";;
esac
for seed in 0 1 2 3 4; do
 python src/models/train_cnn.py --data $DATA --task block --epochs 40 --seed $seed $A --out results/p2/block_g${g}_s${seed}.json
 python src/models/train_cnn.py --data $DATA --task gear  --epochs 40 --seed $seed $A --out results/p2/gear_g${g}_s${seed}.json
done
