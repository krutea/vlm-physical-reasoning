#!/bin/bash
#SBATCH --job-name=vlmphys-state
#SBATCH --cluster=ub-hpc
#SBATCH --partition=class
#SBATCH --qos=class
#SBATCH --account=hpc1
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=32G
#SBATCH --time=08:00:00
#SBATCH --array=0-2
#SBATCH --output=logs/%x-%A_%a.out
set -e
cd $SLURM_SUBMIT_DIR; mkdir -p logs results/state
module load gcc python
source venv/bin/activate
DATA=${DATA:-$PWD/data/full}
g=$SLURM_ARRAY_TASK_ID
case $g in 0) A="--arch mlp";; 1) A="--arch gru";; 2) A="--arch gru --target disp";; esac
for seed in 0 1 2 3 4; do
 python src/models/train_state.py --data $DATA $A --seed $seed --out results/state/g${g}_s${seed}.json
done
