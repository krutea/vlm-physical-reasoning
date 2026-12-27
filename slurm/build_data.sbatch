#!/bin/bash
#SBATCH --job-name=vlmphys-data
#SBATCH --cluster=ub-hpc
#SBATCH --partition=class
#SBATCH --qos=class
#SBATCH --account=hpc1          # your course/allocation account (check with `slurm-ccr`/`sacctmgr`)
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
set -e
cd $SLURM_SUBMIT_DIR; mkdir -p logs
module load python 2>/dev/null || true
module load gcc python
source venv/bin/activate
DATA=${DATA:-$PWD/data/full}
python src/data/build_dataset.py --task block --out $DATA --per-n 2500 --test-per-n 600 --cf-pairs-per-n 100 --workers 16 --sizes 128 256 --png-size 256 --png-train
python src/data/build_dataset.py --task gear  --out $DATA --per-n 2500 --test-per-n 600 --workers 16 --sizes 128 256 --png-size 256 --splits train val test_id test_ood
