#!/bin/bash
#SBATCH --job-name=vlmphys-vlm
#SBATCH --cluster=ub-hpc
#SBATCH --partition=class
#SBATCH --qos=class
#SBATCH --account=hpc1
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
# usage: sbatch --export=ALL,MODEL=Qwen/Qwen2-VL-7B-Instruct slurm/vlm_eval.sbatch
set -e
cd $SLURM_SUBMIT_DIR; mkdir -p logs results/vlm
module load gcc python
source venv/bin/activate
export HF_HOME=${HF_HOME:-$PWD/hf_cache}
DATA=${DATA:-$PWD/data/full}
MODEL=${MODEL:-Qwen/Qwen2-VL-7B-Instruct}
TAG=$(basename $MODEL)
for task in block gear; do
 for split in test_id test_ood; do
  for cond in img txt both; do
   [ $task = gear ] && [ $cond != img ] && [ $cond != txt ] && continue
   python src/vlm/eval_vlm.py --model $MODEL --data $DATA --task $task --split $split --cond $cond \
     --limit 150 --out results/vlm/${TAG}_${task}_${split}_${cond}.jsonl
  done
 done
done
python src/vlm/eval_vlm.py --model $MODEL --data $DATA --task block --split cf --cond img --out results/vlm/${TAG}_block_cf_img.jsonl
