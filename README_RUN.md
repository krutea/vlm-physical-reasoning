# Running the experiments on CCR

Setup (login node): `python -m venv venv && source venv/bin/activate && pip install numpy pillow pybullet torch transformers accelerate`
Edit `#SBATCH --account/--partition/--qos` in `slurm/*.sbatch` (placeholders say CHANGE_ME) to match your CCR allocation.

1. `sbatch slurm/build_data.sbatch`              -> data/full (block + gear, ~4000 train scenes per n)
2. `sbatch slurm/train_cnn.sbatch`               -> P2 CNN / ViT-Tiny / MC-dropout, 5 seeds, results/p2/*.json
3. `sbatch --export=ALL,MODEL=Qwen/Qwen2-VL-7B-Instruct slurm/vlm_eval.sbatch` -> zero-shot VLM, results/vlm/*.jsonl
4. `python src/tooluse/p1_noise.py --data data/full --out results/p1_noise.json` (CPU only)

Extra jobs: `sbatch slurm/state_and_lora.sbatch` (state models, CPU ok), `sbatch slurm/lora.sbatch` (needs `peft`; data must be built with --png-train, already set in build_data.sbatch).

## Status of each piece (honest)
| Piece | Status |
|---|---|
| Scene generators, dataset builder | Run here (blocks 4800 train/1200 val/test, gears small); balanced labels |
| P1 noise-sensitivity (tool-use upper bound) | Run here (results/p1_noise.json), small test sets |
| H6 state models (MLP vs GRU) | Run here, 1 seed, 60 epochs: MLP 0.98 ID / 0.52 OOD; GRU 0.99 ID / 0.86 OOD, 0.80 on counterfactual set. Needs 5 seeds on CCR |
| P2 CNN/ViT training script | Pipeline-tested here only (tiny run, not a result) |
| P3 dynamics (train_state.py --target disp) | Written, compiles, NOT run |
| P4 LoRA, VLM zero-shot eval, SLURM scripts | NOT run (no GPU / HF here) - expect first-run debugging |
| P5 | ECE, temperature scaling, risk-coverage built into train_cnn / train_state outputs |
