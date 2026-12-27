# Do Vision-Language Models Understand Physics?

Diagnosing and addressing Moravec's paradox in multimodal AI. CSE 676A (Deep Learning), University at Buffalo.

Two simulator-labelled tasks, block-stack stability and gear-train rotation direction, with a continuous difficulty parameter, counterfactual pairs and a compositional split (train on small scenes, test on larger ones).

## What is in this repo

| Path | Contents |
|---|---|
| `src/scenes/` | PyBullet block-stack and gear-train scene generators |
| `src/data/` | Dataset builder (balanced splits, counterfactual pairs) |
| `src/models/` | CNN / ViT-Tiny and state-based (MLP, GRU, transformer) training |
| `src/vlm/` | Zero-shot Qwen2-VL evaluation, logit-scoring protocol, LoRA pilot |
| `src/tooluse/` | Simulator tool-use noise-propagation analysis (P1) |
| `src/eval/` | Metrics (Wilson CI, paired bootstrap, ECE, risk-coverage) |
| `slurm/` | Slurm job scripts used on the UB CCR cluster |
| `results/` | JSON / JSONL outputs from the CCR runs (`results/ccr/`) |
| `report/` | Final report (LaTeX source and PDF) |
| `RESULTS.md` | Summary of measured results |
| `README_RUN.md` | How to run each stage, with an honest status table |

## Headline results (blocks task)

| Model | ID acc. | OOD acc. (n = 5-7) |
|---|---|---|
| CNN (image) | 93.8 | 84.6 |
| ViT-Tiny (image) | 82.9 | 70.5 |
| MLP (exact state) | 99.2 | 59.4 |
| GRU (exact state, displacement) | 99.2 | 90.6 |

Zero-shot Qwen2-VL (2B and 7B) gave only weak, statistically fragile sensitivity to stability (AUC 0.55-0.66), and no sensitivity to a one-block counterfactual change. See `RESULTS.md` and the report for caveats: one VLM family, small VLM evaluation sets, no human baseline, and the LoRA run was a pilot that did not learn.

## Reproducing

See `README_RUN.md`. Datasets are not committed; rebuild them with `slurm/build_data.sbatch` (or `src/data/build_dataset.py`).
