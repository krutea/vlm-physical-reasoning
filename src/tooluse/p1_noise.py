"""P1 (simulator tool use): error-propagation curve.

If a VLM could extract the scene state sigma_hat from the image and hand it to
the physics engine, how accurate must the extraction be?  We perturb the ground
truth state with Gaussian noise (std sigma, applied to every block's x, width
and height), re-simulate, and score against the TRUE label.  This is an upper
bound on tool-use accuracy as a function of extraction error: it needs no VLM.

  python src/tooluse/p1_noise.py --data data/generated --out results/p1_noise.json
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "scenes"))
sys.path.insert(0, os.path.join(HERE, "..", "eval"))
import block_stack as bs  # noqa: E402
from metrics import acc_ci  # noqa: E402

SIGMAS_MM = [0, 2, 5, 10, 20, 30, 50]


def load(path):
    return [json.loads(l) for l in open(path)]


def perturb(blocks, sigma, rng):
    out = []
    for b in blocks:
        out.append({"x": b["x"] + rng.normal(0, sigma),
                    "w": max(0.05, b["w"] + rng.normal(0, sigma)),
                    "h": max(0.05, b["h"] + rng.normal(0, sigma))})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--splits", nargs="+", default=["block_test_id", "block_test_ood", "block_cf"])
    args = ap.parse_args()
    sim = bs.Sim()
    results = {}
    for split in args.splits:
        recs = load(os.path.join(args.data, f"{split}.jsonl"))
        results[split] = {}
        for smm in SIGMAS_MM:
            rng = np.random.default_rng(1000 + smm)
            correct = []
            for _ in range(args.reps if smm > 0 else 1):
                for r in recs:
                    blocks = perturb(r["blocks"], smm / 1000.0, rng) if smm else r["blocks"]
                    pred, _ = sim.rollout(blocks)
                    correct.append(int(pred) == r["label"])
            results[split][str(smm)] = acc_ci(correct)
            print(f"{split:16s} sigma={smm:3d}mm  acc={results[split][str(smm)]['acc']:.3f} "
                  f"[{results[split][str(smm)]['lo']:.3f},{results[split][str(smm)]['hi']:.3f}] "
                  f"n={results[split][str(smm)]['n']}", flush=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(results, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
