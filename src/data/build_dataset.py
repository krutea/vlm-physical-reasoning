"""Build simulator-labelled datasets for Task A (blocks) and Task B (gears).

Compositional split (see paper, Sec. 3):
  blocks: train/val/test_id use n in {2,3,4};  test_ood uses n in {5,6,7}
  gears : train/val/test_id use n in {3,4,5};  test_ood uses n in {6,7,8}
Every (n, label, |margin|-bin) cell receives the same number of scenes, so
classes are exactly balanced and margins cover the whole difficulty range.
Seeds never overlap across splits.

Usage (laptop smoke test):
  python src/data/build_dataset.py --task block --out data/generated --per-n 80
Usage (CCR, many cores):
  python src/data/build_dataset.py --task block --out $SCRATCH/data --per-n 4000 --workers 32
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "scenes"))
import block_stack as bs  # noqa: E402
import gear_train as gt   # noqa: E402

SPLIT_ID = {"train": 1, "val": 2, "test_id": 3, "test_ood": 4, "cf": 5, "eval": 6}
BLOCK_N = {"train": [2, 3, 4], "val": [2, 3, 4], "test_id": [2, 3, 4], "test_ood": [5, 6, 7]}
GEAR_N = {"train": [3, 4, 5], "val": [3, 4, 5], "test_id": [3, 4, 5], "test_ood": [6, 7, 8]}
_SIM = None


def _sim():
    global _SIM
    if _SIM is None:
        _SIM = bs.Sim()
    return _SIM


def _rng(*key):
    return np.random.default_rng(np.random.SeedSequence([int(k) for k in key]))


def _block_cell(job):
    seed, split, n, label, b, k, sizes = job
    rng = _rng(seed, SPLIT_ID[split], n, label, b)
    out = []
    while len(out) < k:
        sc = bs.make_scene(_sim(), n, rng, label=label, bin_idx=b)
        if sc is None:
            continue
        colors = bs.random_colors(n, rng)
        ground = [float(rng.uniform(0.7, 0.9))] * 3
        view = (float(rng.uniform(-12, 12)), float(rng.uniform(-6, 6)), float(rng.uniform(0.9, 1.15)))
        imgs = {s: _sim().render(sc["blocks"], colors, ground, s, view[0], view[1], view[2])
                for s in sizes}
        out.append({"imgs": imgs, "label": sc["label"], "margin": sc["margin"], "n": n,
                    "bin": b, "disp": sc["disp"], "blocks": sc["blocks"], "state": bs.to_state(sc["blocks"]),
                    "disagreements": sc["discarded_disagreements"]})
    return out


def _cf_job(job):
    seed, n, k, sizes = job
    rng = _rng(seed, SPLIT_ID["cf"], n)
    out = []
    while len(out) < 2 * k:
        pr = bs.make_counterfactual_pair(_sim(), n, rng)
        if pr is None:
            continue
        a, b = pr
        # identical colours / ground / view so the pair differs ONLY by the shift
        colors = bs.random_colors(n, rng)
        ground = [float(rng.uniform(0.7, 0.9))] * 3
        view = (float(rng.uniform(-12, 12)), float(rng.uniform(-6, 6)), float(rng.uniform(0.9, 1.15)))
        pid = len(out) // 2
        for role, sc in enumerate((a, b)):
            imgs = {s: _sim().render(sc["blocks"], colors, ground, s, view[0], view[1], view[2])
                    for s in sizes}
            out.append({"imgs": imgs, "label": sc["label"], "margin": sc["margin"], "n": n,
                        "bin": -1, "pair": pid, "role": role, "disp": sc["disp"], "blocks": sc["blocks"],
                        "state": bs.to_state(sc["blocks"]), "disagreements": 0})
    return out


def _gear_cell(job):
    seed, split, n, label, k, sizes = job
    rng = _rng(seed, SPLIT_ID[split], n, label, 77)
    out = []
    while len(out) < k:
        sc = gt.make_scene(n, rng, label=label)
        if sc is None:
            continue
        img_rng = _rng(seed, SPLIT_ID[split], n, label, len(out), 99)
        imgs = {s: gt.render(sc, img_rng, size=s) for s in sizes}
        out.append({"imgs": imgs, "label": sc["label"], "margin": float("nan"), "n": n,
                    "bin": -1, "path_len": sc["path_len"], "scene": sc, "state": gt.to_state(sc),
                    "disagreements": 0})
    return out


def _save(records, out_dir, name, sizes, png_size=None):
    os.makedirs(out_dir, exist_ok=True)
    arrays = {f"img{s}": np.stack([r["imgs"][s] for r in records]) for s in sizes}
    np.savez_compressed(os.path.join(out_dir, f"{name}.npz"),
                        label=np.array([r["label"] for r in records], dtype=np.int64),
                        margin=np.array([r["margin"] for r in records], dtype=np.float64),
                        n=np.array([r["n"] for r in records], dtype=np.int64),
                        bin=np.array([r["bin"] for r in records], dtype=np.int64), **arrays)
    with open(os.path.join(out_dir, f"{name}.jsonl"), "w") as f:
        for i, r in enumerate(records):
            meta = {k: v for k, v in r.items() if k != "imgs"}
            meta["id"] = i
            f.write(json.dumps(meta) + "\n")
    if png_size:
        pd = os.path.join(out_dir, f"{name}_png")
        os.makedirs(pd, exist_ok=True)
        for i, r in enumerate(records):
            Image.fromarray(r["imgs"][png_size]).save(os.path.join(pd, f"{i:05d}.png"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["block", "gear"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-n", type=int, default=80, help="scenes per n for train; val/test scale from this")
    ap.add_argument("--test-per-n", type=int, default=None, help="scenes per n for val/test splits")
    ap.add_argument("--cf-pairs-per-n", type=int, default=25)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sizes", type=int, nargs="+", default=[128])
    ap.add_argument("--png-size", type=int, default=None, help="also dump PNGs of this size for test splits")
    ap.add_argument("--png-train", action="store_true", help="also dump PNGs for the train split (needed by LoRA)")
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test_id", "test_ood", "cf"])
    args = ap.parse_args()
    test_per_n = args.test_per_n or max(8, args.per_n // 4)
    cells = 8  # 2 labels x 4 margin bins (blocks)
    pool = Pool(args.workers)
    for split in args.splits:
        if args.task == "block" and split == "cf":
            jobs = [(args.seed, n, args.cf_pairs_per_n, args.sizes) for n in (3, 4, 5, 6)]
            recs = [r for chunk in pool.map(_cf_job, jobs) for r in chunk]
        elif args.task == "block":
            per = args.per_n if split == "train" else test_per_n
            jobs = []
            for n in BLOCK_N[split]:
                for label in (0, 1):
                    for b in range(4):
                        jobs.append((args.seed, split, n, label, b, max(1, per // cells), args.sizes))
            recs = [r for chunk in pool.map(_block_cell, jobs) for r in chunk]
        elif args.task == "gear" and split != "cf":
            per = args.per_n if split == "train" else test_per_n
            jobs = [(args.seed, split, n, label, max(1, per // 2), args.sizes)
                    for n in GEAR_N[split] for label in (0, 1)]
            recs = [r for chunk in pool.map(_gear_cell, jobs) for r in chunk]
        else:
            continue
        rng = _rng(args.seed, SPLIT_ID[split], 12345)
        if split != "cf":
            perm = rng.permutation(len(recs))
            recs = [recs[i] for i in perm]
        name = f"{args.task}_{split}"
        _save(recs, args.out, name, args.sizes, args.png_size if (split != "train" or args.png_train) else None)
        lab = np.array([r["label"] for r in recs])
        print(f"{name}: {len(recs)} scenes, unstable/ccw fraction {lab.mean():.3f}, "
              f"n values {sorted(set(r['n'] for r in recs))}", flush=True)


if __name__ == "__main__":
    main()
