"""P2: train a small CNN or ViT-Tiny from scratch on simulator-labelled images.

Compositional split: train/val on n in {2,3,4} (blocks), evaluate on test_id and test_ood (n in 5..7)
and on counterfactual pairs. Reports accuracy with Wilson CIs, per-n accuracy, pair accuracy
(both members of a pair correct), and ECE before/after temperature scaling.

  python src/models/train_cnn.py --data data/generated --task block --arch cnn --epochs 20 --out results/p2_cnn.json
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "eval"))
from metrics import acc_ci, ece, risk_coverage  # noqa: E402


def load(data, task, split, size):
    z = np.load(os.path.join(data, f"{task}_{split}.npz"))
    x = torch.from_numpy(z[f"img{size}"]).permute(0, 3, 1, 2).contiguous()  # uint8 NCHW
    return x, torch.from_numpy(z["label"]), z["n"], z["margin"]


class SmallCNN(nn.Module):
    def __init__(self, width=32, drop=0.0):
        super().__init__()
        c = [3, width, width * 2, width * 4, width * 4]
        layers = []
        for i in range(4):
            layers += [nn.Conv2d(c[i], c[i + 1], 3, padding=1), nn.BatchNorm2d(c[i + 1]), nn.ReLU(),
                       nn.Conv2d(c[i + 1], c[i + 1], 3, padding=1), nn.BatchNorm2d(c[i + 1]), nn.ReLU(),
                       nn.MaxPool2d(2)]
        self.f = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(drop), nn.Linear(c[-1], 2))

    def forward(self, x):
        return self.head(self.f(x))


class ViTTiny(nn.Module):
    def __init__(self, size=128, patch=16, dim=128, depth=4, heads=4, drop=0.0):
        super().__init__()
        self.p = nn.Conv2d(3, dim, patch, patch)
        npatch = (size // patch) ** 2
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos = nn.Parameter(torch.randn(1, npatch + 1, dim) * 0.02)
        layer = nn.TransformerEncoderLayer(dim, heads, dim * 4, drop, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, depth)
        self.norm = nn.LayerNorm(dim)
        self.out = nn.Linear(dim, 2)

    def forward(self, x):
        t = self.p(x).flatten(2).transpose(1, 2)
        t = torch.cat([self.cls.expand(len(t), -1, -1), t], 1) + self.pos
        return self.out(self.norm(self.enc(t)[:, 0]))


def prep(xb, train):
    x = xb.float() / 255.0
    if train:  # label-preserving: small brightness jitter only (no flips: x-offset sign is irrelevant to stability but keep it simple)
        x = x * (1 + 0.1 * (torch.rand(len(x), 1, 1, 1, device=x.device) - 0.5))
    return (x - 0.5) / 0.25


@torch.no_grad()
def logits_of(model, x, dev, bs=256, mc=0):
    outs = []
    for i in range(0, len(x), bs):
        xb = prep(x[i:i + bs].to(dev), False)
        if mc:  # MC dropout: dropout on, BN in eval
            model.eval()
            for m in model.modules():
                if isinstance(m, nn.Dropout):
                    m.train()
            p = torch.stack([F.softmax(model(xb), -1) for _ in range(mc)]).mean(0)
            outs.append(torch.log(p + 1e-9).cpu())
        else:
            model.eval()
            outs.append(model(xb).cpu())
    return torch.cat(outs)


def fit_temperature(logits, y):
    t = torch.nn.Parameter(torch.ones(1))
    opt = torch.optim.LBFGS([t], lr=0.1, max_iter=100)

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(logits / t.clamp(min=0.05), y)
        loss.backward()
        return loss
    opt.step(closure)
    return float(t.detach().clamp(min=0.05))


def evaluate(logits, y, n, temp=1.0):
    p = F.softmax(logits / temp, -1)
    conf, pred = p.max(-1)
    correct = (pred == y).numpy()
    res = {"overall": acc_ci(correct), "ece": ece(conf.numpy(), correct),
           "risk_coverage": risk_coverage(conf.numpy(), correct), "per_n": {}}
    for k in sorted(set(n.tolist())):
        res["per_n"][str(k)] = acc_ci(correct[n == k])
    return res, correct


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--task", default="block")
    ap.add_argument("--arch", choices=["cnn", "vit"], default="cnn")
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--drop", type=float, default=0.0)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-train", type=int, default=None)
    ap.add_argument("--mc", type=int, default=0, help="MC-dropout samples for P5 (needs --drop>0)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    xtr, ytr, _, _ = load(args.data, args.task, "train", args.size)
    if args.max_train:
        xtr, ytr = xtr[:args.max_train], ytr[:args.max_train]
    xva, yva, nva, _ = load(args.data, args.task, "val", args.size)
    model = (SmallCNN(args.width, args.drop) if args.arch == "cnn" else ViTTiny(args.size, drop=args.drop)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    steps = args.epochs * ((len(xtr) + args.bs - 1) // args.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=steps)
    best, best_state, hist = -1, None, []
    t0 = time.time()
    for ep in range(args.epochs):
        model.train()
        perm = torch.randperm(len(xtr))
        tot = 0.0
        for i in range(0, len(xtr), args.bs):
            idx = perm[i:i + args.bs]
            xb, yb = prep(xtr[idx].to(dev), True), ytr[idx].to(dev)
            loss = F.cross_entropy(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(idx)
        va = float((logits_of(model, xva, dev).argmax(-1) == yva).float().mean())
        hist.append({"epoch": ep, "train_loss": tot / len(xtr), "val_acc": va})
        print(f"ep {ep:3d} loss {tot / len(xtr):.4f} val {va:.3f} ({time.time() - t0:.0f}s)", flush=True)
        if va > best:
            best, best_state = va, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)

    lv = logits_of(model, xva, dev, mc=args.mc)
    temp = fit_temperature(lv, yva)  # temperature fitted on val (ID) only
    out = {"args": vars(args), "best_val": best, "temperature": temp, "history": hist, "splits": {}}
    for split in ["test_id", "test_ood", "cf"]:
        p = os.path.join(args.data, f"{args.task}_{split}.npz")
        if not os.path.exists(p):
            continue
        x, y, n, _ = load(args.data, args.task, split, args.size)
        lg = logits_of(model, x, dev, mc=args.mc)
        r, correct = evaluate(lg, y, n)
        r_ts, _ = evaluate(lg, y, n, temp)
        r["ece_after_temp_scaling"] = r_ts["ece"]
        if split == "cf":  # consecutive records are (stable, unstable) pairs
            pair_ok = correct[0::2] & correct[1::2]
            r["pair_acc"] = acc_ci(pair_ok)
        out["splits"][split] = r
        print(f"{split}: acc {r['overall']['acc']:.3f} [{r['overall']['lo']:.3f},{r['overall']['hi']:.3f}] "
              f"n={r['overall']['n']} ECE {r['ece']:.3f}->{r['ece_after_temp_scaling']:.3f}", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
