"""State-based models (H6) and learned dynamics (P3) on the structured block state.

Isolates *reasoning* from *perception*: input is the exact state (x, w, h per level, bottom->top).
  --arch mlp  : flatten padded sequence (no weight sharing across levels; expected to fail to extrapolate in n)
  --arch gru  : GRU run top->bottom (weight sharing over levels; structure matches the support computation)
  --arch tfm  : small transformer encoder with learned level embeddings
  --target label : binary stable/unstable   |   --target disp : regress log(max displacement), label = disp > EPS (P3)
Train n in {2,3,4}; test_ood n in {5,6,7}.

  python src/models/train_state.py --data data/generated --arch gru --target label --out results/state_gru.json
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "eval"))
from metrics import acc_ci, ece, risk_coverage  # noqa: E402

MAXN = 7
EPS = 0.05


def load(data, split):
    recs = [json.loads(l) for l in open(os.path.join(data, f"block_{split}.jsonl"))]
    X = np.zeros((len(recs), MAXN, 4), dtype=np.float32)  # x_rel_to_base, w, h, mask
    for i, r in enumerate(recs):
        b = r["blocks"]
        x0 = b[0]["x"]
        for k, bl in enumerate(b):
            X[i, k] = (bl["x"] - x0, bl["w"], bl["h"], 1.0)
    y = np.array([r["label"] for r in recs])
    n = np.array([r["n"] for r in recs])
    d = np.array([r.get("disp", np.nan) for r in recs], dtype=np.float32)
    return torch.from_numpy(X), torch.from_numpy(y), n, torch.from_numpy(d)


class MLP(nn.Module):
    def __init__(self, h=256, out=2):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(MAXN * 4, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, out))

    def forward(self, x):
        return self.f(x.flatten(1))


class GRUNet(nn.Module):
    def __init__(self, h=128, out=2):
        super().__init__()
        self.g = nn.GRU(4, h, 2, batch_first=True)
        self.o = nn.Linear(h, out)

    def forward(self, x):
        lens = x[:, :, 3].sum(1).long()
        # run from top block down to base: reverse each sequence's valid prefix
        xr = torch.zeros_like(x)
        for i in range(len(x)):
            xr[i, :lens[i]] = x[i, :lens[i]].flip(0)
        out, _ = self.g(xr)
        last = out[torch.arange(len(x)), lens - 1]
        return self.o(last)


class TFM(nn.Module):
    def __init__(self, h=64, out=2):
        super().__init__()
        self.inp = nn.Linear(4, h)
        self.lvl = nn.Embedding(MAXN, h)
        layer = nn.TransformerEncoderLayer(h, 4, h * 4, 0.0, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, 3)
        self.o = nn.Linear(h, out)

    def forward(self, x):
        m = x[:, :, 3] > 0
        t = self.inp(x) + self.lvl(torch.arange(MAXN))[None]
        t = self.enc(t, src_key_padding_mask=~m)
        return self.o((t * m[..., None]).sum(1) / m.sum(1, keepdim=True))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--arch", choices=["mlp", "gru", "tfm"], default="gru")
    ap.add_argument("--target", choices=["label", "disp"], default="label")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    out_dim = 2 if a.target == "label" else 1
    model = {"mlp": MLP, "gru": GRUNet, "tfm": TFM}[a.arch](out=out_dim)
    Xtr, ytr, _, dtr = load(a.data, "train")
    Xva, yva, _, dva = load(a.data, "val")
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    tgt = lambda y, d: y if a.target == "label" else torch.log(d.clamp(min=1e-3))

    def predict(X):
        model.eval()
        with torch.no_grad():
            o = model(X)
        if a.target == "label":
            p = F.softmax(o, -1)
            return p.argmax(-1), p.max(-1).values
        d = o.squeeze(-1)  # predicted log displacement
        pred = (d > np.log(EPS)).long()
        conf = 0.5 + 0.5 * torch.tanh(torch.abs(d - np.log(EPS)))  # confidence from distance to threshold
        return pred, conf

    best, best_state = -1, None
    for ep in range(a.epochs):
        model.train()
        perm = torch.randperm(len(Xtr))
        for i in range(0, len(Xtr), 64):
            idx = perm[i:i + 64]
            o = model(Xtr[idx])
            t = tgt(ytr[idx], dtr[idx])
            loss = F.cross_entropy(o, t) if a.target == "label" else F.smooth_l1_loss(o.squeeze(-1), t)
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
        pv, _ = predict(Xva)
        va = float((pv == yva).float().mean())
        if va > best:
            best, best_state = va, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    res = {"args": vars(a), "best_val": best, "splits": {}}
    for split in ["test_id", "test_ood", "cf"]:
        if not os.path.exists(os.path.join(a.data, f"block_{split}.jsonl")):
            continue
        X, y, n, _ = load(a.data, split)
        pred, conf = predict(X)
        correct = (pred == y).numpy()
        r = {"overall": acc_ci(correct), "ece": ece(conf.numpy(), correct),
             "risk_coverage": risk_coverage(conf.numpy(), correct),
             "per_n": {str(k): acc_ci(correct[n == k]) for k in sorted(set(n.tolist()))}}
        if split == "cf":
            r["pair_acc"] = acc_ci(correct[0::2] & correct[1::2])
        res["splits"][split] = r
        print(f"{a.arch}/{a.target} {split}: {r['overall']['acc']:.3f} [{r['overall']['lo']:.3f},{r['overall']['hi']:.3f}] n={r['overall']['n']}", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
