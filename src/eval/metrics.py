"""Statistics used across experiments: Wilson CI, paired bootstrap, McNemar, ECE."""
import math

import numpy as np


def wilson(k, n, z=1.96):
    """Wilson score interval for k successes in n trials -> (lo, hi)."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (centre - half, centre + half)


def acc_ci(correct):
    correct = np.asarray(correct, dtype=bool)
    k, n = int(correct.sum()), len(correct)
    lo, hi = wilson(k, n)
    return {"acc": k / n if n else float("nan"), "lo": lo, "hi": hi, "n": n, "k": k}


def paired_bootstrap_diff(correct_a, correct_b, iters=5000, seed=0):
    """Mean(a) - mean(b) with 95% paired bootstrap CI (same scenes in both arrays)."""
    a = np.asarray(correct_a, dtype=float)
    b = np.asarray(correct_b, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(iters, len(a)))
    diffs = a[idx].mean(1) - b[idx].mean(1)
    return float(a.mean() - b.mean()), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def mcnemar_exact(correct_a, correct_b):
    """Exact two-sided McNemar p-value on discordant pairs."""
    a = np.asarray(correct_a, dtype=bool)
    b = np.asarray(correct_b, dtype=bool)
    n01 = int((~a & b).sum())
    n10 = int((a & ~b).sum())
    n = n01 + n10
    if n == 0:
        return 1.0
    k = min(n01, n10)
    p = sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def ece(conf, correct, bins=10):
    """Expected calibration error with equal-width bins (confidence of the predicted class)."""
    conf = np.asarray(conf, dtype=float)
    correct = np.asarray(correct, dtype=float)
    edges = np.linspace(0.5, 1.0, bins + 1)  # binary task: confidence in [0.5, 1]
    total, n = 0.0, len(conf)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi) if lo > 0.5 else (conf >= lo) & (conf <= hi)
        if m.any():
            total += m.sum() / n * abs(correct[m].mean() - conf[m].mean())
    return float(total)


def risk_coverage(conf, correct, coverages=(1.0, 0.9, 0.8, 0.7, 0.6, 0.5)):
    """Selective prediction: accuracy on the top-`c` fraction most confident predictions (abstain on the rest)."""
    conf = np.asarray(conf, dtype=float)
    correct = np.asarray(correct, dtype=float)
    order = np.argsort(-conf, kind="stable")
    out = {}
    for c in coverages:
        k = max(1, int(round(c * len(conf))))
        out[str(c)] = float(correct[order[:k]].mean())
    return out
