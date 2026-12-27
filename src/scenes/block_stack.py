"""Task A: block-stack stability.

A tower of n boxes (one box per level). Label comes from a PyBullet rollout:
the scene is "unstable" if any block moves more than EPS from where it started
within T seconds. We also compute the analytic margin m(s) (see paper, Sec. 3):

    m(s) = min over levels k of ( w_k / 2 - | COM(blocks above k) - x_k | )

m > 0: every level carries its load inside its support face (stable).
m < 0: some level is overloaded (the tower topples).
Scenes whose simulator label disagrees with sign(m) are discarded so that the
benchmark labels are unambiguous; the disagreement rate is reported.
"""
import colorsys
import json

import numpy as np
import pybullet as p

DEPTH = 0.30          # box depth (y), metres
DENSITY = 500.0       # kg / m^3 (same for every block)
EPS = 0.05            # displacement threshold (m)
T_SIM = 3.0           # seconds simulated
DT = 1.0 / 240.0
GAP = 1e-3            # tiny vertical gap so boxes start without penetration


def analytic_margin(blocks):
    """blocks: list of dicts with x, w, h ordered bottom -> top."""
    best = np.inf
    for k in range(len(blocks) - 1):
        above = blocks[k + 1:]
        mass = np.array([b["w"] * b["h"] * DEPTH * DENSITY for b in above])
        xs = np.array([b["x"] for b in above])
        com = float((mass * xs).sum() / mass.sum())
        best = min(best, blocks[k]["w"] / 2.0 - abs(com - blocks[k]["x"]))
    return float(best)


def with_heights(blocks):
    """Fill in the centre height z of every block (bottom -> top)."""
    z = 0.0
    out = []
    for b in blocks:
        b = dict(b)
        b["z"] = z + b["h"] / 2.0 + GAP
        z = b["z"] + b["h"] / 2.0
        out.append(b)
    return out


class Sim:
    """One long-lived DIRECT-mode client reused for all rollouts and renders."""

    def __init__(self):
        self.cid = p.connect(p.DIRECT)

    def close(self):
        p.disconnect(self.cid)

    def _build(self, blocks, colors=None, ground_rgb=(0.82, 0.82, 0.82)):
        p.resetSimulation(physicsClientId=self.cid)
        p.setGravity(0, 0, -9.81, physicsClientId=self.cid)
        p.setTimeStep(DT, physicsClientId=self.cid)
        gshape = p.createCollisionShape(p.GEOM_BOX, halfExtents=[5, 5, 0.05],
                                        physicsClientId=self.cid)
        gvis = p.createVisualShape(p.GEOM_BOX, halfExtents=[5, 5, 0.05],
                                   rgbaColor=[*ground_rgb, 1], physicsClientId=self.cid)
        ground = p.createMultiBody(0, gshape, gvis, [0, 0, -0.05], physicsClientId=self.cid)
        p.changeDynamics(ground, -1, lateralFriction=0.9, restitution=0.0,
                         physicsClientId=self.cid)
        ids = []
        for i, b in enumerate(blocks):
            half = [b["w"] / 2, DEPTH / 2, b["h"] / 2]
            col = p.createCollisionShape(p.GEOM_BOX, halfExtents=half, physicsClientId=self.cid)
            rgba = [*(colors[i] if colors else (0.5, 0.5, 0.5)), 1]
            vis = p.createVisualShape(p.GEOM_BOX, halfExtents=half, rgbaColor=rgba,
                                      physicsClientId=self.cid)
            mass = b["w"] * b["h"] * DEPTH * DENSITY
            bid = p.createMultiBody(mass, col, vis, [b["x"], 0, b["z"]], physicsClientId=self.cid)
            p.changeDynamics(bid, -1, lateralFriction=0.9, restitution=0.0,
                             linearDamping=0.01, angularDamping=0.01, physicsClientId=self.cid)
            ids.append(bid)
        return ids

    def rollout(self, blocks):
        """Return (unstable: bool, max_displacement: float)."""
        blocks = with_heights(blocks)
        ids = self._build(blocks)
        start = np.array([p.getBasePositionAndOrientation(i, physicsClientId=self.cid)[0]
                          for i in ids])
        for _ in range(int(T_SIM / DT)):
            p.stepSimulation(physicsClientId=self.cid)
        end = np.array([p.getBasePositionAndOrientation(i, physicsClientId=self.cid)[0]
                        for i in ids])
        disp = float(np.linalg.norm(end - start, axis=1).max())
        return disp > EPS, disp

    def render(self, blocks, colors, ground_rgb, size, yaw, pitch, dist_scale, rng=None):
        blocks = with_heights(blocks)
        self._build(blocks, colors, ground_rgb)
        top = blocks[-1]["z"] + blocks[-1]["h"] / 2
        target = [float(np.mean([b["x"] for b in blocks])), 0.0, top / 2]
        dist = dist_scale * max(1.3, 0.55 * top + 1.2)
        view = p.computeViewMatrixFromYawPitchRoll(target, dist, yaw, pitch, 0, 2,
                                                   physicsClientId=self.cid)
        proj = p.computeProjectionMatrixFOV(40, 1.0, 0.05, 20, physicsClientId=self.cid)
        img = p.getCameraImage(size, size, view, proj, renderer=p.ER_TINY_RENDERER,
                               shadow=0, physicsClientId=self.cid)
        rgba = np.reshape(img[2], (size, size, 4)).astype(np.uint8)
        return rgba[..., :3]


def random_colors(n, rng):
    hues = rng.uniform(0, 1, n)
    return [colorsys.hsv_to_rgb(h, rng.uniform(0.45, 0.9), rng.uniform(0.6, 0.95)) for h in hues]


def random_tower(n, rng):
    """Random tower (bottom -> top); only x offsets, widths, heights are random."""
    blocks = []
    x = 0.0
    for i in range(n):
        w = float(rng.uniform(0.22, 0.50))
        h = float(rng.uniform(0.14, 0.24))
        if i > 0:
            x = blocks[-1]["x"] + float(rng.normal(0, rng.choice([0.03, 0.06, 0.10])))
        blocks.append({"x": x, "w": w, "h": h})
    # recentre so the base block is at x=0
    shift = blocks[0]["x"]
    for b in blocks:
        b["x"] -= shift
    return blocks


MARGIN_BINS = [(0.004, 0.015), (0.015, 0.03), (0.03, 0.06), (0.06, 10.0)]


def margin_bin(m):
    a = abs(m)
    for i, (lo, hi) in enumerate(MARGIN_BINS):
        if lo <= a < hi:
            return i
    return None


def to_state(blocks):
    b = with_heights(blocks)
    return {"units": "metres; x horizontal (0 = centre of the bottom block), z vertical (0 = ground)",
            "blocks_bottom_to_top": [
                {"level": i, "x": round(v["x"], 4), "z": round(v["z"], 4),
                 "width": round(v["w"], 4), "height": round(v["h"], 4)}
                for i, v in enumerate(b)]}


def make_scene(sim, n, rng, label=None, bin_idx=None, max_tries=2000):
    """Rejection-sample one scene with the requested label / |margin| bin.

    Returns None if none is found. Records simulator-vs-analytic disagreements
    in the returned dict ('discarded_disagreements').
    """
    disagreements = 0
    for _ in range(max_tries):
        blocks = random_tower(n, rng)
        m = analytic_margin(blocks)
        bi = margin_bin(m)
        if bi is None:
            continue
        want = None if label is None else (label == 0)  # label 0 = stable
        if want is not None and (m > 0) != want:
            continue
        if bin_idx is not None and bi != bin_idx:
            continue
        unstable, disp = sim.rollout(blocks)
        if unstable != (m < 0):
            disagreements += 1
            continue
        return {"blocks": blocks, "margin": m, "label": int(unstable), "n": n,
                "disp": disp, "discarded_disagreements": disagreements}
    return None


def make_counterfactual_pair(sim, n, rng, max_tries=400):
    """A stable tower and a copy with ONE block shifted so that it falls."""
    for _ in range(max_tries):
        s = make_scene(sim, n, rng, label=0, bin_idx=0)
        if s is None:
            continue
        j = int(rng.integers(1, n))
        for sign in rng.permutation([-1, 1]):
            for step in range(1, 13):
                delta = sign * 0.005 * step
                blocks2 = [dict(b) for b in s["blocks"]]
                blocks2[j]["x"] += delta
                m2 = analytic_margin(blocks2)
                if m2 < -0.004:
                    unstable, disp = sim.rollout(blocks2)
                    if unstable:
                        return s, {"blocks": blocks2, "margin": m2, "label": 1, "n": n,
                                   "disp": disp, "shifted_level": j, "shift": float(delta)}
                    break
    return None


def save_scene(path_prefix, scene, sim, rng, size=128, view=None):
    blocks = scene["blocks"]
    colors = random_colors(len(blocks), rng)
    ground = [rng.uniform(0.7, 0.9)] * 3
    view = view or (float(rng.uniform(-12, 12)), float(rng.uniform(-6, 6)),
                    float(rng.uniform(0.9, 1.15)))
    img = sim.render(blocks, colors, ground, size, view[0] + 0.0, view[1], view[2])
    return img, to_state(blocks)


if __name__ == "__main__":
    s = Sim()
    rng = np.random.default_rng(0)
    sc = make_scene(s, 4, rng, label=1)
    print(json.dumps({k: v for k, v in sc.items() if k != "blocks"}, indent=1))
