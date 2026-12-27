"""Task B: gear-train rotation direction.

A tree of n meshed gears. The input gear turns clockwise (marked with an
arrow); the query gear is marked "?". Meshed gears turn in opposite
directions, so the query turns clockwise iff its tree distance to the input
gear is even.  Label: 0 = clockwise, 1 = counter-clockwise.
"""
import colorsys
import math

import numpy as np
from PIL import Image, ImageDraw

SS = 3  # supersampling factor for anti-aliasing


def _tree_layout(n, rng, max_tries=500):
    for _ in range(max_tries):
        radii = [float(rng.uniform(0.8, 1.5)) for _ in range(n)]
        pos = [np.array([0.0, 0.0])]
        parent = [-1]
        ok = True
        for i in range(1, n):
            placed = False
            for _ in range(60):
                g = int(rng.integers(0, i))
                if sum(1 for q in parent if q == g) >= 3:
                    continue
                ang = float(rng.uniform(0, 2 * math.pi))
                d = radii[g] + radii[i]
                c = pos[g] + d * np.array([math.cos(ang), math.sin(ang)])
                if all(np.linalg.norm(c - pos[k]) >= radii[k] + radii[i] + 0.12
                       for k in range(i) if k != g):
                    pos.append(c)
                    parent.append(g)
                    placed = True
                    break
            if not placed:
                ok = False
                break
        if ok:
            return radii, pos, parent
    return None


def _distances(parent, src):
    n = len(parent)
    adj = [[] for _ in range(n)]
    for i, q in enumerate(parent):
        if q >= 0:
            adj[i].append(q)
            adj[q].append(i)
    dist = [-1] * n
    dist[src] = 0
    queue = [src]
    while queue:
        u = queue.pop(0)
        for v in adj[u]:
            if dist[v] < 0:
                dist[v] = dist[u] + 1
                queue.append(v)
    return dist, adj


def make_scene(n, rng, label=None):
    """Return a scene dict. label: 0 clockwise, 1 counter-clockwise, None random."""
    for _ in range(500):
        lay = _tree_layout(n, rng)
        if lay is None:
            continue
        radii, pos, parent = lay
        a, q = (int(v) for v in rng.choice(n, 2, replace=False))
        dist, adj = _distances(parent, a)
        lab = dist[q] % 2  # even -> clockwise (0), odd -> counter-clockwise (1)
        if label is not None and lab != label:
            continue
        if dist[q] < 1:
            continue
        edges = sorted({tuple(sorted((i, parent[i]))) for i in range(1, n)})
        return {"n": n, "radii": radii, "pos": [p.tolist() for p in pos], "edges": edges,
                "input": a, "query": q, "label": int(lab), "path_len": int(dist[q])}
    return None


def to_state(sc):
    return {"gears": [{"id": i, "x": round(sc["pos"][i][0], 3), "y": round(sc["pos"][i][1], 3),
                       "radius": round(sc["radii"][i], 3)} for i in range(sc["n"])],
            "meshed_pairs": [list(e) for e in sc["edges"]],
            "input_gear": sc["input"], "input_gear_direction": "clockwise",
            "query_gear": sc["query"]}


def render(sc, rng, size=256):
    S = size * SS
    img = Image.new("RGB", (S, S), (245, 245, 240))
    d = ImageDraw.Draw(img)
    pos = np.array(sc["pos"])
    rad = np.array(sc["radii"])
    lo = (pos - rad[:, None]).min(0) - 0.25
    hi = (pos + rad[:, None]).max(0) + 0.25
    scale = S / max(hi - lo)
    off = (S - (hi - lo) * scale) / 2

    def tp(pt):
        return ((pt[0] - lo[0]) * scale + off[0], (pt[1] - lo[1]) * scale + off[1])

    hues = rng.uniform(0, 1, sc["n"])
    for i in range(sc["n"]):
        r = rad[i]
        teeth = max(8, int(round(r * 12)))
        phase = rng.uniform(0, 2 * math.pi)
        pts = []
        for t in range(teeth * 2):
            a = phase + math.pi * t / teeth
            rr = r + 0.07 if t % 2 == 0 else r - 0.07
            pts.append(tp(pos[i] + rr * np.array([math.cos(a), math.sin(a)])))
        col = tuple(int(255 * c) for c in colorsys.hsv_to_rgb(hues[i], 0.35, 0.92))
        outline = (200, 0, 0) if i == sc["query"] else (60, 60, 60)
        d.polygon(pts, fill=col, outline=outline)
        cx, cy = tp(pos[i])
        d.ellipse([cx - 0.12 * r * scale, cy - 0.12 * r * scale,
                   cx + 0.12 * r * scale, cy + 0.12 * r * scale], fill=(60, 60, 60))
        if i == sc["query"]:
            d.ellipse([cx - 0.99 * r * scale, cy - 0.99 * r * scale,
                       cx + 0.99 * r * scale, cy + 0.99 * r * scale],
                      outline=(200, 0, 0), width=3 * SS)
            d.text((cx - 4 * SS, cy - 14 * SS), "?", fill=(200, 0, 0))
        if i == sc["input"]:
            # clockwise arrow drawn as an arc + arrow head (screen coords: y down)
            rr = 0.55 * r * scale
            start, end = 200, 340  # degrees; PIL angles increase clockwise on screen
            d.arc([cx - rr, cy - rr, cx + rr, cy + rr], start, end, fill=(0, 0, 160),
                  width=4 * SS)
            ea = math.radians(end)
            tip = (cx + rr * math.cos(ea), cy + rr * math.sin(ea))
            tdir = (-math.sin(ea), math.cos(ea))  # clockwise tangent on screen
            nrm = (math.cos(ea), math.sin(ea))
            L = 0.22 * rr
            head = [(tip[0] + tdir[0] * L, tip[1] + tdir[1] * L),
                    (tip[0] + nrm[0] * L * 0.7, tip[1] + nrm[1] * L * 0.7),
                    (tip[0] - nrm[0] * L * 0.7, tip[1] - nrm[1] * L * 0.7)]
            d.polygon(head, fill=(0, 0, 160))
            d.text((cx - 6 * SS, cy + 0.2 * rr), "IN", fill=(0, 0, 160))
    return np.asarray(img.resize((size, size), Image.LANCZOS))
