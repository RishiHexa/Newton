"""Folds drawn so that layers never cross.

The engine keeps a fold as a few grid cells, each placed when that fold was made. Later folds, pressing and cloth
settling move the two layers a fold joins, so curves drawn through those cells can cut through each other.
Here a fold is always built from its two layers: a half ellipse between them. All folds at one edge of the packet have
the same ratio of depth to height and start on the same line. They are then half circles stretched alike, so a fold
inside another one stays inside it. How far the outermost one sticks out is the engine's, so the size is unchanged.
"""
from __future__ import annotations

import numpy as np
import warp as wp


@wp.struct
class Axis:
    a: wp.array(dtype=int)          # row on the flat layer before the fold, and after it
    b: wp.array(dtype=int)
    t: wp.array(dtype=float)        # way along the fold, 0..1
    side: wp.array(dtype=float)     # +1: the fold points to larger coordinates
    line: wp.array(dtype=float)     # where the folds of this edge start, mm
    c: wp.array(dtype=float)        # depth / half height


@wp.kernel
def k_bend(m: wp.array2d(dtype=wp.vec3), base: wp.array2d(dtype=wp.vec3), mode: wp.array2d(dtype=int), now: int, axis: int, x: Axis, unit: float,
           squeeze: float):
    i, j = wp.tid()
    if mode[i, j] != now:
        return
    r = i
    if axis == 1:
        r = j
    if axis == 0:
        p, q = m[x.a[r], j], m[x.b[r], j]
        moved = p + q - (base[x.a[r], j] + base[x.b[r], j]) * unit
    else:
        p, q = m[i, x.a[r]], m[i, x.b[r]]
        moved = p + q - (base[i, x.a[r]] + base[i, x.b[r]]) * unit
    s = x.side[r]
    half = 0.5 * wp.abs(q[2] - p[2])
    deep = x.c[r] * half * squeeze
    e = x.line[r] * unit + 0.5 * moved[axis]    # goes along when the cloth shifts sideways
    l0, l1 = wp.abs(e - p[axis]), wp.abs(e - q[axis])
    arc = 0.5 * wp.pi * (half + deep) + 1.0e-9
    d = x.t[r] * (l0 + arc + l1)
    o = p * (1.0 - x.t[r]) + q * x.t[r]
    if d < l0:
        u, z = p[axis] + wp.sign(e - p[axis]) * d, p[2]
    elif d > l0 + arc:
        u, z = q[axis] + wp.sign(e - q[axis]) * (l0 + arc + l1 - d), q[2]
    else:
        f = wp.pi * (d - l0) / arc
        u = e + s * deep * wp.sin(f)
        z = 0.5 * (p[2] + q[2]) + 0.5 * (p[2] - q[2]) * wp.cos(f)
    if axis == 0:
        m[i, j] = wp.vec3(u, o[1], z)
    else:
        m[i, j] = wp.vec3(o[0], u, z)


def _runs(bent: np.ndarray):
    """(first, last) row of every fold with a flat row next to it. A sheet that ends inside a fold has it on
    one side only."""
    e = np.flatnonzero(np.diff(np.r_[0, bent.astype(int), 0]))
    for a, b in zip(e[::2], e[1::2]):
        if a > 0 or b < len(bent):
            yield int(a), int(b) - 1


class Bends:
    """The folds of one state, for its cloth ("cloth") and its board ("board")."""

    def __init__(self, st: dict, shape, cloth_t: float, board_t: float, res: float):
        self.ok = st.get("b_axis") is not None
        if not self.ok:
            return
        n = int(np.prod([int(v) for v in shape]))
        x0, x1, y0, y1, _ = st["bbox_extents_mm"]
        self.parts, folds = {}, []
        for name, P, sh, sl, t in (("cloth", st["pos"], shape, slice(0, n), cloth_t),
                                   ("board", st.get("board_pos"), st.get("board_shape"), slice(n, None), board_t)):
            if P is None or not len(P):
                continue
            sh = tuple(int(v) for v in sh)
            P = np.asarray(P, np.float64).reshape(*sh, 3)
            ax = np.asarray(st["b_axis"])[sl].reshape(sh)
            pile = np.asarray(st["pile"])[sl].reshape(sh)
            mine = [[], []]
            for axis in (0, 1):
                A, Q = (np.moveaxis(v, axis, 0) for v in (ax, P))
                hit = A == axis                             # a fold runs right across the sheet
                bent = hit.any(1)
                clean = ~(np.moveaxis(ax, axis, 0) == 1 - axis)
                L = np.moveaxis(pile, axis, 0)              # sharp folds have no cell of their own
                same = (L[1:] == L[:-1]) & (L[1:] >= 0)
                for r in np.flatnonzero(same.any(1)):
                    use = same[r]
                    at = float(np.median(Q[r][use][:, axis]))
                    back = Q[max(r - 1, 0)][use][:, axis] if r else Q[min(r + 2, len(Q) - 1)][use][:, axis]
                    side = 1.0 if at >= np.median(back) else -1.0
                    f = dict(a=r, b=r + 1, first=r, last=r + 1, sa=at, sb=at, side=side, axis=axis, t=t,
                             edge=side * at, far=side * at + 0.5 * (res - t),
                             half=0.5 * float(np.abs(Q[r][use][:, 2] - Q[r + 1][use][:, 2]).max()))
                    mine[axis].append(f)
                    folds.append(f)
                for a, b in _runs(bent):
                    lo, hi = a - 1, b + 1                   # the flat rows
                    if a == 0 or hi == len(Q):
                        lo = hi = hi if a == 0 else lo
                    use = clean[lo] & clean[hi]
                    if not use.any():
                        continue
                    sa, sb = (float(np.median(Q[r][use][:, axis])) for r in (lo, hi))
                    if abs(sa - sb) > 2.5 * res:            # two folds with nothing flat between them
                        continue
                    mid = Q[a:b + 1][hit[a:b + 1]][:, axis]
                    side = 1.0 if np.median(mid) >= 0.5 * (sa + sb) else -1.0
                    f = dict(a=lo, b=hi, first=a - 1, last=b + 1, sa=sa, sb=sb, side=side, axis=axis, t=t, edge=max(side * sa, side * sb),
                             far=float((side * mid).max()),
                             half=0.5 * float(np.abs(Q[lo][use][:, 2] - Q[hi][use][:, 2]).max()))
                    mine[axis].append(f)
                    folds.append(f)
            self.parts[name] = (mine, ax)
        for axis in (0, 1):
            lim = ((x0, x1), (y0, y1))[axis]
            for side in (1.0, -1.0):
                fs = sorted((f for f in folds if f["axis"] == axis and f["side"] == side), key=lambda f: f["edge"])
                while fs:                                   # folds that end within a cell or so share one edge
                    k = 1
                    while k < len(fs) and fs[k]["edge"] - fs[k - 1]["edge"] < 1.6 * res:
                        k += 1
                    g, fs = fs[:k], fs[k:]
                    line = g[-1]["edge"]
                    out = side * lim[1 if side > 0 else 0]
                    far = max(f["far"] for f in g)
                    big = max(g, key=lambda f: f["half"])
                    if out - far < 1.5 * res:
                        far = out - 0.5 * big["t"]
                    c = float(np.clip((far - line) / max(big["half"], 1e-6), 0.1, 2.0))
                    for f in g:
                        f.update(c=c, line=side * line)

    def on(self, name: str, where, dev):
        """Prepares the folds for a drawing grid; where: its rows and columns as positions on the engine's grid."""
        if not self.ok or name not in self.parts:
            return None
        folds, ax = self.parts[name]
        inside, axes = [], []
        for axis in (0, 1):
            w = np.asarray(where[axis], np.float64)
            v = {k: np.zeros(len(w), np.int32 if k in "ab" else np.float32) for k in ("a", "b", "t", "side", "line", "c")}
            on = np.zeros(len(w), bool)
            for f in folds[axis]:
                r = (w > f["first"] + 1e-6) & (w < f["last"] - 1e-6)
                on |= r
                v["a"][r], v["b"][r] = np.searchsorted(w, f["a"] - 1e-6), np.searchsorted(w, f["b"] - 1e-6)
                if f["a"] < f["b"]:
                    v["t"][r] = (w[r] - f["a"]) / (f["b"] - f["a"])
                else:                                       # a loose end lies flat, up to the edge
                    v["t"][r] = 0.5 * np.abs(w[r] - f["a"]) / max(np.abs(w[r] - f["a"]).max(), 1e-6)
                for k in ("side", "line", "c"):
                    v[k][r] = f[k]
            inside.append(on)
            s = Axis()
            for k, q in v.items():
                setattr(s, k, wp.array(q, dtype=int if k in "ab" else float, device=dev))
            axes.append(s)
        i, j = (np.clip(np.rint(where[k]).astype(int), 0, ax.shape[k] - 1) for k in (0, 1))
        last = ax[np.ix_(i, j)]                             # where two folds cross, the later one bends the earlier
        A, B = inside[0][:, None], inside[1][None, :]
        mode = np.where(A & ~B, 1, 0) + np.where(B & ~A, 2, 0)
        mode = np.where(A & B, np.where(last == 0, 3, 4), mode).astype(np.int32)
        return axes, wp.array(mode, dtype=int, device=dev)


def apply(m, base, made, unit: float = 1.0, squeeze: float = 1.0):
    """Puts the folds of the drawing grid m in place. base: the grid as folded, before it moved, mm. unit: length of 1 mm in m."""
    if made is None:
        return
    axes, mode = made
    for now, axis in ((1, 0), (2, 1), (3, 0), (4, 1)):
        wp.launch(k_bend, m.shape, [m, base, mode, now, axis, axes[axis], unit, squeeze], device=m.device)
