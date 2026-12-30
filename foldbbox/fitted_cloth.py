#!/usr/bin/env python3
"""
fitted_cloth.py - a fitted sheet as soft cloth: cut, sewn at the corners, elastic in the hem, halved, settled.

The sheet is one mesh: panel, four walls, corners sewn point to point. It starts halved (one end inside the other's)
with its walls leaning in, then the elastic pulls the hem together, gravity lays it down and the layers rest on each
other. The gathers, the round corners and the bowed edges come out of that; nothing is drawn in by hand.

Solver: extended position based dynamics with small steps, on the GPU (Warp). Layers are kept apart by the points of
the mesh, `gap` mm from one another, so the pile is loose and its height is for looks, not a measurement.
The folding is in fitted_fold.py, the window in fold_planner.py.
"""
from __future__ import annotations

import numpy as np
import warp as wp

GRAVITY = 9810.0


@wp.kernel
def k_predict(x: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3), x0: wp.array(dtype=wp.vec3), dt: float, keep: float):
    t = wp.tid()
    x0[t] = x[t]
    v[t] = (v[t] + wp.vec3(0.0, 0.0, -GRAVITY * dt)) * keep
    x[t] = x[t] + v[t] * dt


@wp.kernel
def k_edges(x: wp.array(dtype=wp.vec3), a: wp.array(dtype=int), b: wp.array(dtype=int), rest: wp.array(dtype=float),
            soft: wp.array(dtype=float), push: wp.array(dtype=float), first: int, dt: float):
    e = first + wp.tid()
    i, j = a[e], b[e]
    d = x[j] - x[i]
    n = wp.length(d)
    c = n - rest[e]
    if n < 1.0e-6:
        return
    s = soft[e]
    if c < 0.0:
        s = push[e]             # cloth gives way when pushed together, much less when pulled
        if s < 0.0:
            return
    q = d * (c / n / (2.0 + s / (dt * dt)))
    x[i] = x[i] + q
    x[j] = x[j] - q


@wp.kernel
def k_contact(grid: wp.uint64, x: wp.array(dtype=wp.vec3), x0: wp.array(dtype=wp.vec3), gap: float, mu: float,
              table: float, out: wp.array(dtype=wp.vec3)):
    t = wp.tid()
    p = x[t]
    s = wp.vec3(0.0, 0.0, 0.0)
    n = float(0.0)
    for k in wp.hash_grid_query(grid, p, gap * 1.3):
        if k == t:
            continue
        d = p - x[k]
        r = wp.length(d)
        if r < gap and r > 1.0e-6:
            w = d / r
            deep = gap - r
            q = w * (0.5 * deep)
            u = (p - x0[t]) - (x[k] - x0[k])
            u = u - w * wp.dot(u, w)
            m = wp.length(u)
            if m > 1.0e-9:
                q -= u * (0.5 * wp.min(1.0, mu * deep / m))
            s += q
            n += 1.0
    if n > 0.0:
        s = s / wp.max(1.0, 0.45 * n)
    p = p + s
    low = 0.5 * gap
    if p[2] < low:              # the table
        deep = low - p[2]
        u = wp.vec3(p[0] - x0[t][0], p[1] - x0[t][1], 0.0)
        m = wp.length(u)
        if m > 1.0e-9:
            p = p - u * wp.min(1.0, table * deep / m)
        p = wp.vec3(p[0], p[1], low)
    out[t] = p


@wp.kernel
def k_velocity(x: wp.array(dtype=wp.vec3), x0: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3), dt: float, vmax: float):
    t = wp.tid()
    u = (x[t] - x0[t]) / dt
    n = wp.length(u)
    if n > vmax:
        u = u * (vmax / n)
    v[t] = u


class FittedCloth:
    """w, l, drop: panel and wall height, mm. gather: length the elastic pulls the hem to / its sewn length."""

    def __init__(self, w=1520.0, l=2030.0, drop=350.0, gather=0.28, cell=14.5, gap=11.0, bend=3.0, lean=15.0,
                 friction=0.12, table=0.05, hold=2e-4, crumple=1e-4, elastic=0.0, seed=1, device=None):
        self.w, self.l, self.drop, self.gather, self.gap, self.mu, self.table = w, l, drop, gather, gap, friction, table
        self.dev = wp.get_device(device)
        nl, nw, nd = 2 * round(l / 2 / cell), round(w / cell), round(drop / cell)
        self.n = nl, nw, nd
        cu = np.r_[np.linspace(-drop, 0, nd + 1)[:-1], np.linspace(0, l, nl + 1), np.linspace(l, l + drop, nd + 1)[1:]]
        cv = np.r_[np.linspace(-drop, 0, nd + 1)[:-1], np.linspace(0, w, nw + 1), np.linspace(w, w + drop, nd + 1)[1:]]
        U, V = np.meshgrid(cu, cv, indexing="ij")
        I, J = np.meshgrid(np.arange(len(cu)), np.arange(len(cv)), indexing="ij")
        a0, a1, b0, b1 = nd, nd + nl, nd, nd + nw                       # the panel's rows and columns
        ok = ((I >= a0) & (I <= a1)) | ((J >= b0) & (J <= b1))
        ids = np.where(ok, np.arange(ok.size).reshape(ok.shape), -1)
        for h in range(1, nd + 1):                                      # sewn corners: both edges become one line
            for i, j, p, q in ((a0, b0 - h, a0 - h, b0), (a0, b1 + h, a0 - h, b1),
                               (a1, b0 - h, a1 + h, b0), (a1, b1 + h, a1 + h, b1)):
                ids[p, q] = ids[i, j]
        used, ids2 = np.unique(ids[ok], return_inverse=True)
        idx = np.full(ok.shape, -1)
        idx[ok] = ids2
        self.idx, self.uv = idx, np.c_[U.ravel(), V.ravel()][used]
        P = self._start(U, V, np.radians(lean))
        self.x_start = P.reshape(-1, 3)[used] + np.random.default_rng(seed).normal(0, 1.2, (len(used), 3))

        # faces: all grid cells whose corners exist (the cut-out corners do not)
        c = [idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]]
        cellok = np.ones_like(c[0], bool)
        ci, cj = np.meshgrid(np.arange(len(cu) - 1), np.arange(len(cv) - 1), indexing="ij")
        cellok = ((ci >= a0) & (ci < a1)) | ((cj >= b0) & (cj < b1))
        q = np.stack([k[cellok] for k in c], 1)
        self.faces = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
        P2 = np.stack([U, V], -1)
        k = [P2[:-1, :-1], P2[1:, :-1], P2[1:, 1:], P2[:-1, 1:]]
        q = np.stack([m[cellok] for m in k], 1)
        self._uvf = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])

        e = []                                                         # a, b, rest, soft when pulled, soft when pushed

        def link(A, B, good, rest, soft, push):
            m = good & (A >= 0) & (B >= 0) & (A != B)
            e.append(np.c_[A[m], B[m], np.broadcast_to(rest, A.shape)[m], np.full(m.sum(), soft), np.full(m.sum(), push)])
        # The layers here lie `gap` apart, far more than real cloth, so the tucked-in half would not fit its pocket and
        # would throw a ridge. It is cut that much smaller, growing from nothing at the crease.
        k = 1.3 * gap
        fade = np.clip((cu - 0.5 * l) / 150.0, 0.0, 1.0)[:, None]
        du = (np.diff(cu) * np.where((cu[:-1] >= 0.5 * l) & (cu[:-1] < l - 1e-6), 1.0 - 2.0 * k / l, 1.0))[:, None]
        dv = np.diff(cv)[None, :] * (1.0 - 2.0 * k / w * fade)
        row, col = np.arange(len(cu))[:, None], np.arange(len(cv))[None, :]
        along_u = ((col >= b0) & (col <= b1)) | ((row[:-1] >= a0) & (row[:-1] < a1))
        along_v = ((row >= a0) & (row <= a1)) | ((col[:, :-1] >= b0) & (col[:, :-1] < b1))
        hem_u = np.zeros(along_u.shape, bool)
        hem_u[a0:a1, [0, -1]] = True
        hem_v = np.zeros(along_v.shape, bool)
        hem_v[[0, -1], b0:b1] = True
        link(idx[:-1], idx[1:], along_u & ~hem_u, du, 0.0, crumple)
        link(idx[:, :-1], idx[:, 1:], along_v & ~hem_v, dv, 0.0, crumple)
        diag = np.hypot(du, 0.5 * (dv[:-1] + dv[1:]))
        link(c[0], c[2], cellok, diag, 3e-6, max(3e-5, crumple))
        link(c[1], c[3], cellok, diag, 3e-6, max(3e-5, crumple))
        # bending: points two cells apart want to stay two cells apart. Weak, so the cloth buckles into gathers
        s = 4e-4 / max(bend, 1e-3)
        link(idx[:-2], idx[2:], along_u[:-1] & along_u[1:], np.add(du[:-1], du[1:]), s, s)
        link(idx[:, :-2], idx[:, 2:], along_v[:, :-1] & along_v[:, 1:], np.add(dv[:, :-1], dv[:, 1:]), s, s)
        n0 = sum(map(len, e))
        link(idx[:-1], idx[1:], hem_u, du, elastic, -1.0)                  # the elastic: only pulls
        link(idx[:, :-1], idx[:, 1:], hem_v, dv, elastic, -1.0)
        n1 = sum(map(len, e))
        # both hems are held together while the corners are tucked in: a weak pull from each hem point to its twin
        for A in (idx[a0 + 1:a0 + nl // 2 - 2, 0], idx[a0 + 1:a0 + nl // 2 - 2, -1], idx[0, b0:b1 + 1]):
            B = idx[-1, b0:b1 + 1] if A is not None and len(A) == nw + 1 and A[0] == idx[0, b0] else None
            if B is None:
                col = 0 if A[0] == idx[a0 + 1, 0] else -1
                B = idx[::-1][a0 + 1:a0 + nl // 2 - 2, col]
            link(A, B, np.ones(len(A), bool), 1.1 * gap, hold, -1.0)
        E = np.concatenate(e)
        hem = (np.arange(len(E)) >= n0) & (np.arange(len(E)) < n1)
        self.hem_edges = E[hem][:, :2].astype(int)
        colour = self._colour(E[:, :2].astype(int), len(used))
        o = np.argsort(colour, kind="stable")
        E, self.hem = E[o], np.flatnonzero(hem[o])
        self.start = np.r_[0, np.cumsum(np.bincount(colour))]
        self.rest0 = E[:, 2].copy()

        def arr(v, t=float):
            return wp.array(np.asarray(v, np.int32 if t is int else np.float32), dtype=t, device=self.dev)
        self.a, self.b, self.rest, self.soft, self.push = arr(E[:, 0], int), arr(E[:, 1], int), arr(E[:, 2]), arr(E[:, 3]), arr(E[:, 4])
        self.x = arr(self.x_start, wp.vec3)
        self.v, self.x0, self.tmp = (wp.zeros_like(self.x) for _ in range(3))
        self.grid = wp.HashGrid(96, 128, 12, device=self.dev)
        self.time = 0.0

    def _start(self, U, V, lean):
        """Halved, walls leaning in. The inner half lies in the outer one."""
        w, H, g = self.w, 0.5 * self.l, 1.3 * self.gap
        inner = U > H
        x = np.where(inner, self.l - U, U)                              # < 0: the end wall
        hx, hv = np.maximum(-x, 0.0), np.maximum(-V, 0.0) + np.maximum(V - w, 0.0)
        h, c = np.maximum(hx, hv), np.cos(lean)
        x, y = np.maximum(x, 0.0), np.clip(V, 0.0, w)
        k = np.where(inner, g, 0.0)
        X = x + h * c * (1.0 - x / H) + k * (1.0 - x / H)               # narrower towards the hem, like a tent
        kv = k * np.clip((U - H) / 150.0, 0.0, 1.0)
        Y = y + (h * c + kv) * (1.0 - 2.0 * y / w)
        return np.stack([X, Y, 0.5 * self.gap + k + h * np.sin(lean)], -1)

    @staticmethod
    def _colour(E, n):
        """Edges of one colour share no point, so they can be solved at the same time."""
        colour, left, k = np.full(len(E), -1), np.arange(len(E)), 0
        rng = np.random.default_rng(0)
        while len(left):
            todo, taken = left, np.zeros(n, bool)
            for _ in range(12):
                pr = rng.permutation(len(todo))
                best = np.full(n, len(E) + 1)
                np.minimum.at(best, E[todo, 0], pr)
                np.minimum.at(best, E[todo, 1], pr)
                win = (best[E[todo, 0]] == pr) & (best[E[todo, 1]] == pr)
                colour[todo[win]] = k
                taken[E[todo[win]].ravel()] = True
                todo = todo[~win]
                todo = todo[~taken[E[todo]].any(1)]
                if not len(todo):
                    break
            left, k = np.flatnonzero(colour < 0), k + 1
        return colour

    def reset(self):
        self.x.assign(self.x_start.astype(np.float32))
        self.v.zero_()
        self.time = 0.0

    @property
    def settled(self) -> bool:
        return self.time >= 5.0

    def step(self, substeps=20, dt=1.0 / 1200.0, pull_time=0.7):
        """One picture further, 1/60 s. The elastic pulls first; from 2.6 s the cloth is brought to rest."""
        drag = 2.5 if self.time < 2.6 else 2.5 + 40.0 * min(1.0, (self.time - 2.6) / 1.5)
        ratio = 1.0 + (self.gather - 1.0) * min(1.0, self.time / pull_time)
        rest = self.rest0.copy()
        rest[self.hem] *= ratio
        self.rest.assign(rest.astype(np.float32))
        n = len(self.x)
        for i in range(substeps):
            wp.launch(k_predict, n, [self.x, self.v, self.x0, dt, float(np.exp(-drag * dt))], device=self.dev)
            for s, e in zip(self.start[:-1], self.start[1:]):
                wp.launch(k_edges, int(e - s), [self.x, self.a, self.b, self.rest, self.soft, self.push, int(s), dt], device=self.dev)
            if i % 5 == 0:                      # who is near whom changes slowly
                self.grid.build(self.x, 1.3 * self.gap)
            wp.launch(k_contact, n, [self.grid.id, self.x, self.x0, self.gap, self.mu, self.table, self.tmp], device=self.dev)
            self.x, self.tmp = self.tmp, self.x
            wp.launch(k_velocity, n, [self.x, self.x0, self.v, dt, 2500.0], device=self.dev)
            self.time += dt

    # ------------------------------------------------------------------ what came out
    def parts(self) -> np.ndarray:
        """Per face: 0 outer panel, 1 inner panel, 2 inner wall, 3 outer wall."""
        c = self.uv_faces().mean(1)
        wall = (c[:, 0] < 0) | (c[:, 0] > self.l) | (c[:, 1] < 0) | (c[:, 1] > self.w)
        inner = c[:, 0] > 0.5 * self.l
        return np.select([~wall & ~inner, ~wall, inner], [0, 1, 2], 3)

    def uv_faces(self) -> np.ndarray:
        """Place on the cut cloth of the three corners of every face. Sewn points have two such places."""
        return self._uvf

    def report(self) -> dict:
        x = self.x.numpy().astype(float)
        a, b = self.a.numpy(), self.b.numpy()
        d = np.linalg.norm(x[a] - x[b], axis=1)
        cloth = (self.soft.numpy() == 0.0) & (self.push.numpy() > 0.0)
        h = self.hem_edges
        lo, hi = np.percentile(x, 0.05, axis=0), np.percentile(x, 99.95, axis=0)
        v = np.linalg.norm(self.v.numpy(), axis=1)
        return {"outline_mm": [round(float(q)) for q in (hi - lo)[:2]], "loose_height_mm": round(float(hi[2] + 0.5 * self.gap)),
                "stretch_pct_99": round(100 * float(np.percentile(d[cloth] / self.rest0[cloth], 99) - 1), 2),
                "hem_mm": [round(float(np.linalg.norm(x[h[:, 0]] - x[h[:, 1]], axis=1).sum()) / 2), round(self.w + self.l)],
                "speed_mm_s": round(float(np.percentile(v, 95)), 1)}

