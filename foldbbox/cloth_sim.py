"""Live cloth: takes a folded packet as drawn by the exact fold, loosens it and lets it settle as soft cloth.

A small Warp solver made for a stack of layers, fast enough to watch (Newton VBD needs about half a second per step
on such a packet, see cloth_settle.py). Every substep:
  1. gravity against air drag, which sets how fast the layers sink;
  2. cloth elasticity: a point follows its four neighbours. Only the folds keep their bend, plus light creases;
     everywhere else the sheet wants to be flat, so it bridges hollows and does not stretch into them;
  3. the board's panels are kept rigid;
  4. contact: in every column the layers keep their order and thickness. The weight above flattens a layer,
     the table and the layers below carry it.
Points shift sideways by a millimetre or so only, so who lies on whom is worked out once, at the start.
The creases are random, not predicted: they show how cloth looks, the exact fold gives the size.
"""
from __future__ import annotations

import numpy as np
import warp as wp

GRAVITY = 9810.0            # mm/s^2
DT = 1.0 / 240.0
SINK = 22.0                 # mm/s: speed at which a loose layer sinks while the air escapes
LOOSE = 0.45                # extra height at the start, as a share of the packet's height
CREASE = 1.6                # mm: height of the creases in the top layer
BURIED = 0.6                # share of the creases left per layer lying on top: the weight irons them out
DRIFT = 0.7                 # mm: sideways unevenness of the layers
YIELD = 0.25                # how hard a creased layer resists, in layers of weight on top of it
ELASTIC = 0.45              # share of the neighbours' movement taken over per pass
PASSES = 14
WRINKLE = (0.0, 8.0)        # mm, range of the wrinkle height
ELASTICITY = (0.0, 30.0)    # %, how far the cloth gives under the pull of folding
RECOIL = 0.5                # s, in which stretched cloth shrinks back
REF_KPA = 1.0               # the thickness typed in is the one a thickness gauge gives, at about 1 kPa
LAYER_KPA = 0.0015          # weight of one layer of sheet, 150 g/m^2
RECOVER = 0.7               # share of the squeezed-out thickness that comes back when the press is lifted
PRESS = (0.0, 20.0)         # kPa, range of the press
STILL = 0.25                # mm/s: settled once 99.9 % of points move slower than this


@wp.kernel
def k_predict(x: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3), x0: wp.array(dtype=wp.vec3),
              dt: float, keep: float):
    t = wp.tid()
    x0[t] = x[t]
    u = (v[t] + wp.vec3(0.0, 0.0, -GRAVITY * dt)) * keep
    x[t] = x[t] + u * dt


@wp.kernel
def k_elastic(x: wp.array(dtype=wp.vec3), curl: wp.array(dtype=wp.vec3), out: wp.array(dtype=wp.vec3),
              nx: int, ny: int, k: float):
    i, j = wp.tid()
    t = i * ny + j
    s = wp.vec3(0.0, 0.0, 0.0)
    n = 0.0
    if i > 0:
        s += x[t - ny]
        n += 1.0
    if i < nx - 1:
        s += x[t + ny]
        n += 1.0
    if j > 0:
        s += x[t - 1]
        n += 1.0
    if j < ny - 1:
        s += x[t + 1]
        n += 1.0
    out[t] = x[t] + (s / wp.max(n, 1.0) - x[t] - curl[t]) * k


@wp.kernel
def k_copy(a: wp.array(dtype=wp.vec3), b: wp.array(dtype=wp.vec3)):
    t = wp.tid()
    b[t] = a[t]


@wp.kernel
def k_panel_sum(x: wp.array(dtype=wp.vec3), rest: wp.array(dtype=wp.vec3), ids: wp.array(dtype=int),
                panel: wp.array(dtype=int), mid: wp.array(dtype=wp.vec2), s: wp.array(dtype=wp.vec3)):
    q = wp.tid()
    t = ids[q]
    p = panel[q]
    d = x[t][2] - rest[t][2]
    wp.atomic_add(s, p, wp.vec3(d, d * (rest[t][0] - mid[p][0]), d * (rest[t][1] - mid[p][1])))


@wp.kernel
def k_panel_set(x: wp.array(dtype=wp.vec3), rest: wp.array(dtype=wp.vec3), ids: wp.array(dtype=int),
                panel: wp.array(dtype=int), mid: wp.array(dtype=wp.vec2), inv: wp.array(dtype=wp.mat33),
                s: wp.array(dtype=wp.vec3)):
    q = wp.tid()
    t = ids[q]
    p = panel[q]
    f = inv[p] * s[p]                   # best-fitting plate: its shift and two tilts
    x[t] = wp.vec3(rest[t][0], rest[t][1],
                   rest[t][2] + f[0] + f[1] * (rest[t][0] - mid[p][0]) + f[2] * (rest[t][1] - mid[p][1]))


@wp.kernel
def k_columns(x: wp.array(dtype=wp.vec3), order: wp.array(dtype=int), start: wp.array(dtype=int),
              gap: wp.array(dtype=float), hold: wp.array(dtype=float), push: float):
    c = wp.tid()
    a = start[c]
    b = start[c + 1]
    top = order[b - 1]                  # the press pushes on the top layer
    x[top] = x[top] - wp.vec3(0.0, 0.0, push * hold[b - 1])
    for r in range(b - 1 - a):          # from the top: the layers above press this one flat
        q = b - 2 - r
        t = order[q]
        over = x[t][2] + gap[q + 1] - x[order[q + 1]][2]
        if over > 0.0:
            above = float(b - 1 - q)
            x[t] = x[t] - wp.vec3(0.0, 0.0, over * hold[q] * above / (above + YIELD))
    low = float(0.0)
    for q in range(a, b):               # from the table: nothing sinks into what is under it
        t = order[q]
        low = low + gap[q]
        if x[t][2] < low:
            x[t] = wp.vec3(x[t][0], x[t][1], low)
        low = x[t][2]


@wp.func
def thin(kpa: float, soft: float):
    """Thickness of a layer under pressure / its thickness at REF_KPA. Van Wyk: the soft part of the thickness goes
    with 1 / pressure^(1/3), the rest is solid fibre and stays."""
    return 1.0 - soft + soft * wp.pow((REF_KPA + 0.02) / (kpa + 0.02), 1.0 / 3.0)


@wp.kernel
def k_gap(first: wp.array(dtype=wp.vec3), over: wp.array(dtype=float), press: float, peak: float, soft: float,
          gap: wp.array(dtype=float), air: float):
    """first: gap at REF_KPA, share of it that is cloth of this layer, share that is cloth of the layer below.
    air: what is left of the thickness when a sleeve presses the air out, else 1."""
    q = wp.tid()
    g = first[q]
    own = over[q] * LAYER_KPA
    a = thin(peak + own, soft)
    r = a + RECOVER * (thin(press + own, soft) - a)
    if press >= peak:
        r = thin(press + own, soft)
    r = r * air
    gap[q] = g[0] * (1.0 + (g[1] + g[2]) * (r - 1.0))


@wp.kernel
def k_shift(x: wp.array(dtype=wp.vec3), d: wp.array(dtype=wp.vec3), share: float):
    t = wp.tid()
    x[t] = x[t] + d[t] * share


@wp.kernel
def k_ends(x: wp.array(dtype=wp.vec3), nc: int, ends: wp.array(dtype=float)):
    """Lowest x, y, z, then highest x, y and highest z of the cloth and of the board."""
    t = wp.tid()
    p = x[t]
    for k in range(3):
        wp.atomic_min(ends, k, p[k])
    wp.atomic_max(ends, 3, p[0])
    wp.atomic_max(ends, 4, p[1])
    if t < nc:
        wp.atomic_max(ends, 5, p[2])
    else:
        wp.atomic_max(ends, 6, p[2])


@wp.kernel
def k_mid(x: wp.array(dtype=wp.vec3), exact: wp.array(dtype=wp.vec3), ny: int, ai: wp.array(dtype=float),
          aj: wp.array(dtype=float), smooth: wp.array2d(dtype=wp.vec3), out: wp.array2d(dtype=wp.vec3)):
    """The smooth drawing surface of the exact fold, moved by the movement of the simulated points (metres)."""
    a, b = wp.tid()
    i, j = int(ai[a]), int(aj[b])
    u, v = ai[a] - float(i), aj[b] - float(j)
    t = i * ny + j
    ti = t
    if u > 0.0:
        ti = t + ny
    dj = 0
    if v > 0.0:
        dj = 1
    d = (x[t] - exact[t]) * ((1.0 - u) * (1.0 - v)) + (x[ti] - exact[ti]) * (u * (1.0 - v))
    d += (x[t + dj] - exact[t + dj]) * ((1.0 - u) * v) + (x[ti + dj] - exact[ti + dj]) * (u * v)
    out[a, b] = (smooth[a, b] + d) * 0.001


@wp.kernel
def k_faces(m: wp.array2d(dtype=wp.vec3), half: float, n: int, vert: wp.array(dtype=wp.vec3),
            nrm: wp.array(dtype=wp.vec3)):
    """Top and underside of the sheet around its middle surface."""
    a, b = wp.tid()
    na, nb = m.shape[0], m.shape[1]
    da = m[wp.min(a + 1, na - 1), b] - m[wp.max(a - 1, 0), b]
    db = m[a, wp.min(b + 1, nb - 1)] - m[a, wp.max(b - 1, 0)]
    w = wp.normalize(wp.cross(da, db))
    t = a * nb + b
    vert[t] = m[a, b] + w * half
    vert[n + t] = m[a, b] - w * half
    nrm[t] = w
    nrm[n + t] = -w


@wp.kernel
def k_rim(rim: wp.array(dtype=int), inner: wp.array(dtype=int), n: int, vert: wp.array(dtype=wp.vec3),
          nrm: wp.array(dtype=wp.vec3)):
    """The cut edge, with its own points so it is shaded as a crisp face."""
    q = wp.tid()
    r = rim.shape[0]
    a, b = rim[q], inner[q]
    vert[2 * n + q] = vert[a]
    vert[2 * n + r + q] = vert[n + a]
    w = wp.normalize(vert[a] + vert[n + a] - vert[b] - vert[n + b])
    nrm[2 * n + q] = w
    nrm[2 * n + r + q] = w


@wp.kernel
def k_velocity(x: wp.array(dtype=wp.vec3), x0: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3), dt: float,
               side: float, vmax: float):
    t = wp.tid()
    u = (x[t] - x0[t]) / dt
    u = wp.vec3(u[0] * side, u[1] * side, u[2])
    n = wp.length(u)
    if n > vmax:
        u = u * (vmax / n)
    v[t] = u


def _waves(i: np.ndarray, j: np.ndarray, rng, count: int, lo: float, hi: float) -> np.ndarray:
    """A smooth random field at the places i, j (mm), about -1..1: `count` waves, lo..hi mm long, in all directions."""
    f = np.zeros(np.broadcast(i, j).shape)
    for _ in range(count):
        a, k = rng.uniform(0, np.pi), 2 * np.pi / np.exp(rng.uniform(np.log(lo), np.log(hi)))
        bend = 0.8 * np.sin((i * np.sin(a) - j * np.cos(a)) * k * 0.23 + rng.uniform(0, 6.28))
        f += np.sin((i * np.cos(a) + j * np.sin(a)) * k + bend + rng.uniform(0, 6.28))
    return f / np.sqrt(0.5 * count) / 1.6


def _turns(P: np.ndarray, flat: np.ndarray, ax: int) -> np.ndarray:
    """Points inside a real fold along the axis: the sheet runs another way after it than before it."""
    Q, f = np.moveaxis(P, ax, 0), np.moveaxis(flat, ax, 0)
    m, at = len(f), np.arange(len(f))[:, None]
    before = np.maximum.accumulate(np.where(f, at, -1), axis=0)
    after = np.minimum.accumulate(np.where(f, at, m)[::-1], axis=0)[::-1]
    G = np.gradient(Q[..., :2], axis=0)
    col = np.arange(f.shape[1])[None, :]
    g0, g1 = G[np.maximum(before - 1, 0), col], G[np.minimum(after + 1, m - 1), col]
    turn = ((g0 * g1).sum(-1) < 0.5 * np.linalg.norm(g0, axis=-1) * np.linalg.norm(g1, axis=-1)) & ~f
    # a wrapped edge has no flat part along its length: use the nearest line of the sheet that has
    known = f | ((before >= 0) & (after < m) & (after - before <= 32))
    w = np.arange(f.shape[1])[None, :]
    lo = np.maximum.accumulate(np.where(known, w, -10 ** 6), axis=1)
    hi = np.minimum.accumulate(np.where(known, w, 10 ** 6)[:, ::-1], axis=1)[:, ::-1]
    near = np.where(w - lo <= hi - w, lo, hi)
    ok = (near >= 0) & (near < f.shape[1])
    turn = np.where(ok, turn[at, np.where(ok, near, 0)], turn)
    return np.moveaxis(turn, 0, ax)


def _parts(free: np.ndarray) -> np.ndarray:
    """Numbers the connected areas of the mask; -1 outside it."""
    lab = np.where(free, np.arange(free.size).reshape(free.shape), -1)
    while True:
        old = lab.copy()
        for ax in (0, 1):
            for way in (1, -1):         # carry the highest number along each unbroken run
                q = np.moveaxis(lab, ax, 0)[::way]
                for i in range(1, len(q)):
                    q[i] = np.where((q[i] >= 0) & (q[i - 1] >= 0), np.maximum(q[i], q[i - 1]), q[i])
        if (lab == old).all():
            return lab


def _curl(P: np.ndarray, flat=None) -> np.ndarray:
    """How far each point of the grid P lies from the middle of its neighbours: the shape the cloth keeps by itself.
    flat: mask of the points outside the folds. With it, only a real fold (the sheet turns back) keeps its bend up or
    down. Steps where the exact fold drops a layer into a hollow are left out: cloth bridges those."""
    total, n = np.zeros_like(P), np.zeros(P.shape[:2] + (1,))
    for ax in (0, 1):
        Q = np.moveaxis(P, ax, 0)
        D = np.diff(Q, axis=0)
        c = np.zeros_like(Q)
        c[:-1] += D
        c[1:] -= D
        if flat is not None:
            turns = np.moveaxis(_turns(P, flat, ax), ax, 0)
            c[..., 2] *= turns
        total += np.moveaxis(c, 0, ax)
        k = np.full((len(Q), 1, 1), 2.0)
        k[0] = k[-1] = 1.0
        n += np.moveaxis(np.broadcast_to(k, Q.shape[:2] + (1,)), 0, ax)
    return total / n


class ClothSim:
    """state: a fold state (pos, board_pos, flat, ...). Call step() once per frame until `settled`."""

    def __init__(self, state: dict, shape, cloth_t: float, board_t: float, res: float, device=None, seed: int = 3,
                 crease: float = CREASE, drift: float = DRIFT, loose: float = LOOSE,
                 elasticity: float = 0.0, soft: float = 0.0, press: float = REF_KPA):
        # the higher the wrinkles, the deeper into the stack they show
        buried = BURIED ** (1.0 / max(crease / CREASE, 1.0) ** 0.7)
        # Elastic cloth: folded while pulled by the share e, then let go. Between two folds it is held by what it is
        # wrapped around and stays stretched, so it is thinner. Past the last fold the end is free and shrinks back.
        # It also gives way sooner under its own weight.
        self.e = e = 0.01 * float(np.clip(elasticity, *ELASTICITY))
        pull = ELASTIC * PASSES / np.sqrt(1.0 + e / 0.03)
        self.passes = int(np.clip(np.ceil(pull / ELASTIC), 2, 40))
        self.pull = pull / self.passes
        self.soft, self.press, self.peak, self.want = float(soft), REF_KPA, REF_KPA, float(np.clip(press, *PRESS))
        self.dev = wp.get_device(device)
        self.shape = nx, ny = tuple(map(int, shape))
        self.cloth_t, self.board_t, self.res = cloth_t, board_t, res
        P = np.asarray(state["pos"], np.float64)
        B = state.get("board_pos")
        B = np.zeros((0, 3)) if B is None else np.asarray(B, np.float64)
        self.nc, self.nb = len(P), len(B)
        self.board_shape = tuple(map(int, state["board_shape"])) if self.nb else (0, 0)
        X = np.concatenate([P, B])
        self.exact = X.copy()
        n = len(X)
        th = np.r_[np.full(self.nc, cloth_t), np.full(self.nb, board_t)]

        # columns: who lies on whom, and how close two neighbours may come (never less than in the exact fold)
        c = np.floor((X[:, :2] - X[:, :2].min(0)) / res + 1e-4).astype(np.int64)
        key = c[:, 0] * (c[:, 1].max() + 1) + c[:, 1]
        back, held = self._recoil(state, P.reshape(nx, ny, 3), board_t)
        if state.get("pile") is not None:
            pile = np.array(state["pile"])
            cells = np.rint(back / res).astype(np.int64)    # ends that shrink back lie on other piles then
            pile[:self.nc] += np.where(pile[:self.nc] >= 0, cells[:, 0] * int(state["pile_dim"]) + cells[:, 1], 0)
            key = np.where(pile >= 0, pile, pile.max() + 1 + np.arange(n))
        order = np.lexsort((X[:, 2], key))
        k, z = key[order], X[order, 2]
        first = np.r_[True, k[1:] != k[:-1]]
        th[:self.nc] *= held
        half = 0.5 * th[order]
        gap = np.where(first, half, half + np.r_[0.0, half[:-1]])
        gap = np.minimum(gap, np.maximum(np.where(first, z, z - np.r_[0.0, z[:-1]]), 0.0)
                         * np.where(order < self.nc, np.r_[held, np.ones(self.nb)][order], 1.0))
        start = np.r_[np.flatnonzero(first), n]
        hold = np.where(order < self.nc, 1.0, 0.0)          # the board is not pressed out of shape

        rng = np.random.default_rng(seed)
        rest = X.copy()
        end = np.repeat(start[1:], np.diff(start))
        over = np.empty(n)
        over[order] = end - 1 - np.arange(n)                # how many layers lie on top of a point
        w = (buried ** over[:self.nc]).reshape(nx, ny)
        for _ in range(3):                                  # fades in smoothly where the sheet goes under
            for ax in (0, 1):
                q = np.pad(w, [(2, 2) if k == ax else (0, 0) for k in (0, 1)], mode="edge")
                w = sum(np.take(q, np.arange(w.shape[ax]) + k, axis=ax) for k in range(5)) / 5
        i, j = np.arange(nx)[:, None] * res, np.arange(ny)[None, :] * res
        rest[:self.nc, 2] += (crease * w * _waves(i, j, rng, 14, 45, 130)).ravel()
        for a in (0, 1):                                    # the same for all layers, so none crosses another
            rest[:self.nc, a] += drift * _waves(X[:self.nc, 0], X[:self.nc, 1], rng, 6, 90, 300)
        x = rest.copy()
        x[:, 2] = X[:, 2] * (1 + loose) + (rest[:, 2] - X[:, 2])
        x[self.nc:, :2] = X[self.nc:, :2]

        self.back = None
        if np.abs(back).max() > 0.0:
            rest[:self.nc, :2] += back
            self.back = np.c_[back, np.zeros(self.nc)]

        def vec(a):
            return wp.array(np.asarray(a, np.float32), dtype=wp.vec3, device=self.dev)
        self.x, self.rest, self.v = vec(x), vec(rest), wp.zeros(n, dtype=wp.vec3, device=self.dev)
        flat = state.get("flat")
        flat = None if flat is None else np.asarray(flat)[:self.nc].reshape(nx, ny) == 1
        self.flat = np.ones((nx, ny), bool) if flat is None else flat
        curl = _curl(P.reshape(nx, ny, 3), flat) + _curl((rest - X)[:self.nc].reshape(nx, ny, 3))
        curl = [curl.reshape(-1, 3)]
        if self.nb:
            bf = state.get("flat")
            bf = None if bf is None else np.asarray(bf)[self.nc:].reshape(self.board_shape) == 1
            curl.append(_curl(B.reshape(*self.board_shape, 3), bf).reshape(-1, 3))
        self.curl = vec(np.concatenate(curl))
        self.back = None if self.back is None else vec(self.back)
        self._ends = wp.zeros(7, dtype=float, device=self.dev)
        self.x0, self.tmp = wp.zeros_like(self.x), wp.zeros_like(self.x)
        self.order = wp.array(order.astype(np.int32), dtype=int, device=self.dev)
        self.start = wp.array(start.astype(np.int32), dtype=int, device=self.dev)
        self.gap = wp.array(gap.astype(np.float32), dtype=float, device=self.dev)
        cloth = np.where(order < self.nc, half, 0.0)
        below = np.where(first, 0.0, np.r_[0.0, cloth[:-1]])
        full = np.maximum(half + np.where(first, 0.0, np.r_[0.0, half[:-1]]), 1e-9)
        self.first = vec(np.stack([gap, cloth / full, below / full], 1))
        self.over = wp.array(over[order].astype(np.float32), dtype=float, device=self.dev)
        self.hold = wp.array(hold.astype(np.float32), dtype=float, device=self.dev)
        self._panels(state, X)
        self.until = 0.5 if self.back is None else RECOIL + 0.3            # s of cloth time it moves at least
        self.time, self.settled, self.speed = 0.0, False, float("nan")

    def _recoil(self, state, P, board_t):
        """Sideways way back of every point (mm) and the thickness that stays, both from the elasticity."""
        back, held = np.zeros(P.shape[:2] + (2,)), np.ones(P.shape[:2])
        if self.e > 0.0 and state.get("b_axis") is not None:
            from bends import Bends
            folds = Bends(state, self.shape, self.cloth_t, board_t, self.res).parts["cloth"][0]
            for ax in (0, 1):
                if not folds[ax]:                           # never folded this way, so never pulled this way
                    continue
                Q, B, H = np.moveaxis(P, ax, 0), np.moveaxis(back, ax, 0), np.moveaxis(held, ax, 0)
                lo, hi = min(f["a"] for f in folds[ax]), max(f["b"] for f in folds[ax])
                for rows, at in ((slice(0, lo), lo), (slice(hi + 1, None), hi)):
                    B[rows, :, ax] = (np.median(Q[at, :, ax]) - Q[rows, :, ax]) * self.e / (1.0 + self.e)
                H[lo:hi + 1] /= np.sqrt(1.0 + self.e)       # half of the thinning for each direction it is held in
        return back.reshape(-1, 2), held.ravel()

    def _panels(self, state, X):
        """The board's flat parts: each one moves as a rigid plate."""
        self.np_ = 0
        if not self.nb:
            return
        B, flat = X[self.nc:].reshape(*self.board_shape, 3), state.get("flat")
        flat = np.ones(self.nb, bool) if flat is None else np.asarray(flat)[self.nc:] == 1
        flat = flat.reshape(self.board_shape)
        part = _parts(~(_turns(B, flat, 0) | _turns(B, flat, 1))).ravel()   # hinged at real folds only
        ids = self.nc + np.flatnonzero(part >= 0)
        if not len(ids):
            return
        level, panel = np.unique(part[ids - self.nc], return_inverse=True)
        self.np_ = len(level)
        rest = X.copy()
        for q in range(self.np_):
            rest[ids[panel == q], 2] = np.median(X[ids[panel == q], 2])
        self.rest = wp.array(rest.astype(np.float32), dtype=wp.vec3, device=self.dev)
        mid = np.stack([[X[ids[panel == p], a].mean() for a in (0, 1)] for p in range(self.np_)])
        inv = []
        for p in range(self.np_):
            q = X[ids[panel == p], :2] - mid[p]
            A = np.c_[np.ones(len(q)), q]
            wide = np.ptp(q, axis=0) > 4 * self.res         # a narrow strip cannot tell its tilt
            A[:, 1:] *= wide
            inv.append(np.linalg.pinv(A.T @ A, rcond=1e-9))
        self.p_ids = wp.array(ids.astype(np.int32), dtype=int, device=self.dev)
        self.p_id = wp.array(panel.astype(np.int32), dtype=int, device=self.dev)
        self.p_mid = wp.array(mid.astype(np.float32), dtype=wp.vec2, device=self.dev)
        self.p_inv = wp.array(np.array(inv, np.float32), dtype=wp.mat33, device=self.dev)
        self.p_sum = wp.zeros(self.np_, dtype=wp.vec3, device=self.dev)

    def _elastic(self, base: int, n: int, shape, k: float, passes: int):
        a, b, r = self.x[base:base + n], self.tmp[base:base + n], self.curl[base:base + n]
        for _ in range(passes):
            wp.launch(k_elastic, shape, [a, r, b, shape[0], shape[1], k], device=self.dev)
            a, b = b, a
        if passes % 2:
            wp.copy(b, a)

    air = air_now = 1.0         # see k_gap

    def _ceiling(self):
        """For a pack in a sleeve, see fitted_fold.py."""

    def _together(self):
        """For meshes whose layers do not lie in straight columns, see fitted_fold.py."""

    def step(self, substeps: int = 4):
        if self.settled:
            return
        keep = SINK / (SINK + GRAVITY * DT)
        n = self.nc + self.nb
        for _ in range(substeps):
            if self.want != self.press or self.time == 0.0 or self.air != self.air_now:
                self.air_now = self.air
                # the press comes down or lifts over about half a second
                move = max(0.03 * abs(self.want - self.press), 0.02)
                self.press += float(np.clip(self.want - self.press, -move, move))
                self.peak = max(self.peak, self.press)
                wp.launch(k_gap, len(self.over), [self.first, self.over, self.press, self.peak, self.soft, self.gap,
                                                      self.air],
                          device=self.dev)
            wp.launch(k_predict, n, [self.x, self.v, self.x0, DT, keep], device=self.dev)
            self._elastic(0, self.nc, self.shape, self.pull, self.passes)
            if self.nb:
                self._elastic(self.nc, self.nb, self.board_shape, 0.9, 4)
            if self.np_:
                self.p_sum.zero_()
                wp.launch(k_panel_sum, len(self.p_ids), [self.x, self.rest, self.p_ids, self.p_id, self.p_mid,
                                                         self.p_sum], device=self.dev)
                wp.launch(k_panel_set, len(self.p_ids), [self.x, self.rest, self.p_ids, self.p_id, self.p_mid,
                                                         self.p_inv, self.p_sum], device=self.dev)
            wp.launch(k_columns, len(self.start) - 1, [self.x, self.order, self.start, self.gap, self.hold,
                                                         SINK * DT * min(4.0 * max(self.press - REF_KPA, 0.0), 40.0)],
                      device=self.dev)
            self._ceiling()
            self._together()
            wp.launch(k_velocity, n, [self.x, self.x0, self.v, DT, 0.6, 400.0], device=self.dev)
            if self.back is not None and self.time < RECOIL:
                wp.launch(k_shift, self.nc, [self.x, self.back, DT / RECOIL], device=self.dev)
            self.time += DT

    def thickness(self) -> float:
        """Thickness of a layer near the top now / the thickness typed in."""
        def thin_(p):
            return 1.0 - self.soft + self.soft * ((REF_KPA + 0.02) / (p + 0.02)) ** (1.0 / 3.0)
        a = thin_(self.peak)
        return (a + (RECOVER if self.press < self.peak else 1.0) * (thin_(self.press) - a)) / (1.0 + self.e)

    def set_press(self, kpa: float):
        """Presses harder or lets go; the cloth starts moving again."""
        self.want = float(np.clip(kpa, *PRESS))
        self.settled, self.until = False, self.time + 0.5

    def check(self) -> bool:
        """Reads the speed back (a few ms). True once the cloth has come to rest, or after 12 s of cloth time."""
        v = np.linalg.norm(self.v.numpy(), axis=1)
        self.speed = float(np.percentile(v, 99.9))
        self.settled = self.time > self.until and self.want == self.press and \
            (self.speed < STILL or self.time > self.until + 11.5)
        return self.settled

    def stretch(self, x=None) -> float:
        """How much longer the cloth between the folds is than the flat sheet: 99.9th percentile over 5 cells."""
        P = (self.x.numpy() if x is None else x)[:self.nc].reshape(*self.shape, 3)
        worst = 1.0
        for a in (0, 1):
            r = np.moveaxis(np.linalg.norm(np.diff(P, axis=a), axis=2) / self.res, a, 0)
            f = np.moveaxis(~_turns(self.exact[:self.nc].reshape(P.shape), self.flat, a), a, 0)
            n = len(r) - 4
            r = np.stack([r[k:n + k] for k in range(5)]).mean(0)
            worst = max(worst, float(np.percentile(r[np.all([f[k:n + k] for k in range(6)], axis=0)], 99.9)))
        return worst - 1.0

    def extents(self) -> list[float]:
        """[x0, x1, y0, y1, height] in mm, cloth and board thickness included."""
        e = 0.5 * self.cloth_t
        self._ends.assign(np.array([1e9] * 3 + [-1e9] * 4, np.float32))
        wp.launch(k_ends, len(self.x), [self.x, self.nc, self._ends], device=self.dev)
        x0, y0, _, x1, y1, z, zb = map(float, self._ends.numpy())
        return [x0 - e, x1 + e, y0 - e, y1 + e, max(z + e, zb + 0.5 * self.board_t)]


def bridge(state: dict, shape, cloth_t: float, board_t: float, res: float, device=None) -> dict:
    """The exact fold with layers spanning the hollows it dropped them into. Only heights inside the packet change:
    the outline, the order of the layers and the size stay. A state without such steps comes back as it is."""
    flat = state.get("flat")
    if flat is None:
        return state
    nx, ny = tuple(map(int, shape))
    n = nx * ny
    P = np.asarray(state["pos"], np.float64)
    Z, f = P[:, 2].reshape(nx, ny), np.asarray(flat)[:n].reshape(nx, ny) == 1
    # one layer or board thickness is an ordinary edge to lie over, more is a hollow
    if all(not (np.abs(np.diff(Z, axis=a))[f[1:] & f[:-1] if a == 0 else f[:, 1:] & f[:, :-1]]
                > 1.5 * max(cloth_t, board_t)).any() for a in (0, 1)):
        return state
    s = ClothSim(state, shape, cloth_t, board_t, res, device, crease=0.0, drift=0.0, loose=0.0)
    while not s.settled:
        s.step(10)
        s.check()
    z, h = s.x.numpy()[:, 2].astype(np.float64), state["bbox_extents_mm"][4]
    out = dict(state)
    P = P.copy()
    P[:, 2] = np.clip(z[:n], 0.5 * cloth_t, h - 0.5 * cloth_t)
    out["pos"] = P.astype(np.float32)
    if s.nb:
        B = np.array(state["board_pos"], np.float64)
        B[:, 2] = np.clip(z[n:], 0.5 * board_t, h - 0.5 * board_t)
        out["board_pos"] = B.astype(np.float32)
    return out
