"""
fitted_fold.py - the fitted sheet in fold_plan.py: the same steps as a flat sheet, folded on its own mesh.

The sheet starts halved, one end tucked into the other, with its elastic pulled in: the points come from
fitted_cloth.py. Every fold is then exact geometry on those points, like the flat sheet's: what lies past the line is
turned over a rounded edge and laid on whatever is there, with every wrinkle and layer it has. ClothSim of
cloth_sim.py can then make any step soft cloth (MeshCloth).

Height: layers at that spot x thickness x "Layer looseness", and more where only a few layers lie over each other,
because gathers stand up until enough cloth lies on them (PUFF). That share is chosen to look right, not measured.
"""
from __future__ import annotations

import os

import numpy as np
import warp as wp

import cloth_sim
from cloth_sim import ClothSim
from fitted_cloth import FittedCloth

HERE = os.path.dirname(os.path.abspath(__file__))
STORED = os.path.join(HERE, "fitted_152x203x35.npz")        # the settled 152 x 203 x 35 cm sheet: always the same start
CELL = 10.0             # height map, mm
PUFF, FEW = 4.8, 5.0    # up to FEW layers stand PUFF times higher than they are thick; more layers flatten that
PARTS = ("Outer panel", "Inner panel", "Inner walls", "Outer walls")
_sheets: dict[tuple, tuple[Fine, np.ndarray]] = {}   # settled sheets of this session


class Fine:
    """The settled sheet with every triangle cut into four. Layers lie closer together than the settled mesh is fine:
    its long straight edges would cut through the next layers wherever the cloth goes round a fold."""

    def __init__(self, sheet: FittedCloth, x: np.ndarray):
        f, n, m = sheet.faces, len(x), len(sheet.faces)
        e, at = np.unique(np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1), axis=0,
                          return_inverse=True)
        p, q, r = at.reshape(3, m) + n                      # the new points in the middle of the edges
        a, b, c = f.T
        self.faces = np.concatenate([np.stack(k, 1) for k in ((a, p, r), (p, b, q), (r, q, c), (p, q, r))])
        self.x, self._parts = np.concatenate([x, x[e].mean(1)]), np.tile(sheet.parts(), 4)

    puff = PUFF

    def parts(self) -> np.ndarray:
        return self._parts


class Cases:
    """n pillowcases w x l mm lying on each other. Each is a bag: two layers sewn together on three sides, open at the
    back. Same use as Fine; the parts are the cases."""
    puff = 0.0              # no gathers: the height is that of the layers

    def __init__(self, w: float, l: float, n: int, layer: float, cell: float = 5.0):
        nx, ny = max(8, round(w / cell)) + 1, max(8, round(l / cell)) + 1
        X, Y = np.meshgrid(np.linspace(0, w, nx), np.linspace(0, l, ny), indexing="ij")
        ids = np.arange(nx * ny).reshape(nx, ny)
        sewn = (ids < ny) | (ids >= (nx - 1) * ny) | (ids % ny == 0)
        # the seam lies between the two layers, so they come together over the last cells
        gap = np.minimum(np.minimum(np.minimum(X, w - X), Y) / (2.0 * cell), 1.0)
        new = np.full(ids.shape, -1)
        new[~sewn] = np.arange((~sewn).sum()) + ids.size    # the upper layer has its own points inside the seam only
        new[sewn] = ids[sewn]

        def tris(g):
            q = np.stack([k.ravel() for k in (g[:-1, :-1], g[1:, :-1], g[1:, 1:], g[:-1, 1:])], 1)
            return np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
        low, up = (np.stack([X, Y, layer * (1.0 + k * 0.5 * gap)], -1) for k in (-1, 1))
        case, f = np.concatenate([low.reshape(-1, 3), up[~sewn]]), np.concatenate([tris(ids), tris(new)])
        f = f[~sewn.ravel()[np.minimum(f, ids.size - 1)].all(1) | (f >= ids.size).any(1)]    # the very tip of a corner
        used, f = np.unique(f, return_inverse=True)         # and its point
        case, f = case[used], f.reshape(-1, 3)
        self.x = np.concatenate([case + [0.0, 0.0, 2.0 * k * layer] for k in range(n)])
        self.faces = np.concatenate([f + k * len(case) for k in range(n)])
        self._parts = np.repeat(np.arange(n), len(f))

    parts = Fine.parts


def settle(w: float, l: float, drop: float):
    """Generator: yields None while the sheet settles (about 5 s), returns (Fine sheet, points in mm)."""
    key = float(w), float(l), float(drop)
    if key not in _sheets:
        f = FittedCloth(*key)
        yield None
        x = None
        if os.path.exists(STORED):
            q = np.load(STORED)
            if tuple(q["size"]) == key and len(q["x"]) == len(f.x):
                x = q["x"] / 20.0
        if x is None:
            while not f.settled:
                f.step()
                yield None
            x = f.x.numpy().astype(np.float64)
        x[:, :2] -= x[:, :2].min(0)
        fine = Fine(f, x)
        _sheets[key] = fine, fine.x
    return _sheets[key]


# ------------------------------------------------------------------ maps over the table
def _spread(m: np.ndarray, reach: int, blur: int) -> np.ndarray:
    """Largest value within `reach` cells, then blurred over fewer cells, so it never drops below the original."""
    def windows(q, k, ax, mode):
        return np.lib.stride_tricks.sliding_window_view(
            np.pad(q, [(k, k) if a == ax else (0, 0) for a in (0, 1)], mode=mode), 2 * k + 1, axis=ax)
    for ax in (0, 1):
        m = windows(m, reach, ax, "constant").max(-1)
    for _ in range(2):
        for ax in (0, 1):
            m = windows(m, blur, ax, "edge").mean(-1)
    return m


class Map:
    """A value over the table, read between its cells. 0 outside."""

    def __init__(self, xy):
        self.lo = xy.min(0) - 8 * CELL
        self.n = np.ceil((xy.max(0) + 8 * CELL - self.lo) / CELL).astype(int)

    def cells(self, xy):
        i = ((xy - self.lo) / CELL).astype(int)
        return i[:, 0], i[:, 1]

    def at(self, xy):
        q = (xy - self.lo) / CELL - 0.5
        out = np.any((q < 0) | (q > self.n - 1), axis=1)
        q = np.clip(q, 0, self.n - 1.001)
        a, b = q.astype(int).T
        f, g = (q - np.stack([a, b], 1)).T
        m = self.m
        r = (m[a, b] * (1 - f) + m[a + 1, b] * f) * (1 - g) + (m[a, b + 1] * (1 - f) + m[a + 1, b + 1] * f) * g
        return np.where(out, 0.0, r)


def top_map(x: np.ndarray) -> Map:
    """Top of the cloth, never below any of its points."""
    r = Map(x[:, :2])
    m = np.zeros(r.n)
    np.maximum.at(m, r.cells(x[:, :2]), x[:, 2])
    r.m = _spread(m, 3, 1)
    return r


def layer_map(x: np.ndarray, faces: np.ndarray) -> Map:
    """Layers of cloth lying over each other: cloth area seen from above / table area."""
    r = Map(x[:, :2])
    p = x[faces][:, :, :2]
    a, b = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    i, j = r.cells(p.mean(1))
    m = np.bincount(i * r.n[1] + j, 0.5 * np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]), r.n[0] * r.n[1])
    m = m.reshape(r.n) / CELL ** 2
    for ax in (0, 1):                                       # 30 mm mean: triangles are larger than cells
        q = np.pad(m, [(1, 1) if k == ax else (0, 0) for k in (0, 1)])
        m = np.lib.stride_tricks.sliding_window_view(q, 3, axis=ax).mean(-1)
    r.m = _spread(m, 3, 1)
    return r


def solid_height(x: np.ndarray, faces: np.ndarray, solid: np.ndarray) -> float:
    """Height of the thickest place with no air and no wrinkles: everything that lies there x its own thickness.
    solid: that thickness per point, mm."""
    r, p = Map(x[:, :2]), x[faces][:, :, :2]
    a, b = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    area = 0.5 * np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])
    return thickest(r, p.mean(1), area * solid[faces[:, 0]])


def thickest(r: Map, xy: np.ndarray, volume: np.ndarray) -> float:
    """Highest pile that volumes (mm3) lying at xy make, as a mean over 30 mm."""
    i, j = r.cells(xy)
    m = np.bincount(i * r.n[1] + j, volume, r.n[0] * r.n[1]).reshape(r.n) / CELL ** 2
    for ax in (0, 1):                                       # the rim of a Map is empty, so nothing wraps around
        m = (m + np.roll(m, 1, ax) + np.roll(m, -1, ax)) / 3.0
    return float(m.max())


# ------------------------------------------------------------------ folding
def pat_down(x: np.ndarray, faces: np.ndarray, layer: float, puff: float = PUFF) -> np.ndarray:
    """The pile as high as its layers make it. Heights only shrink, all in proportion, so the order is kept."""
    n = np.maximum(layer_map(x, faces).at(x[:, :2]), 1.0)
    want = layer * n * (1.0 + puff * (FEW / np.maximum(n, FEW)) ** 0.8)
    x = x.copy()
    x[:, 2] *= np.minimum(1.0, want / np.maximum(top_map(x).at(x[:, :2]), 1e-6))
    return x


def turn_over(x: np.ndarray, a, n, layer: float, flush: bool = False):
    """Turns what lies past the line (through a, n points to the moving side) over and lays it down.
    flush: shifts the line so that both ends finish level. Returns the points and the shift along n, mm."""
    own, d = top_map(x), (x[:, :2] - a) @ n
    shift = 0.0

    def on_line(q, s):
        return own.at(q[:, :2] - s[:, None] * n)
    for _ in range(4 if flush else 1):
        near = np.abs(d - shift) < 60.0
        # how far the rounded edge sticks out: one figure for the whole fold, so the edge is straight
        out = max(1.0, 0.8 * float(np.median(on_line(x[near], d[near] - shift)))) if near.any() else 1.0
        if flush:
            shift = 0.5 * (d.max() + d.min() - 0.75 * np.pi * out)
    s = d - shift
    on = s > 0
    q, s, z = x[on], s[on], x[on, 2]
    r = np.maximum(on_line(q, s), 1.0) + 0.5 * layer
    neutral = 0.75 * out                                    # inner layers bunch a little, outer ones stretch a little
    t = np.minimum(s / neutral, np.pi)
    past = np.maximum(s - np.pi * neutral, 0.0)
    go = out * (1.0 - z / r) * np.sin(t) - past
    y = q.copy()
    y[:, :2] += (go - s)[:, None] * n
    up = r - (r - z) * np.cos(t)
    lying = top_map(x[~on]).at(y[:, :2]) + own.at(q[:, :2]) - z + layer          # on what is there, order turned over
    w = np.clip(past / 40.0, 0.0, 1.0)
    y[:, 2] = up + (lying - up) * w * w * (3.0 - 2.0 * w)
    x = x.copy()
    x[on] = y
    return x, shift


class FittedPacket:
    """The fitted sheet during folding. Same calls as fold_plan.Packet, as far as a sheet without a board needs them."""

    has_board, free, tol = False, None, 1e-3

    def __init__(self, sheet: Fine, x: np.ndarray, p, press: bool, error):
        self.sheet, self.p, self.press, self.error = sheet, p, press, error      # error: exception class for the user
        self.layer = p.cloth_t * p.loft
        self.eased: list[float] = []
        self.part = sheet.parts()
        self.x = pat_down(x, sheet.faces, self.layer, sheet.puff)       # smoothed by hand before the first fold

    def ext(self, axis: int):
        return float(self.x[:, axis].min()), float(self.x[:, axis].max())

    def _fold(self, a, n, flush=False) -> float:
        d = (self.x[:, :2] - a) @ n
        if not (d.min() < -1.0 and d.max() > 1.0):
            raise self.error("The line does not cross the packet. Draw it across the cloth.")
        x, shift = turn_over(self.x, a, n, self.layer, flush)
        self.x = pat_down(x, self.sheet.faces, self.layer, self.sheet.puff) if self.press else x
        return shift

    def fold_axis(self, axis: int, pos: float, far: bool, flush: bool = False, ease: int = 0):
        a, n = np.zeros(2), np.zeros(2)
        a[axis], n[axis] = pos, 1.0 if far else -1.0
        pos += n[axis] * self._fold(a, n, flush)
        return {"axis": axis, "pos": float(pos), "far": far, "board": None}

    def fold_drawn(self, line: dict):
        from fold_line import line_frame
        try:
            a, _, n, _ = line_frame(line)
        except ValueError:
            raise self.error("The two points of the line are the same. Draw the line again.") from None
        self._fold(np.asarray(a, float), np.asarray(n, float))
        return {"a": list(line["a"]), "b": list(line["b"]), "flip": line["flip"], "board": None}

    def state(self) -> dict:
        lo, hi, e = self.x.min(0), self.x.max(0), 0.5 * self.layer
        box = [float(v) for v in (lo[0] - e, hi[0] + e, lo[1] - e, hi[1] + e, hi[2] + e)]
        return {"pos": self.x.astype(np.float32), "faces": self.sheet.faces, "part": self.part, "board_pos": None,
                "th": np.array([self.layer]), "solid": np.full(len(self.x), self.p.cloth_t), "bbox_extents_mm": box, "_flat": (box[:4], None)}


# ------------------------------------------------------------------ soft cloth
@wp.kernel
def k_pull(x: wp.array(dtype=wp.vec3), curl: wp.array(dtype=wp.vec3), out: wp.array(dtype=wp.vec3),
           first: wp.array(dtype=int), near: wp.array(dtype=int), k: float):
    """cloth_sim.k_elastic for a mesh: a point follows its neighbours but keeps the shape the sheet has there."""
    t = wp.tid()
    s = wp.vec3(0.0, 0.0, 0.0)
    for q in range(first[t], first[t + 1]):
        s += x[near[q]]
    out[t] = x[t] + (s / float(first[t + 1] - first[t]) - x[t] - curl[t]) * k


@wp.kernel
def k_face_normals(x: wp.array(dtype=wp.vec3), tri: wp.array(dtype=int), out: wp.array(dtype=wp.vec3)):
    f = wp.tid()
    a, b, c = tri[3 * f], tri[3 * f + 1], tri[3 * f + 2]
    n = wp.cross(x[b] - x[a], x[c] - x[a])
    wp.atomic_add(out, a, n)
    wp.atomic_add(out, b, n)
    wp.atomic_add(out, c, n)


@wp.kernel
def k_scale(x: wp.array(dtype=wp.vec3), n: wp.array(dtype=wp.vec3), k: float, vert: wp.array(dtype=wp.vec3),
            nrm: wp.array(dtype=wp.vec3)):
    t = wp.tid()
    vert[t] = x[t] * k
    nrm[t] = wp.normalize(n[t])


@wp.func
def place(p: wp.vec3, lo: wp.vec3, cell: wp.vec3):
    return wp.cw_div(p - lo, cell)


@wp.kernel
def k_gather(x: wp.array(dtype=wp.vec3), x0: wp.array(dtype=wp.vec3), lo: wp.vec3, cell: wp.vec3,
             field: wp.array3d(dtype=wp.vec4)):
    """Adds the movement of every point to the eight corners of the cell it was in."""
    t = wp.tid()
    q = place(x0[t], lo, cell)
    i, j, k = int(q[0]), int(q[1]), int(q[2])
    f = wp.vec3(q[0] - float(i), q[1] - float(j), q[2] - float(k))
    d = x[t] - x0[t]
    for a in range(2):
        for b in range(2):
            for c in range(2):
                w = wp.abs(float(1 - a) - f[0]) * wp.abs(float(1 - b) - f[1]) * wp.abs(float(1 - c) - f[2])
                wp.atomic_add(field, i + a, j + b, k + c, wp.vec4(d[0] * w, d[1] * w, d[2] * w, w))


@wp.kernel
def k_mean(field: wp.array3d(dtype=wp.vec4), most: wp.vec3):
    """Mean movement at each corner, too small to turn a cell inside out. Nothing goes through the table (k = 0)."""
    i, j, k = wp.tid()
    s = field[i, j, k]
    if s[3] > 0.0:
        u = wp.vec3(s[0], s[1], s[2]) / s[3]
        u = wp.max(wp.min(u, most), -most)
        if k == 0:
            u = wp.vec3(u[0], u[1], wp.max(u[2], 0.0))
        field[i, j, k] = wp.vec4(u[0], u[1], u[2], 1.0)


@wp.kernel
def k_carry(x: wp.array(dtype=wp.vec3), x0: wp.array(dtype=wp.vec3), lo: wp.vec3, cell: wp.vec3,
            field: wp.array3d(dtype=wp.vec4)):
    t = wp.tid()
    q = place(x0[t], lo, cell)
    i, j, k = int(q[0]), int(q[1]), int(q[2])
    f = wp.vec3(q[0] - float(i), q[1] - float(j), q[2] - float(k))
    d = wp.vec3(0.0, 0.0, 0.0)
    for a in range(2):
        for b in range(2):
            for c in range(2):
                u = field[i + a, j + b, k + c]
                d += wp.vec3(u[0], u[1], u[2]) * (wp.abs(float(1 - a) - f[0]) * wp.abs(float(1 - b) - f[1])
                                                 * wp.abs(float(1 - c) - f[2]))
    x[t] = x0[t] + d


@wp.kernel
def k_ceiling(x: wp.array(dtype=wp.vec3), top: float):
    t = wp.tid()
    x[t] = wp.vec3(x[t][0], x[t][1], wp.min(x[t][2], top))


class MeshCloth(ClothSim):
    """The live cloth of cloth_sim.py on the fitted sheet's mesh. Gathers keep their shape, the pile sinks.

    Layers never pass through each other: all points are carried by one movement field over the space they lie in
    (_together), so two points at the same place always move the same way, whichever way the cloth faces there."""

    COLUMN = 6.0                    # mm: points this close from above lie on one another
    FIELD = (30.0, 30.0, 12.0)     # mm: cells of the movement field. Smaller ones bend the triangles into each other

    def __init__(self, state: dict, cloth_t: float, device=None, seed: int = 3, crease: float = cloth_sim.CREASE,
                 loose: float = cloth_sim.LOOSE, soft: float = 0.0, press: float = cloth_sim.REF_KPA,
                 drape: bool = False):
        # in a sleeve: starts as the pack was before, then the sleeve comes down on it (check)
        self.sleeve, self.top = state.get("sleeve"), None
        X, faces = np.asarray(self.sleeve["loose"] if self.sleeve else state["pos"], np.float64), state["faces"]
        n = len(X)
        # drape: the layers sink to the cloth's own thickness, without the air that Layer looseness stands for
        drape = drape and "solid" in state and not self.sleeve
        if drape:
            cloth_t = float(np.min(state["solid"]))
        self.e, self.pull, self.passes = 0.0, cloth_sim.ELASTIC, cloth_sim.PASSES
        self.soft, self.press, self.peak = float(soft), cloth_sim.REF_KPA, cloth_sim.REF_KPA
        self.want = float(np.clip(press, *cloth_sim.PRESS))
        self.dev, self.shape, self.board_shape = wp.get_device(device), (n, 1), (0, 0)
        self.cloth_t, self.board_t, self.nc, self.nb, self.np_ = cloth_t, 0.0, n, 0, 0
        self.exact, self.back = X.copy(), None

        def arr(a, t):
            return wp.array(np.asarray(a, np.int32 if t is int else np.float32), dtype=t, device=self.dev)
        # columns: who lies on whom. Never further apart than in the exact fold, so nothing is pushed up
        c = np.floor((X[:, :2] - X[:, :2].min(0)) / self.COLUMN + 1e-4).astype(np.int64)
        key = c[:, 0] * (c[:, 1].max() + 1) + c[:, 1]
        order = np.lexsort((X[:, 2], key))
        k, z = key[order], X[order, 2]
        first = np.r_[True, k[1:] != k[:-1]]
        start = np.r_[np.flatnonzero(first), n]
        half = 0.5 * np.asarray(state["solid"] if drape else state.get("thick", np.full(n, cloth_t)))[order]
        hard = np.asarray(state.get("hard", np.zeros(n, bool)))[order]           # stiffeners are not squeezed
        full = half + np.where(first, 0.0, np.r_[0.0, half[:-1]])
        gap = np.minimum(full, np.maximum(np.where(first, z, z - np.r_[0.0, z[:-1]]), 0.0))
        above = np.repeat(start[1:], np.diff(start)) - 1 - np.arange(n)
        over = np.empty(n)
        over[order] = above
        # neighbours in the sheet
        e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
        e = np.unique(np.concatenate([e, e[:, ::-1]]), axis=0)
        count = np.bincount(e[:, 0], minlength=n)
        # creases show at the top and fade with the depth, slowly enough that no layer is pushed through the next
        w = np.exp(-np.maximum(top_map(X).at(X[:, :2]) - X[:, 2], 0.0) / (3.0 * max(crease, 0.5)))
        rest = X.copy()
        rest[:, 2] += crease * w * cloth_sim._waves(X[:, 0], X[:, 1], np.random.default_rng(seed), 14, 45, 130)
        mean = np.stack([np.bincount(e[:, 0], rest[e[:, 1], a], n) / count for a in range(3)], 1)
        curl = mean - rest
        if drape and "item" in state and hard.any():
            curl *= self._plain(X, np.asarray(state["hard"]), np.asarray(state["item"]), curl)[:, None]
        x = rest.copy()
        x[:, 2] += loose * X[:, 2]
        self.near_at, self.near = arr(np.r_[0, np.cumsum(count)], int), arr(e[:, 1], int)
        self.x, self.curl = arr(x, wp.vec3), arr(curl, wp.vec3)
        self.v, self.x0, self.tmp = (wp.zeros_like(self.x) for _ in range(3))
        self.order, self.start, self.gap = arr(order, int), arr(start, int), arr(gap, float)
        soft_part = np.where(hard, 0.0, half)
        below = np.where(first, 0.0, np.r_[0.0, soft_part[:-1]])
        self.first = arr(np.stack([gap, soft_part / full, below / full], 1), wp.vec3)
        self.over, self.hold = arr(above, float), arr(np.where(hard, 0.0, 1.0), float)
        self._ends = wp.zeros(7, dtype=float, device=self.dev)
        reach = np.array([30.0, 30.0, 0.0])
        self.lo, self.cell = wp.vec3(*(x.min(0) * [1, 1, 0] - reach)), wp.vec3(*self.FIELD)
        size = np.ceil((np.ptp(x, axis=0) * [1, 1, 0] + 2 * reach + [0, 0, x[:, 2].max() + 20.0]) / self.FIELD)
        self.field = wp.zeros(tuple(int(q) + 2 for q in size), dtype=wp.vec4, device=self.dev)
        self.until, self.time, self.settled, self.speed = 0.5, 0.0, False, float("nan")

    @staticmethod
    def _plain(X, hard, item, curl):
        """Share of its shape that every point keeps. Next to the stiffener: all of it. Where only cloth goes around the
        pile, the corners along the strip (bent in y and z) are let go; the folds along its sides (in x) are kept."""
        def cells(q):
            c = np.floor(q / 20.0).astype(np.int64) + 1000
            return c[:, 0] * 10**8 + c[:, 1] * 10**4 + c[:, 2]
        at = np.unique(np.concatenate([cells(X[hard] + np.array(s) * 20.0) for s in np.ndindex(3, 3, 3)
                                       for s in [np.subtract(s, 1)]]))
        loose = (item == 0) & ~hard & ~np.isin(cells(X), at)
        w = np.ones(len(X))
        w[loose] = 1.0 - np.abs(curl[loose, 1]) / np.maximum(np.linalg.norm(curl[loose], axis=1), 1e-9)
        return w

    def _elastic(self, base, n, shape, k, passes):
        a, b = self.x, self.tmp
        for _ in range(passes):
            wp.launch(k_pull, n, [a, self.curl, b, self.near_at, self.near, k], device=self.dev)
            a, b = b, a
        if passes % 2:
            wp.copy(b, a)

    def _ceiling(self):
        if self.top is not None:
            wp.launch(k_ceiling, self.nc, [self.x, self.top], device=self.dev)

    def check(self) -> bool:
        """In a sleeve: once the pack has sunk, the sleeve closes to its height and presses the air out of the layers."""
        done = super().check()
        if not self.sleeve or self.want != self.press:
            return done
        room = self.sleeve["height"] - 0.5 * self.cloth_t
        z = self.x.numpy()[:, 2]
        if self.top is None:
            if not done and self.time < 1.5:
                return False
            self.top, self.settled, self.until = max(room, float(z.max())), False, self.time + 0.5
        if self.top > room:
            self.top = max(room, self.top - 4.0)
            self.settled, self.until = False, self.time + 0.5
        # layers still pushed against the sleeve: less air between them
        over = float(z.max()) - room
        if self.top <= room and over > 0.2 and self.top > room - 3.0:       # creases still stand up: iron them flat
            self.top -= 0.3 * min(over, 1.0)
            self.settled, self.until = False, self.time + 0.3
        if self.top <= room and float(np.percentile(z, 99.0)) > room - 0.3 and self.air > 0.3:
            self.air *= 0.97
            self.settled, self.until = False, self.time + 0.3
        return self.settled

    def extents(self) -> list[float]:
        x0, x1, y0, y1, h = super().extents()
        p = self.sleeve["paper"] if self.sleeve else 0.0
        return [x0 - p, x1 + p, y0, y1, h + 2.0 * p]

    def _together(self):
        """Replaces the movement of this substep by the mean movement around each place."""
        self.field.zero_()
        where = [self.x, self.x0, self.lo, self.cell, self.field]
        wp.launch(k_gather, self.nc, where, device=self.dev)
        wp.launch(k_mean, self.field.shape, [self.field, self.cell * 0.4], device=self.dev)
        wp.launch(k_carry, self.nc, where, device=self.dev)
