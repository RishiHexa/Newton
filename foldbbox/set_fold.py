"""
set_fold.py - a set: finished runs placed on one another and folded together, as the last part of 152TC.mp4.

Every item is the finished packet of a saved run with all its layers: the flat sheet with its stiffener, the
pillowcases, the fitted sheet. An item is laid on whatever is there. A fold then turns over what lies past the line
and goes around the pile: the strip of the flat sheet closes over the other items like a book cover.
Last, a paper sleeve can go around the pack and hold it down to the sleeve's height.
"""
from __future__ import annotations

import numpy as np

from cloth_sim import REF_KPA, bridge
from fitted_fold import CELL, FittedPacket, Map, layer_map, top_map

THIN = 3                # every third grid line of a flat sheet is kept where it lies flat
BOARD = -1              # part number of a stiffener, whichever item it is in


def _grid(P: np.ndarray, faces_from: int = 0):
    nx, ny = P.shape[:2]
    g = np.arange(nx * ny).reshape(nx, ny) + faces_from
    q = np.stack([k.ravel() for k in (g[:-1, :-1], g[1:, :-1], g[1:, 1:], g[:-1, 1:])], 1)
    return P.reshape(-1, 3), np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])


def body(run, undo: int = 0) -> dict:
    """The finished packet of a run as one mesh: pos, faces, thick (per point), board (per point), size.
    undo: that many of its last folds are opened again."""
    st = run.states[-1 - undo]
    size = st["bbox"]
    if run.mesh:
        n = len(st["pos"])
        x, faces, thick, board = st["pos"], st["faces"], np.full(n, float(st["th"][0])), np.zeros(n, bool)
    else:
        p = run.params
        st = bridge(st, run.shape, float(st["th"][0]), p.board_t, p.res)
        nx, ny = map(int, run.shape)
        P, flat = np.asarray(st["pos"], float).reshape(nx, ny, 3), st.get("flat")
        flat = np.ones((nx, ny), bool) if flat is None else np.asarray(flat)[:nx * ny].reshape(nx, ny) == 1
        x0, x1, y0, y1, _ = st["bbox_extents_mm"]
        across = 0 if x1 - x0 <= y1 - y0 else 1             # the long side is folded next and keeps every line
        near = (~np.moveaxis(flat, across, 0)).mean(1) > 0.3  # so do the lines at the folds, the others are thinned out
        for _ in range(2):
            near = near | np.r_[near[1:], False] | np.r_[False, near[:-1]]
        # chosen by their place on the table, so the lines of all layers still lie on one another
        at = np.median(np.moveaxis(P, across, 0)[..., across], axis=1)
        near |= np.round((at - at.min()) / p.res).astype(int) % THIN == 0
        near[0] = near[-1] = True
        x, faces = _grid(np.compress(near, P, axis=across))
        thick, board = np.full(len(x), float(st["th"][0])), np.zeros(len(x), bool)
        B = st.get("board_pos")
        if B is not None and len(B):
            b, f = _grid(np.asarray(B, float).reshape(*map(int, st["board_shape"]), 3), len(x))
            x, faces = np.concatenate([x, b]), np.concatenate([faces, f])
            thick, board = np.r_[thick, np.full(len(b), p.board_t)], np.r_[board, np.ones(len(b), bool)]
    solid = np.where(board, thick, run.params.cloth_t)      # without the air that Layer looseness stands for
    return {"pos": np.asarray(x, float), "faces": faces, "thick": thick, "solid": solid, "board": board, "size": size,
            "kind": run.kind}


def press_needed(room: float, cloth: float, board: float, soft: float):
    """Pressure (kPa) that brings a stack down to `room` mm, the inverse of cloth_sim.thin. None: it cannot get there.
    cloth: height of its layers at REF_KPA without air between them. 0 = the layers fit without being squeezed."""
    if room >= cloth + board:
        return 0.0
    left = (room - board) / cloth - (1.0 - soft)
    if left <= 0.0:
        return None
    return (REF_KPA + 0.02) * (soft / left) ** 3 - 0.02


def wrap_over(x: np.ndarray, own: np.ndarray, a, n, layer: float, flush: bool):
    """Turns what lies past the line over and around what is on the other side of it. own: the points of the item
    that is folded. Returns the points and the shift of the line that brings both ends of that item level."""
    d, shift = (x[:, :2] - a) @ n, 0.0
    for _ in range(6 if flush else 1):
        s = d - shift
        near = own & (np.abs(s) < 60.0)
        thin = float(np.percentile(x[near, 2], 99)) if near.any() else 1.0      # of the folded item at the line
        reach = s[own].max()
        under = (s < 0) & (s > -max(reach, 60.0))                                # where the moving part comes to lie
        high = max(thin, float(np.percentile(x[under, 2], 99)) if under.any() else 0.0)
        r = 0.5 * (thin + high) + 0.5 * layer               # the turning axis is half way up the pile
        out = max(1.0, 0.8 * r)                             # the back is a little flatter than a half circle
        neutral = 0.75 * out
        if not flush:
            break
        shift = 0.5 * (d[own].max() + d[own].min() - np.pi * neutral)
    s = d - shift
    on = s > 0
    q, s, z = x[on], s[on], x[on, 2]
    t, past = np.minimum(s / neutral, np.pi), np.maximum(s - np.pi * neutral, 0.0)
    y = q.copy()
    y[:, :2] += (out * (1.0 - z / r) * np.sin(t) - past - s)[:, None] * n
    up = r - (r - z) * np.cos(t)
    lying = top_map(x[~on]).at(y[:, :2]) + top_map(q).at(q[:, :2]) - z + layer
    w = np.clip(past / 60.0, 0.0, 1.0)
    y[:, 2] = up + (lying - up) * w * w * (3.0 - 2.0 * w)
    x = x.copy()
    x[on] = y
    return x, shift


def pressed(x: np.ndarray, faces: np.ndarray, solid: np.ndarray, loose: float) -> np.ndarray:
    """The pile after it is pressed by hand: hollows close, every place is as high as the cloth and stiffeners that lie
    there x loose. A new height is the material below a point, so whatever lies higher stays higher."""
    dz, p = 0.5, x[faces]
    a, b = p[:, 1, :2] - p[:, 0, :2], p[:, 2, :2] - p[:, 0, :2]
    m, mid = Map(x[:, :2]), p.mean(1)
    i, j = m.cells(mid[:, :2])
    nz = int(x[:, 2].max() / dz) + 3
    k = np.clip((mid[:, 2] / dz).astype(int), 0, nz - 2) + 1
    much = 0.5 * np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) * solid[faces[:, 0]] / CELL ** 2
    d = np.bincount(np.ravel_multi_index((i, j, k), (*m.n, nz)), much, m.n[0] * m.n[1] * nz).reshape(*m.n, nz)
    for ax in (0, 1):                                       # 30 mm mean: triangles are larger than cells
        d = (d + np.roll(d, 1, ax) + np.roll(d, -1, ax)) / 3.0
    below = np.cumsum(d, 2)
    # the folds at the rim stand as high as the pile beside them; both steps keep the order of the layers
    for ax in (0, 1):
        below = np.max([np.roll(below, s, ax) for s in range(-3, 4)], axis=0)
    for ax in (0, 1):
        below = np.mean([np.roll(below, s, ax) for s in (-1, 0, 1)], axis=0)
    q = np.concatenate([(x[:, :2] - m.lo) / CELL - 0.5, x[:, 2:] / dz + 0.5], 1)
    c = np.floor(q).astype(int)
    f, z = q - c, np.zeros(len(x))
    for u in np.ndindex(2, 2, 2):
        z += np.prod(np.where(u, f, 1.0 - f), 1) * below[tuple((c + u).T)]
    y = x.copy()
    y[:, 2] = np.minimum(z * loose, x[:, 2]) + 1e-3 * x[:, 2]        # pressing never lifts anything
    return y


class SetPacket(FittedPacket):
    """The pile during assembly. Same calls as FittedPacket."""

    def __init__(self, p, error):
        self.p, self.error, self.press, self.eased = p, error, False, []
        self.x, self.faces, self.part = np.zeros((0, 3)), np.zeros((0, 3), int), np.zeros(0, int)
        self.item, self.thick, self.board = np.zeros(0, int), np.zeros(0), np.zeros(0, bool)
        self.solid, self.sleeve = np.zeros(0), None
        self.names: list[str] = []
        self.kinds: list[str] = []                          # flat, fitted or cases, for the colours on screen
        self.layer = p.cloth_t * p.loft

    def reopen(self, b: dict):
        """Opens the last fold of the first item: b is that item without the fold."""
        name = self.names[0]
        p, error = self.p, self.error
        self.__init__(p, error)
        self.place(b, name, "front", False)

    def place(self, b: dict, name: str, at: str, turned: bool, dist: float = 0.0):
        """Lays an item on the pile: in the middle from left to right, at one end or in the middle of the first item,
        or (at = "distance") dist mm from its front end."""
        x = b["pos"].copy()
        if turned:
            x[:, :2] = np.stack([-x[:, 1], x[:, 0]], 1)
        lo, hi = x[:, :2].min(0), x[:, :2].max(0)
        if self.names:
            first = self.x[self.item == 0, :2]
            f0, f1 = first.min(0), first.max(0)
            mid = 0.5 * (f0 + f1) - 0.5 * (lo + hi)
            to = np.array([mid[0], {"front": f0[1] - lo[1], "back": f1[1] - hi[1], "distance": f0[1] + dist - lo[1]}.get(at, mid[1])])
            x[:, :2] += to
            x[:, 2] += top_map(self.x).at(x[:, :2]) + 0.5 * self.thick.max(initial=0.0, where=~self.board)
        else:
            x[:, :2] -= lo
        k, n = len(self.names), len(self.x)
        self.names.append(name)
        self.kinds.append(b["kind"])
        self.x, self.faces = np.concatenate([self.x, x]), np.concatenate([self.faces, b["faces"] + n])
        self.part = np.r_[self.part, np.where(b["board"][b["faces"][:, 0]], BOARD, k)]
        self.item = np.r_[self.item, np.full(len(x), k)]
        self.thick, self.board = np.r_[self.thick, b["thick"]], np.r_[self.board, b["board"]]
        self.solid = np.r_[self.solid, b["solid"]]
        self.layer = float(self.thick[~self.board].max())

    def _fold(self, a, n, flush=False) -> float:
        d = (self.x[:, :2] - a) @ n

        def crossed(d):
            return [k for k in range(len(self.names)) if d[self.item == k].min() < -3.0 and d[self.item == k].max() > 3.0]
        got = crossed(d)
        if flush and 0 in got:                              # the line moves so that the first item closes level
            x, shift = wrap_over(self.x, self.item == 0, a, n, self.layer, True)
            got = crossed(d - shift)
        elif got:
            x, shift = wrap_over(self.x, self.item == got[0], a, n, self.layer, False)
        if not got:
            raise self.error("The line does not cross the pile.")
        if len(got) > 1:
            raise self.error(f"The fold line runs through {self.names[got[1]]}. Fold beside it, or place it further "
                             "from the line.")
        self.x = x
        return shift

    def push_down(self, loose: float):
        """Presses the whole pile by hand before it is closed."""
        if not 1.0 <= loose <= 5.0:
            raise self.error("Looseness after pressing must be between 1 (no air left) and 5.")
        self.x = pressed(self.x, self.faces, self.solid, loose)
        self.thick = np.minimum(self.thick, self.solid * loose)
        self.layer = float(self.thick[~self.board].max())

    def close(self, axis: int, far: bool) -> dict:
        """Folds one end of the first item up against the side of the pile and over its top, without a loop of air:
        a corner at the table, straight up, a corner at the top."""
        if len(self.names) < 2:
            raise self.error("Place a run on the first one before closing it.")
        n = np.zeros(2)
        n[axis] = 1.0 if far else -1.0
        d, z, own = self.x[:, :2] @ n, self.x[:, 2], self.item == 0
        edge = float(d[~own].max())
        if not (own & (d > edge + 20.0)).any():
            raise self.error("The first run does not stick out past the pile on this side.")
        thin = float(np.percentile(z[own & (d > edge + 20.0)], 99.5))
        rest = ~own | (z > thin + 3.0)                      # the pile, and an end that already lies on it
        if rest[own & (d > edge + 20.0)].any():
            raise self.error("The end that is already folded reaches past the pile on this side.")
        edge = max(edge, float(d[own & rest].max(initial=edge)))
        high = float(np.percentile(z[rest & (d > edge - 40.0)], 99.0)) + self.layer
        r = min(5.0, 0.5 * max(high - thin, 0.2))           # inside of a corner
        line = edge + 1.0 - r
        s = d - line
        on = own & ~rest & (s > 0)
        s, q = s[on], self.x[on]
        o = np.maximum(thin - q[:, 2], 0.0)                 # distance from the side that faces the pile
        arc, up = 0.5 * np.pi * (r + 0.5 * thin), high - thin - 2.0 * r
        t = np.clip(s / arc, 0.0, 1.0) * 0.5 * np.pi        # first corner, then the second
        w = np.clip((s - arc - up) / arc, 0.0, 1.0) * 0.5 * np.pi
        past = np.maximum(s - 2.0 * arc - up, 0.0)
        out = np.where(w > 0, (r + o) * np.cos(w), (r + o) * np.sin(t)) - past
        rise = np.where(w > 0, high - r + (r + o) * np.sin(w),
                        thin + r - (r + o) * np.cos(t) + np.clip(s - arc, 0.0, up))
        y = q.copy()
        y[:, axis] = n[axis] * (line + out)
        lying = top_map(self.x[~on]).at(y[:, :2]) + self.layer + o
        k = np.clip(past / 60.0, 0.0, 1.0)
        y[:, 2] = rise + (lying - rise) * k * k * (3.0 - 2.0 * k)
        self.x = self.x.copy()
        self.x[on] = y
        return {"axis": axis, "pos": float(n[axis] * line), "far": far, "board": None}

    def stack(self, y0: float, y1: float):
        """Height of the cloth without air and of the stiffeners between y0 and y1, where the pile is full (mm)."""
        full, hard, solid = [0.0, 0.0], self.part == BOARD, self.solid[self.faces[:, 0]]
        for b in (False, True):
            for t in np.unique(solid[hard == b]):
                m = layer_map(self.x, self.faces[(hard == b) & (solid == t)])
                y = m.lo[1] + (np.arange(m.n[1]) + 0.5) * CELL
                full[b] = full[b] + (m.m[:, (y > y0) & (y < y1)] * t).ravel()
        both = full[0] + full[1]
        k = np.argsort(both)[int((both < 0.5).sum()):]       # without the empty table beside the pile
        k = k[int(0.70 * len(k)):int(0.80 * len(k)) + 1]     # not the thin rims, nor single thick gathers
        return tuple(float(np.mean((m + 0.0 * both)[k])) for m in full)

    def wear(self, height: float, band: float, paper: float, soft: float):
        """Puts the paper sleeve on: a band around the width. It holds the pile down to its inside height.
        The stiffener spreads the pressure, so the ends beside the band go down as far."""
        for v, what, lo in ((height, "The inside height of the sleeve", 1.0), (band, "The sleeve's width", 1.0)):
            if v < lo:
                raise self.error(lambda fmt: f"{what} must be at least {fmt(lo)}.")
        if not 0.0 <= paper <= 5.0:
            raise self.error(lambda fmt: f"The paper of the sleeve must be between 0 and {fmt(5)} thick.")
        x0, x1, y0, y1, high = self.state()["bbox_extents_mm"]
        mid, half = 0.5 * (y0 + y1), 0.5 * min(band, y1 - y0)
        cloth, board = self.stack(mid - half, mid + half)
        kpa = press_needed(height, cloth, board, soft)
        if kpa is None:
            raise self.error(lambda fmt: "The sleeve is too low. This cloth and its stiffeners cannot be pressed below "
                                         f"about {fmt(round(board + (1.0 - soft) * cloth))}. Use a higher sleeve or fewer layers.")
        loose, inner = self.x, min(high, height)
        self.x = loose * [1.0, 1.0, inner / high] + [0.0, 0.0, paper]
        self.sleeve = {"height": height, "paper": paper, "band": (mid - half, mid + half), "loose": loose,
                       "kpa": kpa, "before": high, "solid": cloth + board, "spare": max(height - high, 0.0),
                       "box": [x0 - paper, x1 + paper, y0, y1, inner + 2.0 * paper]}

    def state(self) -> dict:
        if self.sleeve:
            box = list(self.sleeve["box"])
            return {"pos": self.x.astype(np.float32), "faces": self.faces, "part": self.part, "board_pos": None,
                    "th": np.array([self.layer]), "thick": self.thick, "hard": self.board, "bbox_extents_mm": box,
                    "sleeve": self.sleeve, "_flat": (box[:4], None)}
        e = 0.5 * self.thick[:, None]
        lo, hi = (self.x - e).min(0), (self.x + e).max(0)
        box = [float(v) for v in (lo[0], hi[0], lo[1], hi[1], hi[2])]
        return {"pos": self.x.astype(np.float32), "faces": self.faces, "part": self.part, "board_pos": None,
                "th": np.array([self.layer]), "thick": self.thick, "hard": self.board, "bbox_extents_mm": box,
                "solid": self.solid, "item": self.item, "_flat": (box[:4], None)}
