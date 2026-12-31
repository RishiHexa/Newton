"""
set_fold.py - a set: finished runs placed on one another and folded together, as the last part of 152TC.mp4.

Every item is the finished packet of a saved run with all its layers: the flat sheet with its stiffener, the
pillowcases, the fitted sheet. An item is laid on whatever is there. A fold then turns over what lies past the line
and goes around the pile: the strip of the flat sheet closes over the other items like a book cover.
"""
from __future__ import annotations

import numpy as np

from cloth_sim import bridge
from fitted_fold import FittedPacket, top_map

THIN = 3                # every third grid line of a flat sheet is kept where it lies flat
BOARD = -1              # part number of a stiffener, whichever item it is in


def _grid(P: np.ndarray, faces_from: int = 0):
    nx, ny = P.shape[:2]
    g = np.arange(nx * ny).reshape(nx, ny) + faces_from
    q = np.stack([k.ravel() for k in (g[:-1, :-1], g[1:, :-1], g[1:, 1:], g[:-1, 1:])], 1)
    return P.reshape(-1, 3), np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])


def body(run) -> dict:
    """The finished packet of a run as one mesh: pos, faces, thick (per point), board (per point), size."""
    st = run.states[-1]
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
    return {"pos": np.asarray(x, float), "faces": faces, "thick": thick, "board": board, "size": run.bbox}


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


class SetPacket(FittedPacket):
    """The pile during assembly. Same calls as FittedPacket."""

    def __init__(self, p, error):
        self.p, self.error, self.press, self.eased = p, error, False, []
        self.x, self.faces, self.part = np.zeros((0, 3)), np.zeros((0, 3), int), np.zeros(0, int)
        self.item, self.thick, self.board = np.zeros(0, int), np.zeros(0), np.zeros(0, bool)
        self.names: list[str] = []
        self.layer = p.cloth_t * p.loft

    def place(self, b: dict, name: str, at: str, turned: bool):
        """Lays an item on the pile: in the middle from left to right, at one end or in the middle of the first item."""
        x = b["pos"].copy()
        if turned:
            x[:, :2] = np.stack([-x[:, 1], x[:, 0]], 1)
        lo, hi = x[:, :2].min(0), x[:, :2].max(0)
        if self.names:
            first = self.x[self.item == 0, :2]
            f0, f1 = first.min(0), first.max(0)
            mid = 0.5 * (f0 + f1) - 0.5 * (lo + hi)
            to = np.array([mid[0], {"front": f0[1] - lo[1], "back": f1[1] - hi[1]}.get(at, mid[1])])
            x[:, :2] += to
            x[:, 2] += top_map(self.x).at(x[:, :2]) + 0.5 * self.thick.max(initial=0.0, where=~self.board)
        else:
            x[:, :2] -= lo
        k, n = len(self.names), len(self.x)
        self.names.append(name)
        self.x, self.faces = np.concatenate([self.x, x]), np.concatenate([self.faces, b["faces"] + n])
        self.part = np.r_[self.part, np.where(b["board"][b["faces"][:, 0]], BOARD, k)]
        self.item = np.r_[self.item, np.full(len(x), k)]
        self.thick, self.board = np.r_[self.thick, b["thick"]], np.r_[self.board, b["board"]]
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

    def state(self) -> dict:
        e = 0.5 * self.thick[:, None]
        lo, hi = (self.x - e).min(0), (self.x + e).max(0)
        box = [float(v) for v in (lo[0], hi[0], lo[1], hi[1], hi[2])]
        return {"pos": self.x.astype(np.float32), "faces": self.faces, "part": self.part, "board_pos": None,
                "th": np.array([self.layer]), "thick": self.thick, "hard": self.board, "bbox_extents_mm": box,
                "_flat": (box[:4], None)}
