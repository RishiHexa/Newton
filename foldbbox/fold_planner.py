#!/usr/bin/env python3
"""
fold_planner.py - Welspun: enter the sheet, place the board, build the fold sequence, read the finished size.

Native window (Newton ViewerGL + its ImGui). Geometry from Warp through fold_plan.py. No browser, no animation:
every state shown is a computed static state.

    python foldbbox/fold_planner.py                                # opens on the reference video fold
    python foldbbox/fold_planner.py plans/my_plan.json
    python foldbbox/fold_planner.py --screenshot out.png --state 5 # the whole window as a PNG, then exit

Colours mean one thing everywhere: blue = board, orange = bounding box, magenta = fold line.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import os
import re
import sys
import time
from types import SimpleNamespace

import numpy as np
import warp as wp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bends  # noqa: E402
import cloth_labels  # noqa: E402
import cloth_sim  # noqa: E402
import fitted_fold  # noqa: E402
import fold_plan as fp  # noqa: E402
from fold_line import flip_side_counts, line_frame  # noqa: E402
from view_fold import _clip_halfplane, _clip_line_to_rect, box_edges, grid_indices, vertex_normals  # noqa: E402

MM = 1e-3
MY_RUNS = fp.MY_RUNS        # runs saved from the app
# Display only: plans, folding and the mm columns of an export are always in mm.
UNITS = {"mm": (1.0, 1), "cm": (10.0, 2), "in": (25.4, 2)}     # mm per unit, decimals
FIELD_DEC = {"mm": 1, "cm": 2, "in": 3}                         # decimals of a typed length (1/8 in = 0.125)

INK, MUTED, PANEL, FIELD, LINE = "#18232E", "#566676", "#F6F8FA", "#FFFFFF", "#CDD6DE"
ACTION, ACTION_HI, TINT = "#1D3A57", "#2C5480", "#E1E9F1"
BLUE, ORANGE, MAGENTA, RED = "#1A73F2", "#C24E00", "#C4108F", "#B3261E"
SCENE = "#CBD4DB"
CLOTH_RGB, BOARD_RGB, BOX_RGB, TABLE_RGB = (0.86, 0.88, 0.92), cloth_labels.BOARD_RGB, (1.0, 0.42, 0.05), (0.50, 0.55, 0.60)

SHEETS = [("Single, 60 x 90 in", 1520, 2280), ("Double, 90 x 100 in", 2286, 2540), ("Queen, 90 x 105 in", 2290, 2670),
          ("King, 108 x 108 in", 2740, 2740)]
FITTED = [("Single, 90 x 200 x 30 cm", 900, 2000, 300), ("Double, 137 x 190 x 35 cm", 1370, 1900, 350),
          ("Queen, 152 x 203 x 35 cm", 1520, 2030, 350), ("King, 183 x 203 x 38 cm", 1830, 2030, 380)]
CASES = [("Standard, 48 x 73 cm", 480, 730), ("UK, 50 x 75 cm", 500, 750), ("King, 50 x 90 cm", 500, 900)]
ADD = [("half", "Fold in half", "The whole packet, one side over the other"),
       ("flap", "Fold a flap", "A set depth from one side, or a share of the size"),
       ("edge", "Fold over the board", "What sticks out past one board edge"),
       ("roll", "Roll the board", "Turn the board over with the cloth around it"),
       ("wrap", "Wrap to board size", "Repeat until nothing sticks out"),
       ("line", "Fold along a line", "Any angle, drawn on the top view"),
       ("board", "Place the board", "Only once per plan"),
       ("place", "Place a run", "The finished packet of one of My runs, on top of the pile"),
       ("open", "Open the end again", "Undoes the last fold of the first run. Goes right after it"),
       ("press", "Press the pile", "By hand, before it is closed: takes the air out"),
       ("close", "Close an end tight", "The first run goes up the side of the pile and over it"),
       ("sleeve", "Put on the sleeve", "A paper band that holds the pack down. Goes on last")]
SLEEVE_RGB = (0.93, 0.93, 0.90)
KINDS = [("flat", "Flat"), ("fitted", "Fitted"), ("cases", "Pillowcases"), ("set", "Set")]


def works(kind: str, step: str) -> bool:
    """Can this step be used for this kind of sheet?"""
    return step in {"flat": ("board", "half", "edge", "flap", "roll", "wrap", "line"),
                    "set": ("place", "open", "press", "close", "half", "flap", "line", "sleeve")}.get(kind, ("half", "flap", "line"))
SIDE_OPTS = [("left", "Left"), ("right", "Right"), ("front", "Front"), ("back", "Back")]


def hide_parts(v, first: int = 0):
    """Hides the coloured parts from number first on, left over from another picture."""
    while (old := v.objects.get(v._qualify(f"part{first}"))) is not None:
        old.hidden, first = True, first + 1


def rgb(h: str):
    return tuple(int(h[i:i + 2], 16) / 255 for i in (1, 3, 5))


def rounded(P, flat, m: int = 4, where: list | None = None):
    """Draw folds as true curves: the engine stores a bend as a few points, one per cloth cell. Adds m - 1 points
    between grid lines wherever cloth bends, on a curve through the stored points. Display only.
    where: gets the grid position of every row and column of the result."""
    for _ in range(2):                                    # along the first grid axis, swap, then the other
        n = len(P)
        pos = np.arange(n, dtype=float)
        if n > 2:
            d = np.diff(P, axis=0)
            c = np.linalg.norm(d, axis=2, keepdims=True)
            u = d / np.maximum(c, 1e-9)
            T = np.concatenate([d[:1], P[2:] - P[:-2], d[-1:]])
            # flat cloth meets a bend level: take the direction from the flat side
            ff = flat[1:] & flat[:-1]
            out, inn = np.zeros((n, flat.shape[1]), bool), np.zeros((n, flat.shape[1]), bool)
            inn[1:], out[:-1] = ff, ff
            for only, seg in ((inn & ~out, np.concatenate([d[:1], d])), (out & ~inn, np.concatenate([d, d[-1:]]))):
                T = np.where(only[..., None], seg * [1.0, 1.0, 0.0], T)
            T /= np.maximum(np.linalg.norm(T, axis=2, keepdims=True), 1e-9)
            # only where the curve leaves the straight line by a visible amount (mm)
            off = c[..., 0] * np.maximum(np.linalg.norm(T[:-1] - u, axis=2), np.linalg.norm(T[1:] - u, axis=2))
            bend = np.flatnonzero(((off > 0.4) & ~ff).any(1))
            parts, masks, at = [P], [flat], [np.arange(n, dtype=float)]
            a, b, ta, tb = P[bend], P[bend + 1], T[bend], T[bend + 1]
            # this length makes the curve a circular arc when both ends lie on one
            k = c[bend] / (0.5 + 0.5 * np.sqrt(np.clip(0.5 + 0.5 * (ta * tb).sum(2, keepdims=True), 0, 1)))
            line = ff[bend][..., None]
            ta, tb = np.where(line, d[bend], ta * k), np.where(line, d[bend], tb * k)
            for q in range(1, m):
                t = q / m
                parts.append((2*t**3 - 3*t**2 + 1) * a + (t**3 - 2*t**2 + t) * ta
                             + (3*t**2 - 2*t**3) * b + (t**3 - t**2) * tb)
                masks.append(ff[bend])
                at.append(bend + t)
            o = np.argsort(np.concatenate(at), kind="stable")
            P, flat = np.concatenate(parts)[o], np.concatenate(masks)[o]
            pos = np.concatenate(at)[o]
        if where is not None:
            where.append(pos)
        P, flat = P.swapaxes(0, 1), flat.T
    return P, flat


def solid(P, t: float):
    """Mesh of a sheet of thickness t around the grid of points P: vertices, triangles, normals.
    The cut edge has its own vertices, so it is shaded as a crisp face."""
    nx, ny = P.shape[:2]
    M = P.reshape(-1, 3)
    top = grid_indices(nx, ny)
    N = vertex_normals(M, top) * (0.5 * t)
    g = np.arange(nx * ny).reshape(nx, ny)
    rim = np.concatenate([g[:, 0], g[-1, 1:], g[-2::-1, -1], g[0, -2:0:-1]])
    n, r = len(M), len(rim)
    a = 2 * n + np.arange(r)
    b = np.roll(a, -1)
    V = np.concatenate([M + N, M - N, (M + N)[rim], (M - N)[rim]]).astype(np.float32)
    F = np.concatenate([top, top.reshape(-1, 3)[:, ::-1].ravel() + n,
                        np.stack([a, b, b + r, a, b + r, a + r], 1).ravel()]).astype(np.int32)
    return V, F, vertex_normals(V, F)


def sleeve_mesh(ext, band):
    """The paper around the pack's outline (m), from band[0] to band[1] mm along it. A hair outside the cloth."""
    x0, x1, _, _, h = ext
    e, (a, b) = 0.0006, (v * MM for v in band)
    ring = [((x0 - e, 0.0), (x1 + e, 0.0)), ((x1 + e, 0.0), (x1 + e, h + e)), ((x1 + e, h + e), (x0 - e, h + e)),
            ((x0 - e, h + e), (x0 - e, 0.0))]
    V, N, F = [], [], []
    for k, ((xa, za), (xb, zb)) in enumerate(ring):
        V += [(xa, a, za), (xb, a, zb), (xb, b, zb), (xa, b, za)]
        N += [((0, 0, -1), (1, 0, 0), (0, 0, 1), (-1, 0, 0))[k]] * 4
        F += [4 * k + q for q in (0, 2, 1, 0, 3, 2)]
    return (wp.array(np.array(V, np.float32), dtype=wp.vec3), wp.array(np.array(F, np.int32), dtype=wp.int32),
            wp.array(np.array(N, np.float32), dtype=wp.vec3))


class Geo:
    """One static state on the GPU (metres), made when it is first shown."""

    def __init__(self, st: dict, shape, board_t: float, cloth_t: float, res: float = 5.0):
        # the engine gives the middle of the cloth; draw it with its real thickness, or layers seem to float
        x0, x1, y0, y1, h = st["bbox_extents_mm"]
        flat = st.get("flat")

        folds, dev = bends.Bends(st, shape, cloth_t, board_t, res), wp.get_device()

        def mesh(name, P, shape, t, f):
            shape = tuple(map(int, shape))
            f = np.zeros(shape, bool) if f is None else np.asarray(f).reshape(shape) == 1
            where = []
            Q, _ = rounded(np.asarray(P, np.float64).reshape(*shape, 3), f, where=where)
            made = folds.on(name, where, dev)
            if made:
                q = wp.array(Q.astype(np.float32), dtype=wp.vec3, device=dev)
                bends.apply(q, wp.clone(q), made)
                Q = q.numpy().astype(np.float64)
            e = 0.5 * t
            Q = np.clip(Q, [x0 + e, y0 + e, e], [x1 - e, y1 - e, max(h - e, e)])
            V, F, N = solid(Q * MM, 0.9 * t * MM)      # a hair thinner: touching layers would flicker
            return wp.array(V, dtype=wp.vec3), wp.array(F, dtype=wp.int32), wp.array(N, dtype=wp.vec3)
        n = len(st["pos"])
        self.cloth, self.idx, self.cloth_n = mesh("cloth", st["pos"], shape, cloth_t, None if flat is None else flat[:n])
        self.board = None
        B = st.get("board_pos")
        if B is not None and len(B):
            self.board, self.board_i, self.board_n = mesh("board", B, st["board_shape"], board_t,
                                                          None if flat is None else flat[n:])
        self._box(st["bbox_extents_mm"])

    def _box(self, ext_mm):
        self.ext = np.array(ext_mm, np.float64) * MM
        x0, x1, y0, y1, h = self.ext
        a, b = box_edges(x0, x1, y0, y1, 0.0, h)
        self.box = wp.array(a, dtype=wp.vec3), wp.array(b, dtype=wp.vec3)
        self.center = np.array([(x0 + x1) / 2, (y0 + y1) / 2, h / 2])
        self.radius = 0.5 * float(np.linalg.norm([x1 - x0, y1 - y0, h]))

    rgb = CLOTH_RGB
    worn = None                 # the sleeve's place along the pack (mm), if it has one
    coloured, looks = False, {}         # every cloth in its own colour? part -> (name, colour), see cloth_labels
    frames, _finder = 0, (None, None)   # pictures of the live cloth so far; the frame a finder was made for, and it

    def shown_parts(self) -> list[int]:
        """Numbers of the parts in the picture, the stiffener last."""
        return [0] + [cloth_labels.BOARD] * (self.board is not None)

    def pieces(self) -> list[tuple]:
        """The meshes in the picture, each with the part number of its triangles."""
        def one(x, idx, k):
            return x, idx, wp.full(len(idx) // 3, k, dtype=int, device=x.device)
        got = [one(self.cloth, self.idx, 0)]
        return got + ([one(self.board, self.board_i, cloth_labels.BOARD)] if self.board is not None else [])

    def finder(self):
        """Looks up which part is seen where. Kept while the cloth lies still."""
        if self._finder[0] != self.frames:
            got = self.pieces()
            if self.worn is not None:
                V, F, _ = sleeve_mesh(self.ext, self.worn)
                got.append((V, F, wp.full(len(F) // 3, cloth_labels.SLEEVE, dtype=int, device=V.device)))
            self._finder = self.frames, cloth_labels.Finder(got)
        return self._finder[1]

    def draw(self, v, opacity: float):
        c, r = self.center, 40 * self.radius
        z = -0.004 * self.radius
        q = np.array([[c[0] + a * r, c[1] + b * r, z] for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))], np.float32)
        v.log_mesh("table", wp.array(q, dtype=wp.vec3), wp.array([0, 1, 2, 0, 2, 3], dtype=wp.int32),
                   normals=wp.array(np.tile([0, 0, 1], (4, 1)).astype(np.float32), dtype=wp.vec3),
                   color=TABLE_RGB, roughness=1.0, metallic=0.0)
        self.draw_cloth(v, opacity)
        if self.board is None:
            v.log_mesh("board", wp.zeros(3, dtype=wp.vec3), wp.array([0, 1, 2], dtype=wp.int32), hidden=True)
        else:
            v.log_mesh("board", self.board, self.board_i, normals=self.board_n, backface_culling=False,
                       color=BOARD_RGB, roughness=0.8, metallic=0.0)
        v.log_lines("bbox", *self.box, BOX_RGB)
        if self.worn is None:
            v.log_mesh("sleeve", wp.zeros(3, dtype=wp.vec3), wp.array([0, 1, 2], dtype=wp.int32), hidden=True)
        else:
            V, F, N = sleeve_mesh(self.ext, self.worn)
            v.log_mesh("sleeve", V, F, normals=N, backface_culling=False, color=SLEEVE_RGB, roughness=0.9, metallic=0.0,
                       opacity=1.0 if opacity >= 1.0 else 0.25)

    def draw_cloth(self, v, opacity: float):
        v.log_mesh("cloth", self.cloth, self.idx, normals=self.cloth_n, backface_culling=False,
                   color=self.looks[0][1] if self.coloured else self.rgb, roughness=0.95, metallic=0.0, opacity=opacity)
        hide_parts(v)


class LiveSheet:
    """Drawing mesh of a sheet that moves with the live cloth: the smooth curves of the exact fold, on the GPU."""

    def __init__(self, P, flat, shape, t: float, dev, folds, name: str):
        shape = tuple(map(int, shape))
        flat = np.zeros(shape, bool) if flat is None else np.asarray(flat).reshape(shape) == 1
        where = []
        Q, _ = rounded(np.asarray(P, np.float64).reshape(*shape, 3), flat, where=where)
        nx, ny = Q.shape[:2]
        self.n, self.dim, self.ny, self.half = nx * ny, (nx, ny), shape[1], 0.40 * t * MM     # a little thin, so creased layers do not poke through
        self.smooth = wp.array(Q.astype(np.float32), dtype=wp.vec3, device=dev)
        self.ai, self.aj = (wp.array(w.astype(np.float32), dtype=float, device=dev) for w in where)
        self.mid = wp.zeros((nx, ny), dtype=wp.vec3, device=dev)
        self.made = folds.on(name, where, dev)
        g = np.arange(self.n).reshape(nx, ny)
        rim = np.concatenate([g[:, 0], g[-1, 1:], g[-2::-1, -1], g[0, -2:0:-1]])
        i, j = np.divmod(rim, ny)
        inner = np.clip(i, 1, nx - 2) * ny + np.clip(j, 1, ny - 2)
        r = len(rim)
        a = 2 * self.n + np.arange(r)
        b = np.roll(a, -1)
        top = grid_indices(nx, ny)
        F = np.concatenate([top, top.reshape(-1, 3)[:, ::-1].ravel() + self.n,
                            np.stack([a, b, b + r, a, b + r, a + r], 1).ravel()]).astype(np.int32)
        self.rim, self.inner = (wp.array(q.astype(np.int32), dtype=int, device=dev) for q in (rim, inner))
        self.idx = wp.array(F, dtype=wp.int32, device=dev)
        self.vert, self.nrm = (wp.zeros(2 * self.n + 2 * r, dtype=wp.vec3, device=dev) for _ in range(2))
        self.exact = wp.array(np.asarray(P, np.float32), dtype=wp.vec3, device=dev)
        self.dev = dev

    def update(self, x, squeeze: float, thick: float = 1.0):
        wp.launch(cloth_sim.k_mid, self.dim, [x, self.exact, self.ny, self.ai, self.aj, self.smooth, self.mid],
                  device=self.dev)
        bends.apply(self.mid, self.smooth, self.made, MM, squeeze)
        wp.launch(cloth_sim.k_faces, self.dim, [self.mid, self.half * thick, self.n, self.vert, self.nrm], device=self.dev)
        wp.launch(cloth_sim.k_rim, len(self.rim), [self.rim, self.inner, self.n, self.vert, self.nrm],
                  device=self.dev)


class LiveGeo(Geo):
    """The folded sheet as live cloth: advance() once per frame."""
    rgb = tuple(0.72 * c for c in CLOTH_RGB)        # less bright, so the creases show

    SUBSTEPS = 2            # per picture

    def __init__(self, st: dict, shape, board_t: float, cloth_t: float, res: float, **fabric):
        self.sim = s = cloth_sim.ClothSim(st, shape, cloth_t, board_t, res, **fabric)
        flat = st.get("flat")
        f = (None, None) if flat is None else (flat[:s.nc], flat[s.nc:])
        folds, self.exact_h = bends.Bends(st, shape, cloth_t, board_t, res), st["bbox_extents_mm"][4]
        self.sheet = LiveSheet(st["pos"], f[0], shape, cloth_t, s.dev, folds, "cloth")
        self.panel = LiveSheet(st["board_pos"], f[1], s.board_shape, board_t, s.dev, folds, "board") \
            if s.nb and min(s.board_shape) > 2 else None
        self.frames, self.board = 0, None
        self._update()

    def _update(self):
        s = self.sim
        if self.frames % 3 == 0 or s.settled:
            self._box(s.extents())
        squeeze = min(1.0, self.exact_h * MM / float(self.ext[4]))      # a loose fold is taller, not deeper
        self.sheet.update(s.x[:s.nc], squeeze, min(s.thickness(), 1.3))
        self.cloth, self.idx, self.cloth_n = self.sheet.vert, self.sheet.idx, self.sheet.nrm
        if self.panel:
            self.panel.update(s.x[s.nc:], squeeze)
            self.board, self.board_i, self.board_n = self.panel.vert, self.panel.idx, self.panel.nrm

    def advance(self):
        self.frames += 1
        self.sim.step(self.SUBSTEPS)
        if self.frames % 10 == 0:
            self.sim.check()
        self._update()

    @property
    def bbox(self):
        x0, x1, y0, y1, h = self.ext / MM
        return x1 - x0, y1 - y0, h


class FittedGeo(Geo):
    """One state of a fitted sheet, pillowcases or a set: its own mesh, drawn as one surface or in parts."""
    rgb = tuple(0.80 * c for c in CLOTH_RGB)        # less bright, so the gathers show

    def __init__(self, st: dict):
        dev = wp.get_device()
        self._mesh(st, dev)
        self.worn = st["sleeve"]["band"] if st.get("sleeve") else None
        self._shade(wp.array(st["pos"], dtype=wp.vec3, device=dev))
        self._box(st["bbox_extents_mm"])

    def _mesh(self, st, dev):
        def tris(f):
            return wp.array(f.ravel().astype(np.int32), dtype=wp.int32, device=dev)
        self.every = tris(st["faces"])
        self.idx = tris(st["faces"][st["part"] >= 0])       # the stiffener is drawn by itself, see draw
        parts = [int(k) for k in np.unique(st["part"])]
        self.face_part = wp.array(np.asarray(st["part"]).astype(np.int32), dtype=int, device=dev)
        self.parts = []                                 # first and last point, triangles, part number
        for k in parts:
            f = st["faces"][st["part"] == k]
            self.parts.append((int(f.min()), int(f.max()) + 1, tris(f - f.min()), k))
        self.cloth, self.cloth_n, self.sum = (wp.zeros(len(st["pos"]), dtype=wp.vec3, device=dev) for _ in range(3))
        self.board = None                               # always solid, so it shows when the cloth is see-through
        if parts[0] < 0:
            a, b, self.board_i, _ = self.parts.pop(0)
            self.board, self.board_n = self.cloth[a:b], self.cloth_n[a:b]

    def _shade(self, x):
        self.sum.zero_()
        wp.launch(fitted_fold.k_face_normals, len(self.every) // 3, [x, self.every, self.sum], device=x.device)
        wp.launch(fitted_fold.k_scale, len(x), [x, self.sum, MM, self.cloth, self.cloth_n], device=x.device)

    def shown_parts(self) -> list[int]:
        return [k for *_, k in self.parts] + [cloth_labels.BOARD] * (self.board is not None)

    def pieces(self) -> list[tuple]:
        return [(self.cloth, self.every, self.face_part)]

    def draw_cloth(self, v, opacity: float):
        if not self.coloured:
            super().draw_cloth(v, opacity)
            return
        old = v.objects.get(v._qualify("cloth"))        # left over from another picture
        if old is not None:
            old.hidden = True
        for i, (a, b, idx, k) in enumerate(self.parts):
            v.log_mesh(f"part{i}", self.cloth[a:b], idx, normals=self.cloth_n[a:b], backface_culling=False,
                       color=self.looks[k][1], roughness=0.95, metallic=0.0, opacity=opacity)
        hide_parts(v, len(self.parts))


class FittedLive(FittedGeo, LiveGeo):
    """A sheet folded on its own mesh, as live cloth."""

    SUBSTEPS = 4            # many more points, so fewer pictures a second: each one moves further

    def __init__(self, st: dict, **fabric):
        self.sim = fitted_fold.MeshCloth(st, float(st["th"][0]), **fabric)
        self._mesh(st, self.sim.dev)
        self.worn = st["sleeve"]["band"] if st.get("sleeve") else None
        self.frames = 0
        self._update()

    def _update(self):
        if self.frames % 3 == 0 or self.sim.settled:
            self._box(self.sim.extents())
        self._shade(self.sim.x)


def top_view(st: dict, res: float):
    """Coarse picture from above for the 2D view: runs of (x0, x1, y0, y1, height share). Display only."""
    if "_top" not in st:
        x0, x1, y0, y1, h = st["bbox_extents_mm"]
        c = max(max(x1 - x0, y1 - y0) / 120.0, 1.5 * res)
        if "faces" in st:                               # its points lie further apart than the grid
            c = max(1.5 * c, 16.0 if "hard" in st else 10.0)

        def runs(P, z):
            i, j = (np.floor((P[:, k] - o) / c).astype(int) for k, o in ((0, x0), (1, y0)))
            i, j = i - min(0, i.min()), j - min(0, j.min())
            G = np.full((i.max() + 1, j.max() + 1), -1.0)
            np.maximum.at(G, (i, j), z)
            out = []
            for a, col in enumerate(G):
                cut = np.flatnonzero(np.diff(col)) + 1
                for s, e in zip(np.r_[0, cut], np.r_[cut, len(col)]):
                    if col[s] >= 0:
                        out.append((x0 + a * c, min(x0 + (a + 1) * c, x1), y0 + s * c, min(y0 + e * c, y1), col[s]))
            return out
        P, B = st["pos"], st.get("board_pos")
        st["_top"] = (runs(P, np.round(np.clip(P[:, 2] / max(h, 1e-6), 0, 1) * 4) / 4),
                      [] if B is None else runs(B, np.ones(len(B))))
    return st["_top"]


class App:
    def __init__(self, viewer, plan: dict, path: str | None = None):
        self.run_key = ("", None)       # cache for which_run()
        self.v = viewer
        self.doc, self.paths, self.saves = 0, {0: path}, {0: json.dumps(plan)}   # per opened plan: file, saved text
        self.home = (json.dumps(fp.normalise(fp.RUNS[0][1]())), None)      # what Reset goes back to: plan, file
        self.drawing, self.tool, self.draft = False, "line", None    # 2D drawing: on?, tool, fold line not yet folded
        self.draft_on = None                                         # the state the draft was drawn on
        self.mine, self.items_of, self.items = self.list_runs(), None, []
        self.unit = "mm"
        self.undo, self.redo = [], []
        self.sel = None                 # selected step, or None = follow the finished packet
        self.vi = None                  # state shown (index into run.states), None = last
        self.edit = {}                  # text being typed, not yet applied
        self.disp, self.free_area = (1600, 900), (400, 1250, 60, 800)      # window; part not under panels (px)
        self.coloured = fp.kind_of(plan) == "set"       # every cloth in its own colour, with its name
        self.seen = None                # which parts can be seen: (picture, view, time, part numbers)
        self.rows = [1, 1]              # of buttons above the picture, and of names under them
        self.see, self.toast = False, ("", 0.0, False)
        self.drag = None
        self.dialog = None
        self.shown = None    # results per model; shown = (model name, Geo, bbox)
        self.geo_key, self.geo, self.redraw = None, None, True
        self.bridged = {}               # step number -> that state as drawn
        self.frame_view, self.framed = "iso", None
        self.run = self.pending = self.clean = None
        self.clean_note = ("", False)      # result of "Make a clean fold", failed?
        self.plan = plan
        self.last = json.dumps(plan)
        self.due = time.time() + 0.3    # time of the next recompute (0 = nothing to do); first paint the window
        self.scroll_to = None
        self.last_doc = 0               # each undo entry knows its file, so Save never writes to another run's

    @property
    def path(self):
        return self.paths.get(self.doc)

    @property
    def kind(self) -> str:
        """What the plan being edited folds: flat, fitted, cases or set."""
        return fp.kind_of(self.plan)

    @property
    def mesh(self) -> bool:
        """It is folded on its own mesh, without a board."""
        return self.kind != "flat"

    @property
    def unsaved(self) -> bool:
        return json.dumps(self.plan) != self.saves.get(self.doc)

    # ---------------------------------------------------------------- units and text
    def num(self, mm: float, dec: int | None = None) -> str:
        k, d = UNITS[self.unit]
        s = f"{mm / k:.{d if dec is None else dec}f}"
        return s.rstrip("0").rstrip(".") if "." in s else s

    def fmt(self, mm: float) -> str:
        return f"{self.num(mm)} {self.unit}"

    def exact(self, mm: float) -> str:
        """Result figures keep their last decimal, so the three sizes line up."""
        k, d = UNITS[self.unit]
        return f"{mm / k:.{d}f} {self.unit}"

    def preset(self, name: str) -> str:
        """A standard size in the unit shown. In its own unit it keeps its trade name (60 x 90 in)."""
        if name.endswith(" " + self.unit):
            return name
        title, mm = next((n.split(",")[0], q) for n, *q in SHEETS + FITTED + CASES if n == name)
        return f"{title}, {' x '.join(self.num(v, 0 if self.unit == 'mm' else 1) for v in mm)} {self.unit}"

    def fine(self, mm: float) -> str:
        """A small length, to three figures."""
        return f"{mm / UNITS[self.unit][0]:.3g} {self.unit}"

    def size(self, b) -> str:
        return f"{self.num(b[0])} \u00d7 {self.num(b[1])} \u00d7 {self.num(b[2])} {self.unit}"

    def say(self, text: str, bad: bool = False):
        self.toast = (text, time.time(), bad)

    # ---------------------------------------------------------------- plan changes
    def changed(self):
        now = json.dumps(self.plan)
        if now == self.last:
            return
        self.undo.append((self.last, self.last_doc))
        del self.undo[:-200]
        self.redo.clear()
        self.last, self.last_doc = now, self.doc
        self._restart()

    def _restart(self):
        self.due, self.pending = time.time() + 0.15, None
        self.shown = None
        self.clean, self.clean_note = None, ("", False)

    def step_history(self, src: list, dst: list):
        if src:
            dst.append((self.last, self.last_doc))
            self.last, self.last_doc = src.pop()
            self.doc = self.last_doc
            self.plan = json.loads(self.last)
            self.sel = None if self.sel is None or self.sel >= len(self.plan["steps"]) else self.sel
            self.edit.clear()
            self._restart()

    def set_plan(self, plan: dict, path: str | None, home: bool = True):
        """Show another plan. home: Reset comes back to it."""
        self.doc = max(self.paths) + 1
        self.paths[self.doc], self.saves[self.doc] = path, json.dumps(plan)
        if fp.kind_of(plan) == "set" and self.kind != "set":
            self.coloured = True                    # else as it was, so runs can be compared
        self.plan, self.sel, self.vi, self.draft = plan, None, None, None
        self.edit.clear()
        self.changed()
        self.last_doc = self.doc
        if home:
            self.home = json.dumps(plan), path

    def new_run(self):
        """An empty sequence on the present sheet, ready to draw the first fold."""
        self.set_plan(fp.blank_plan(self.plan), None)
        self.drawing, self.tool = True, "line"

    def tick(self):
        """Work between frames: recompute (one fold at a time), watch the file dialog."""
        if self.due and time.time() >= self.due and self.drag is None:
            self.due, self.pending = 0.0, fp.PlanRun(self.plan, fmt=self.fmt)
        if self.pending is not None:
            t0 = time.time()
            while time.time() - t0 < 0.03 and self.pending.advance():
                pass
            if self.pending.done:
                self.run, self.pending = self.pending, None
                self._absorb()
        if self.clean is not None:
            t0 = time.time()
            while time.time() - t0 < 0.03 and self.clean.advance():
                pass
            if self.clean.done:
                c, self.clean = self.clean, None
                if c.plan is not None:
                    self.plan, self.sel, self.vi = c.plan, None, None
                    self.edit.clear()
                    self.changed()
                self.clean_note = (c, c.plan is None)
        if self.live and not self.live.sim.settled:
            self.live.advance()
            self.shown, self.redraw = ("live", self.live, self.live.bbox), True
        if self.dialog and self.dialog[1].ready():
            kind, dlg = self.dialog
            self.dialog = None
            got = dlg.result()
            got = got[0] if isinstance(got, list) and got else got
            if got:
                self.open(got) if kind == "open" else self.save(got)

    def _absorb(self):
        for mine, theirs in zip(self.plan["steps"], self.run.plan["steps"]):   # a new line got its start position
            if mine["kind"] == "line" and mine["a"] is None and theirs["a"] is not None:
                mine.update(a=theirs["a"], b=theirs["b"], flip=theirs["flip"])
        self.last = json.dumps(self.plan)
        self.vi = None if self.sel is None else self.state_of(self.sel)
        self.redraw = True

    def state_of(self, step: int):
        """Last state that belongs to a step; the newest one before it if the step failed."""
        if self.run is None:
            return None
        got = [i for i, s in enumerate(self.run.states) if s["step"] <= step]
        return got[-1] if got else None

    def select(self, step):
        self.sel = step
        self.vi = None if step is None else self.state_of(step)
        self.shown, self.redraw = None, True

    @property
    def view_i(self) -> int:
        n = len(self.run.states)
        return n - 1 if self.vi is None else min(self.vi, n - 1)

    # ---------------------------------------------------------------- files
    def open(self, path: str):
        try:
            self.set_plan(fp.load_plan(path), path)
            self.say(f"Opened {os.path.basename(path)}")
        except fp.PlanError as ex:
            self.say(str(ex), True)

    def save(self, path: str):
        if not path.lower().endswith(".json"):
            path += ".json"
        try:
            fp.save_plan(self.plan, path)
        except OSError as ex:
            self.say(f"Could not save: {ex}", True)
            return
        self.paths[self.doc], self.saves[self.doc] = path, json.dumps(self.plan)
        self.home = json.dumps(self.plan), path
        self.mine = self.list_runs()
        self.say(f"Saved {os.path.relpath(path, os.path.dirname(HERE)) if path.startswith(MY_RUNS) else os.path.basename(path)}")

    def list_runs(self) -> list[tuple]:
        """(name, file) of the runs saved from the app."""
        out = []
        for f in sorted(os.listdir(MY_RUNS)) if os.path.isdir(MY_RUNS) else []:
            if f.lower().endswith(".json"):
                try:
                    out.append((fp.load_plan(os.path.join(MY_RUNS, f))["name"], os.path.join(MY_RUNS, f)))
                except fp.PlanError as ex:
                    print(ex, file=sys.stderr)
        return out

    def save_run(self):
        """Save to the plan's own file, or as a new one of My runs. Never overwrites another run."""
        if self.path:
            self.save(self.path)
            return
        try:
            os.makedirs(MY_RUNS, exist_ok=True)
        except OSError as ex:
            self.say(f"Could not save: {ex}", True)
            return
        name, n = self.plan["name"].strip() or "My run", 1
        taken = {q.lower() for q, _ in self.mine}
        self.plan["name"] = name
        while self.plan["name"].lower() in taken or os.path.exists(os.path.join(MY_RUNS, self.slug() + ".json")):
            n += 1
            self.plan["name"] = f"{name} {n}"
        self.last = json.dumps(self.plan)
        self.save(os.path.join(MY_RUNS, self.slug() + ".json"))

    def ask_file(self, kind: str):
        from imgui_bundle import portable_file_dialogs as pfd
        folder = os.path.join(os.path.dirname(HERE), "plans")
        flt = ["Fold plan (*.json)", "*.json"]
        if kind == "open":
            self.dialog = kind, pfd.open_file("Open fold plan", folder, flt)
        else:
            self.dialog = kind, pfd.save_file("Save fold plan", self.path or os.path.join(folder, self.slug() + ".json"),
                                              flt)

    def slug(self) -> str:
        return re.sub(r"[^\w-]+", "-", self.plan["name"]).strip("-").lower() or "fold-plan"

    def busy(self) -> bool:
        return self.run is None or self.pending is not None or bool(self.due)

    def export(self, root: str | None = None):
        """result.json (sizes after every step), steps.csv, plan.json and view.png in a new folder."""
        root = root or os.path.join(os.path.dirname(HERE), "exports")
        out = os.path.join(root, f"{self.slug()}-{time.strftime('%Y%m%d-%H%M%S')}")
        try:
            os.makedirs(out, exist_ok=True)
            s = self.run.summary()
            with open(os.path.join(out, "result.json"), "w", encoding="utf-8") as f:
                json.dump(dict(s, plan=self.plan), f, indent=2, ensure_ascii=False)
            with open(os.path.join(out, "steps.csv"), "w", newline="", encoding="utf-8-sig") as f:
                w = csv.writer(f)
                u = [] if self.unit == "mm" else [self.unit]        # the unit shown comes after the mm columns
                k, d = UNITS[self.unit]
                w.writerow(["step", "action"]
                           + [f"{c} ({q})" for q in ["mm"] + u for c in ("width x", "length y", "height")]
                           + [f"{c} ({q})" for q in ["mm"] + u for c in ("height without air", "height shown")])
                w.writerows([r["step"], r["action"], *r["bbox_mm"].values(),
                             *(f"{v / k:.{d}f}" for _ in u for v in st["bbox"]),
                             r["height_mm"]["flat"], r["height_mm"]["shown"],
                             *(f"{v / k:.{d}f}" for _ in u for v in (st["flat_h"], st["shown"][2]))]
                            for r, st in zip(s["stages"], self.run.states))
            fp.save_plan(self.plan, os.path.join(out, "plan.json"))
            from PIL import Image
            Image.fromarray(self.v.get_frame().numpy()).save(os.path.join(out, "view.png"))
        except OSError as ex:
            self.say(f"Could not export: {ex}", True)
            return None
        self.say(f"Exported to {os.path.relpath(out)}")
        return out

    @property
    def live(self):
        """The live cloth, while it is the thing on screen."""
        return self.shown[1] if self.shown and self.shown[0] == "live" else None

    def shown_state(self) -> dict:
        """The step on screen, with cloth spanning hollows. Its size is the exact one."""
        st, p = self.run.states[self.view_i], self.run.params
        if self.run.mesh:
            return st
        old = self.bridged.get(self.view_i)
        if old is None or old[0] is not st:
            try:
                self.bridged[self.view_i] = st, cloth_sim.bridge(st, self.run.shape, float(st["th"][0]), p.board_t,
                                                                p.res)
            except (RuntimeError, MemoryError) as ex:   # out of graphics memory: show the plain fold
                print(ex, file=sys.stderr)
                self.bridged[self.view_i] = st, st
        return self.bridged[self.view_i][1]

    def start_cloth(self):
        """Turn the step on screen into soft cloth and let it settle."""
        p = self.run.params
        st, c = self.shown_state(), self.plan["cloth"]
        look = {"soft": c["soft"], "press": c["live_kpa"], "crease": c["wrinkle"]}
        try:
            geo = FittedLive(st, drape=c["drape"], **look) if self.run.mesh else \
                LiveGeo(st, self.run.shape, p.board_t, float(st["th"][0]), p.res, elasticity=c["elasticity"], **look)
        except (RuntimeError, MemoryError) as ex:       # the graphics card is out of memory
            print(ex, file=sys.stderr)
            self.say("Not enough graphics memory for the live cloth. Choose a coarser precision.", True)
            return
        self.shown, self.redraw = ("live", geo, geo.bbox), True

    # ---------------------------------------------------------------- 3D scene
    def draw_scene(self):
        if not self.redraw or self.run is None:
            return
        if not self.run.states:                     # nothing folded yet: an empty table, not the last picture
            self.redraw = False
            for name in ("cloth", "board", "sleeve", "next_part"):
                old = self.v.objects.get(self.v._qualify(name))
                if old is not None:
                    old.hidden = True
            hide_parts(self.v)
            for name in ("bbox", "next_line"):
                self.v.log_lines(name, None, None, None)
            return
        self.redraw = False
        if self.shown:
            geo = self.shown[1]
        else:
            st = self.run.states[self.view_i]
            if self.geo_key is not st:
                self.geo_key, self.geo = st, FittedGeo(st) if self.run.mesh else \
                    Geo(self.shown_state(), self.run.shape, self.run.params.board_t, float(st["th"][0]),
                        self.run.params.res)
            geo = self.geo
        geo.coloured = self.coloured
        geo.looks = cloth_labels.looks(self.run.kind, getattr(self.run.packet, "kinds", ()),
                                       int(self.run.plan["sheet"]["cases"]))
        # see through: many layers add up, so each one gets fainter the thicker the packet is
        layers = max(1.0, geo.ext[4] / MM / (self.plan["sheet"]["t"] * self.plan["cloth"]["loft"]))
        geo.draw(self.v, 1.0 if not self.see else max(0.008, 1 - 0.35 ** (0.5 / layers)))
        self.v.renderer._shadow_extents = 2.5 * geo.radius     # Newton's default suits a 10 m scene
        self.now = geo
        self.draw_next_fold(geo)
        if self.framed is None or not 0.8 < geo.radius / self.framed[0] < 1.25 or \
                np.linalg.norm(geo.center - self.framed[1]) > 0.3 * geo.radius:
            self.frame(self.frame_view)

    # ---------------------------------------------------------------- step by step
    def go(self, i: int):
        """Show state i: 0 = flat sheet, then the board and every single fold, in order."""
        n = len(self.run.states)
        i = min(max(i, 0), n - 1)
        st = self.run.states[i]
        self.sel = st["step"] if st["step"] >= 0 else None
        self.vi, self.shown, self.redraw = i, None, True
        if i == n - 1 and self.run.ok:
            self.sel = self.vi = None

    def fold_text(self, i: int) -> str:
        """What happened to reach state i, for one single fold (a step can hold several)."""
        st = self.run.states[i]
        if st["step"] < 0:
            return {"fitted": "Lay the halved sheet down", "cases": "Lay the pillowcases on each other"}.get(
                self.run.kind, "Lay the sheet flat")
        rec, step = st["rec"], self.run.plan["steps"][st["step"]]
        if rec is None:
            return fp.describe(step, self.fmt)
        if "axis" in rec:
            side = (("left", "right"), ("front", "back"))[rec["axis"]][int(rec["far"])]
            t = f"Fold {side} part to the {fp.OPPOSITE[side]}"
        else:
            t = fp.describe(step, self.fmt)
        return t + {"rolls": ", board turns over", "folds": ", board folds too"}.get(rec["board"], "")

    def draw_next_fold(self, geo):
        """On the 3D packet: the line of the NEXT fold, with the part that will move shaded."""
        states, i = self.run.states, self.view_i
        rec = states[i + 1]["rec"] if not self.shown and i + 1 < len(states) else None
        line, poly = None, []
        if rec:
            x0, x1, y0, y1, h = geo.ext / MM
            if "a" in rec:
                line = rec
            elif rec["axis"] == 0:
                line = {"a": [rec["pos"], y0], "b": [rec["pos"], y1], "flip": "R" if rec["far"] else "L"}
            else:
                line = {"a": [x0, rec["pos"]], "b": [x1, rec["pos"]], "flip": "L" if rec["far"] else "R"}
            a, u, n, _ = line_frame(line)
            poly = _clip_halfplane([np.array(q) for q in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))], a, n)
            m = 0.06 * max(x1 - x0, y1 - y0)
            cut = _clip_line_to_rect(a, u, (x0 - m, x1 + m, y0 - m, y1 + m))
        if len(poly) < 3 or cut is None:
            self.v.log_lines("next_line", None, None, None)
            self.v.log_mesh("next_part", wp.zeros(3, dtype=wp.vec3), wp.array([0, 1, 2], dtype=wp.int32), hidden=True)
            return
        z = geo.ext[4] + 0.004 * geo.radius
        ends = [wp.array(np.array([[q[0] * MM, q[1] * MM, z]], np.float32), dtype=wp.vec3) for q in cut]
        self.v.log_lines("next_line", *ends, rgb(MAGENTA))
        V = np.array([[q[0] * MM, q[1] * MM, z] for q in poly], np.float32)
        F = np.array([[0, k, k + 1] for k in range(1, len(V) - 1)], np.int32).ravel()
        self.v.log_mesh("next_part", wp.array(V, dtype=wp.vec3), wp.array(F, dtype=wp.int32),
                        normals=wp.array(np.tile([0, 0, 1], (len(V), 1)).astype(np.float32), dtype=wp.vec3),
                        backface_culling=False, color=rgb(MAGENTA), roughness=1.0, metallic=0.0, opacity=0.30)

    def ui_stepper(self):
        """Walk through the folding one fold at a time."""
        ig, s, i, n = self.ig, self.s, self.view_i, len(self.run.states)
        w = ig.get_content_region_avail().x
        p = ig.get_cursor_pos()
        bw, bh = 96 * s, 44 * s
        ig.push_style_var(ig.StyleVar_.frame_padding, (9 * s, 12 * s))
        if self.button("Previous", enabled=i > 0, w=bw, tip="Left arrow key"):
            self.go(i - 1)
        ig.set_cursor_pos((p.x + w - bw, p.y))
        if i < n - 1:
            if self.button("Next", True, w=bw, tip="Right arrow key"):
                self.go(i + 1)
        elif self.button("From start", True, enabled=n > 1, w=bw, tip="Go back to the start"):
            self.go(0)
        ig.pop_style_var()
        i = self.view_i
        head = f"{i} of {n - 1}:  {self.fold_text(i)}" if i else f"Start:  {self.fold_text(0)}"
        if i < n - 1:
            sub, col = f"Next: {self.fold_text(i + 1)}", MAGENTA if self.run.states[i + 1]["rec"] else MUTED
        elif self.run.error:
            sub, col = "The plan stops here. See the message on the right.", RED
        else:
            sub, col = f"Finished: {self.size(self.run.shown)}", ORANGE
        if self.shown:
            head, sub, col = f"Finished, {fp.MODEL_NAMES.get(self.shown[0])}", self.size(self.shown[2]), ORANGE
        if self.live:
            done = self.live.sim.settled
            head = "Soft cloth, settled" if done else "Soft cloth, settling"
            sub = f"{'Settled' if done else 'Now'}: {self.size(self.shown[2])}"
        x, room = p.x + bw + 14 * s, w - 2 * (bw + 14 * s)
        o = ig.get_window_pos()
        dl = ig.get_window_draw_list()
        dl.push_clip_rect((o.x + x, o.y), (o.x + x + room, o.y + bh + 30 * s), True)
        dl.add_text(self.f_bold, 17 * s, (o.x + x, o.y + p.y), self.c(INK), head)
        dl.add_text(self.f_body, 15 * s, (o.x + x, o.y + p.y + 23 * s), self.c(col), sub)
        dl.pop_clip_rect()

    def frame(self, view: str):
        self.frame_view, g, cam = view, self.now, self.v.camera
        d = {"iso": (0.62, -1.0, 0.80), "top": (0.0, -0.02, 1.0), "front": (0.0, -1.0, 0.12),
             "side": (1.0, 0.0, 0.12)}[view]
        d = np.array(d) / np.linalg.norm(d)
        x0, x1, y0, y1, h = g.ext
        corners = [np.array([x, y, z]) for x in (x0, x1) for y in (y0, y1) for z in (0.0, h)]
        W, H = self.disp
        L, R, T, B = self.free_area
        dist = 1.2 * g.radius
        look = g.center.copy()
        for _ in range(60):                 # step back until every corner of the box is inside the free area
            cam.near, cam.far = dist * 0.02, dist * 60
            self.v.set_camera(wp.vec3(*map(float, look + d * dist)))
            cam.look_at(wp.vec3(*map(float, look)))
            cam.sync_pivot_to_view(dist)
            k = 2 * dist * math.tan(math.radians(cam.fov) / 2) / H      # metres per pixel at the pivot
            cam.pan(-((L + R) - W) / 2 * k, ((T + B) - H) / 2 * k)
            q = [self.project(c) for c in corners]
            if all(p is not None and L < p[0] < R and T < p[1] < B for p in q):
                break
            dist *= 1.05
        self.framed = (g.radius, g.center)

    def project(self, q):
        cam = self.v.camera
        c = np.append(q, 1.0) @ np.asarray(cam.get_view_matrix()).reshape(4, 4) \
            @ np.asarray(cam.get_projection_matrix()).reshape(4, 4)
        if c[3] <= 1e-6:
            return None
        return np.array([(c[0] / c[3] + 1) / 2 * self.disp[0], (1 - c[1] / c[3]) / 2 * self.disp[1]])

    def find_seen(self) -> set:
        """Numbers of the parts that can be seen from here. Looked up again at most 4 times a second while the view turns."""
        g, cam, t = self.now, self.v.camera, time.time()
        PV = np.asarray(cam.get_view_matrix(), float).reshape(4, 4) @ np.asarray(cam.get_projection_matrix(), float).reshape(4, 4)
        key = PV.tobytes(), self.see, self.disp, g.frames
        old = self.seen
        if old and old[0] is g and (old[1] == key or t - old[2] < 0.25):
            return old[3]
        if self.see:
            got = set(g.shown_parts())
        else:
            x0, x1, y0, y1, h = g.ext
            L, R, T, B = self.picture
            q = [self.project(np.array([x, y, z])) for x in (x0, x1) for y in (y0, y1) for z in (0.0, h)]
            if all(p is not None for p in q):           # only look where the packet is
                lo, hi = np.min(q, 0), np.max(q, 0)
                L, R, T, B = max(L, lo[0]), min(R, hi[0]), max(T, lo[1]), min(B, hi[1])
            got = set()
            if R > L and B > T:
                X, Y = np.meshgrid(np.linspace(L, R, 128), np.linspace(T, B, 128))
                ndc = np.stack([2 * X / self.disp[0] - 1, 1 - 2 * Y / self.disp[1], np.zeros_like(X), np.ones_like(X)], -1)
                far = ndc @ np.linalg.inv(PV)
                eye = np.array([float(v) for v in cam.pos])
                ray = far[..., :3] / far[..., 3:] - eye
                got = g.finder().seen(eye, ray / np.linalg.norm(ray, axis=2, keepdims=True))
        self.seen = g, key, t, got
        return got

    def name_labels(self):
        """The name of every cloth beside its colour."""
        g, s, seen = self.now, self.s, self.find_seen()
        dl, fs, h = self.ig.get_background_draw_list(), 15 * s, 28 * s
        L, R, T, B = self.picture
        x, y, rows, chips = L, T, 1, []
        for k in g.shown_parts():
            name, color = g.looks[k]
            text = name if k in seen else f"{name}, hidden"
            w = self.measure(self.f_body, fs, text).x + 38 * s
            if x > L and x + w > R:
                x, y, rows = L, y + h + 6 * s, rows + 1
            chips.append((k, text, color, x, y, w))
            x += w + 8 * s
        self.rows[1] = rows
        for k, text, color, x, y, w in chips:
            dl.add_rect_filled((x, y), (x + w, y + h), self.c(FIELD, 0.95), 4 * s)
            dl.add_rect_filled((x + 9 * s, y + 6 * s), (x + 25 * s, y + 22 * s),
                               self.ig.color_convert_float4_to_u32(self.ig.ImVec4(*cloth_labels.swatch(color), 1)), 3 * s)
            dl.add_text(self.f_body, fs, (x + 31 * s, y + 4 * s), self.c(INK if k in seen else MUTED), text)

    def dimension_labels(self):
        """Width, length and height written on the box edges nearest the camera."""
        ig, g = self.ig, self.now
        x0, x1, y0, y1, h = g.ext
        cam = np.array([float(v) for v in self.v.camera.pos])
        xe = x1 if cam[0] >= g.center[0] else x0
        ye = y1 if cam[1] > g.center[1] else y0
        xo = x0 if xe == x1 else x1
        bbox = self.shown[2] if self.shown else self.run.states[self.view_i]["shown"]
        mid = self.project(g.center)
        if mid is None:
            return
        dl = ig.get_background_draw_list()
        for name, v, q, e in (("W", bbox[0], ((x0 + x1) / 2, ye, 0), ((x0, ye, 0), (x1, ye, 0))),
                              ("L", bbox[1], (xe, (y0 + y1) / 2, 0), ((xe, y0, 0), (xe, y1, 0))),
                              ("H", bbox[2], (xo, ye, h / 2), None)):
            p = self.project(np.array(q))
            if p is None:
                continue
            if e:       # an edge seen end-on has no readable length in this view
                e0, e1 = self.project(np.array(e[0])), self.project(np.array(e[1]))
                if e0 is None or e1 is None or abs(e1 - e0).max() < 0.12 * self.disp[1]:
                    continue
            out = p - mid
            p = p + out / max(np.linalg.norm(out), 1.0) * 34 * self.s
            text, fs = f"{name}  {self.exact(v)}", 17 * self.s
            w = self.measure(self.f_num, fs, text)
            m = w.x / 2 + 14 * self.s           # keep the whole label clear of the side panels
            p[0] = np.clip(p[0], 404 * self.s + m, self.disp[0] - 346 * self.s - m)
            a = (p[0] - w.x / 2 - 8 * self.s, p[1] - w.y / 2 - 4 * self.s)
            dl.add_rect_filled(a, (a[0] + w.x + 16 * self.s, a[1] + w.y + 8 * self.s), self.c(FIELD, 0.95), 4 * self.s)
            dl.add_text(self.f_num, fs, (a[0] + 8 * self.s, a[1] + 4 * self.s), self.c(ORANGE), text)

    # ---------------------------------------------------------------- look
    def setup_ui(self):
        gui = self.v.gui
        self.ig = ig = gui.ui.imgui
        ig.get_io().set_ini_filename(None)      # fixed layout: nothing to remember, no imgui.ini written
        fonts, win = ig.get_io().fonts, os.path.join(os.environ.get("WINDIR", "C:/Windows"), "Fonts")

        def font(*names):
            for n in names:
                if os.path.exists(os.path.join(win, n)):
                    return fonts.add_font_from_file_ttf(os.path.join(win, n), 16.0)
            return fonts.add_font_default()
        self.f_body, self.f_bold = font("segoeui.ttf"), font("seguisb.ttf", "segoeuib.ttf")
        self.f_num = font("bahnschrift.ttf", "seguisb.ttf")
        gui.ui._setup_dark_style = self.theme   # re-applied by Newton when the display scale changes
        gui.ui._apply_dpi_scaling()
        gui._render_ui = self.ui
        gui.handle_key_press = lambda *a, **k: None         # Esc must not close the window mid-demo
        gui.update_camera_from_keys = lambda *a, **k: None
        gui.handle_mouse_drag = self.mouse_drag
        r = self.v.renderer
        r.draw_sky, r.sky_upper, r.sky_lower = False, rgb(SCENE), rgb(SCENE)
        r.line_width, r.exposure = 2.5, 1.15
        r.ambient_sky, r.ambient_ground = (0.55, 0.57, 0.62), (0.22, 0.23, 0.27)
        sun = np.array([-0.55, -0.35, 0.75])
        r._sun_direction = sun / np.linalg.norm(sun)
        r.set_title("Welspun")

    def theme(self):
        ig = self.ig
        st, C = ig.get_style(), ig.Col_
        ig.style_colors_light()
        st.window_padding, st.frame_padding, st.item_spacing = (16, 12), (9, 5), (8, 6)
        st.item_inner_spacing, st.cell_padding = (6, 4), (6, 4)
        st.window_rounding = st.child_rounding = st.scrollbar_rounding = 0.0
        st.frame_rounding = st.popup_rounding = st.grab_rounding = 4.0
        st.window_border_size, st.child_border_size, st.frame_border_size, st.popup_border_size = 0, 1, 1, 1
        st.scrollbar_size, st.disabled_alpha = 11, 0.45
        for col, h, a in ((C.text, INK, 1), (C.text_disabled, MUTED, 1), (C.window_bg, PANEL, 1), (C.child_bg, PANEL, 0),
                          (C.popup_bg, FIELD, 1), (C.border, LINE, 1), (C.border_shadow, INK, 0), (C.frame_bg, FIELD, 1),
                          (C.frame_bg_hovered, FIELD, 1), (C.frame_bg_active, FIELD, 1), (C.button, FIELD, 1),
                          (C.button_hovered, TINT, 1), (C.button_active, LINE, 1), (C.header, TINT, 1),
                          (C.header_hovered, TINT, 1), (C.header_active, LINE, 1), (C.check_mark, ACTION, 1),
                          (C.slider_grab, ACTION, 1), (C.slider_grab_active, ACTION_HI, 1), (C.separator, LINE, 1),
                          (C.scrollbar_bg, PANEL, 0), (C.scrollbar_grab, LINE, 1), (C.nav_cursor, ACTION_HI, 1),
                          (C.text_selected_bg, "#B9D3F0", 1), (C.drag_drop_target, ACTION_HI, 1)):
            st.set_color_(col, ig.ImVec4(*rgb(h), a))

    def c(self, h: str, a: float = 1.0) -> int:
        return self.ig.color_convert_float4_to_u32(self.ig.ImVec4(*rgb(h), a))

    def mouse_drag(self, x, y, dx, dy, buttons, to_fb, modifiers=0):
        """Left drag turns the packet, right or middle drag moves it (wheel zooms)."""
        import pyglet
        gui, cam = self.v.gui, self.v.camera
        if gui.should_ignore_mouse_input():
            return
        if buttons & pyglet.window.mouse.LEFT:
            cam.orbit(delta_yaw=-dx * 0.25, delta_pitch=dy * 0.25)
        elif buttons & (pyglet.window.mouse.RIGHT | pyglet.window.mouse.MIDDLE):
            k = gui._camera_pan_scale()
            cam.pan(-dx * k, -dy * k)

    # ---------------------------------------------------------------- small widgets
    def text(self, t: str, color: str = INK, font=None, size: float = 16, wrap: bool = True):
        ig = self.ig
        ig.push_font(font or self.f_body, size)
        ig.push_style_color(ig.Col_.text, self.c(color))
        if wrap:
            ig.push_text_wrap_pos(0.0)
        ig.text_unformatted(t)
        if wrap:
            ig.pop_text_wrap_pos()
        ig.pop_style_color()
        ig.pop_font()

    def measure(self, font, px: float, t: str, wrap: float = -1.0):
        self.ig.push_font(font, px / self.s)
        z = self.ig.calc_text_size(t, False, wrap)
        self.ig.pop_font()
        return z

    def right(self, w: float):
        """Continue the current row, right-aligned for something w wide."""
        ig = self.ig
        ig.same_line()
        ig.set_cursor_pos_x(ig.get_cursor_pos_x() + max(0.0, ig.get_content_region_avail().x - w))

    def heading(self, t: str):
        self.text(t, INK, self.f_num, 19)

    def button(self, label: str, primary=False, enabled=True, w: float = 0.0, tip: str = "") -> bool:
        ig = self.ig
        ig.begin_disabled(not enabled)
        if primary:
            for col, h in ((ig.Col_.button, ACTION), (ig.Col_.button_hovered, ACTION_HI), (ig.Col_.button_active, INK),
                           (ig.Col_.text, FIELD)):
                ig.push_style_color(col, self.c(h))
        hit = ig.button(label, (w, 0))
        if primary:
            ig.pop_style_color(4)
        ig.end_disabled()
        if tip and ig.is_item_hovered(ig.HoveredFlags_.delay_short | ig.HoveredFlags_.allow_when_disabled):
            ig.set_tooltip(tip)
        return hit

    def seg(self, key: str, options, value, w: float | None = None):
        """One choice out of a few, all visible. Returns the (possibly new) value."""
        ig = self.ig
        w = (w or ig.get_content_region_avail().x) / len(options)
        ig.push_style_var(ig.StyleVar_.item_spacing, (0, ig.get_style().item_spacing.y))
        ig.push_style_var(ig.StyleVar_.frame_rounding, 0.0)
        for i, (k, label) in enumerate(options):
            on = k == value
            if i:
                ig.same_line()
            if on:
                for col in (ig.Col_.button, ig.Col_.button_hovered):
                    ig.push_style_color(col, self.c(ACTION))
                ig.push_style_color(ig.Col_.text, self.c(FIELD))
            if ig.button(f"{label}##{key}{k}", (w, 0)):
                value = k
            if on:
                ig.pop_style_color(3)
        ig.pop_style_var(2)
        return value

    def number(self, key: str, value: float, suffix: str, scale: float = 1.0, dec: int = 1, w: float = -1.0):
        """Number field applied on Enter or when leaving the field, so half-typed values never fold."""
        ig = self.ig
        shown = self.edit.get(key, value / scale)
        txt = f"{shown:.{dec}f}".rstrip("0").rstrip(".") if dec else f"{shown:.0f}"
        d = len(txt.split(".")[1]) if "." in txt else 0
        ig.set_next_item_width(w)
        ch, v = ig.input_float(f"##{key}", shown, 0.0, 0.0, f"%.{d}f{' ' + suffix.replace('%', '%%') if suffix else ''}",
                               ig.InputTextFlags_.auto_select_all)
        if ch:
            self.edit[key] = v
        if ig.is_item_deactivated():
            if key not in self.edit:
                return value
            v = self.edit.pop(key)
            # the rounded figure on screen typed again is no change: 8.858 in stays the 225 mm it stands for
            return value if scale != 1.0 and abs(v - round(value / scale, dec)) < 1e-6 * max(1.0, abs(v)) else v * scale
        return value

    def column(self, i: int, w: float):
        """Start column i of a row of equal columns w wide, all with the same top."""
        ig = self.ig
        if i == 0:
            self.row = ig.get_cursor_pos()
        ig.set_cursor_pos((self.row.x + i * (w + ig.get_style().item_spacing.x), self.row.y))
        ig.begin_group()

    def column_end(self):
        self.ig.end_group()

    def dims(self, d: dict, fields, cols: int | None = None):
        """A row of labelled length fields that write straight into the plan."""
        ig = self.ig
        n = cols or len(fields)
        gap = ig.get_style().item_spacing.x
        w = (ig.get_content_region_avail().x - gap * (n - 1)) / n
        for i, (key, label) in enumerate(fields):
            self.column(i % n, w)
            self.text(label, MUTED, size=14, wrap=False)
            k, dec = UNITS[self.unit][0], FIELD_DEC[self.unit]
            v = self.number(f"{id(d)}{key}", d[key], self.unit, k, dec + (1 if key == "t" else 0), w)
            self.column_end()
            if v != d[key]:
                d[key] = v
                self.changed()

    # ---------------------------------------------------------------- window
    def ui(self):
        ig = self.ig
        self.s = s = self.v.gui.ui.dpi_scale
        io = ig.get_io()
        self.disp = W, H = io.display_size.x, io.display_size.y
        ig.push_font(self.f_body, 16)
        top, left, right, strip, bar = 54 * s, 404 * s, 346 * s, 94 * s, 64 * s
        tools = 40 * s + 38 * s * (self.rows[0] - 1)
        names = 34 * s * self.rows[1] if self.coloured else 0.0
        self.free_area = (left + 56 * s, W - right - 56 * s, top + 26 * s + tools + names, H - strip - bar - 42 * s)
        self.picture = (left + 14 * s, W - right - 14 * s, top + 18 * s + tools, H - strip - bar)   # not under panels
        F = ig.WindowFlags_
        flags = F.no_decoration | F.no_move | F.no_saved_settings | F.no_bring_to_front_on_focus
        ready = self.run is not None and bool(self.run.states)
        if ready and not self.drawing:
            if self.coloured and self.now.looks:
                self.name_labels()
            self.dimension_labels()

        def panel(name, x, y, w, h, body, pad=(16, 14), extra=0):
            ig.set_next_window_pos((x, y))
            ig.set_next_window_size((w, h))
            ig.push_style_var(ig.StyleVar_.window_padding, (pad[0] * s, pad[1] * s))
            ig.begin(name, None, flags | extra)
            ig.pop_style_var()
            body()
            ig.end()
        panel("top", 0, 0, W, top, self.ui_top, (16, 10))
        scroll = F.no_decoration & ~F.no_scrollbar
        flags = scroll | F.no_move | F.no_saved_settings | F.no_bring_to_front_on_focus
        panel("inputs", 0, top + s, left, H - top - s, self.ui_inputs)
        panel("result", W - right, top + s, right, H - top - s, self.ui_result)
        if ready:
            panel("states", left + s, H - strip, W - left - right - 2 * s, strip, self.ui_strip, (12, 10),
                  F.horizontal_scrollbar)
            panel("stepper", left + s, H - strip - bar, W - left - right - 2 * s, bar, self.ui_stepper, (12, 10),
                  F.no_scrollbar)
            if self.drawing:
                panel("draw", left + s, top + s, W - left - right - 2 * s, H - strip - bar - top - 2 * s, self.ui_draw,
                      (16, 12), F.no_scrollbar)
            else:
                panel("views", left + 14 * s, top + 14 * s, min(760 * s, W - left - right - 28 * s), tools,
                      self.ui_views, (0, 0), F.no_background | F.no_scrollbar)
        if not io.want_text_input:
            for chord, act in ((ig.Key.z, lambda: self.step_history(self.undo, self.redo)),
                               (ig.Key.y, lambda: self.step_history(self.redo, self.undo)),
                               (ig.Key.s, self.save_run),
                               (ig.Key.o, lambda: self.ask_file("open"))):
                if io.key_ctrl and ig.is_key_pressed(chord, False):
                    act()
            if ready and not self.busy():
                for k, d in ((ig.Key.left_arrow, -1), (ig.Key.right_arrow, 1)):
                    if ig.is_key_pressed(k):
                        self.go(self.view_i + d)
            if self.sel is not None and ig.is_key_pressed(ig.Key.delete, False):
                self.remove(self.sel)
        ig.pop_font()

    def ui_top(self):
        ig, s = self.ig, self.s
        ig.align_text_to_frame_padding()
        self.text("Welspun", INK, self.f_num, 22, wrap=False)
        ig.same_line(0, 24 * s)
        ig.set_next_item_width(230 * s)
        _, name = ig.input_text("##name", self.plan["name"])
        self.plan["name"] = name
        if ig.is_item_deactivated_after_edit():
            self.changed()
        ig.same_line()
        if self.button("Open", tip="Open a saved plan (Ctrl+O)"):
            self.ask_file("open")
        ig.same_line()
        if self.button("Save", tip="Save to this run's file, or as a new one of My runs (Ctrl+S)"):
            self.save_run()
        ig.same_line()
        if self.button("Save as", tip="Choose the file and folder"):
            self.ask_file("save")
        ig.same_line()
        if self.button("Undo", enabled=bool(self.undo), tip="Ctrl+Z"):
            self.step_history(self.undo, self.redo)
        ig.same_line()
        if self.button("Redo", enabled=bool(self.redo), tip="Ctrl+Y"):
            self.step_history(self.redo, self.undo)
        ig.same_line()
        if self.button("Reset", tip="Back to the run you opened or saved last. Undo brings your changes back."):
            self.set_plan(json.loads(self.home[0]), self.home[1], home=False)
        text, t0, bad = self.toast
        if text and time.time() - t0 < (12 if bad else 6):
            ig.same_line(0, 18 * s)
            p = ig.get_cursor_screen_pos()
            ig.push_clip_rect(p, (self.disp[0] - 380 * s, p.y + 40 * s), True)
            self.text(text, RED if bad else MUTED, wrap=False)
            ig.pop_clip_rect()
        ig.same_line(self.disp[0] - (16 + 150 + 12 + 130 + 48) * s)
        self.text("Units", MUTED, wrap=False)
        ig.same_line(self.disp[0] - (16 + 150 + 12 + 130) * s)
        u = self.seg("unit", [(k, k) for k in UNITS], self.unit, 150 * s)
        if u != self.unit:
            self.unit = u
            self.edit.clear()
        ig.same_line(0, 12 * s)
        if self.button("Export result", True, enabled=not self.busy() and bool(self.run.states), w=130 * s,
                       tip="Sizes, step list, plan and picture in a new folder"):
            self.export()

    # ---------------------------------------------------------------- left: sheet, board, sequence
    def which_run(self):
        k = json.dumps(self.plan)
        if self.run_key[0] != k:
            self.run_key = k, fp.run_of(self.plan)
        return self.run_key[1]

    def ui_inputs(self):
        ig, s = self.ig, self.s
        self.heading("Ready-made runs")
        now = self.which_run()
        w = (ig.get_content_region_avail().x - ig.get_style().item_spacing.x) / 2
        for i, (name, make, tip) in enumerate(fp.RUNS):
            if i % 2:
                ig.same_line()
            if self.button(name, i == now, w=w, tip=tip(self.fmt) if callable(tip) else tip) and i != now:
                self.set_plan(fp.normalise(make()), None)
        ig.dummy((0, 4 * s))
        self.heading("My runs")
        if self.button("New run", w=w, tip="Start with a flat sheet and draw every fold yourself"):
            self.new_run()
        ig.same_line()
        dirty = self.unsaved and bool(self.plan["steps"])
        if self.button("Save run", dirty, enabled=dirty or (not self.path and bool(self.plan["steps"])), w=w,
                       tip="Keep this sheet, board and sequence under the name in the top bar (Ctrl+S)"):
            self.save_run()
        for i, (name, path) in enumerate(self.mine):
            if i % 2:
                ig.same_line()
            if self.button(f"{name}##{path}", path == self.path, w=w, tip=name) and path != self.path:
                self.open(path)
                break
        P = self.plan
        ig.dummy((0, 4 * s))
        self.heading("Sheet")
        kind = self.seg("kind", KINDS, self.kind)
        if kind != self.kind:
            self.switch_sheet(kind)
            P = self.plan
        if self.mesh:
            {"fitted": self.ui_fitted, "cases": self.ui_cases, "set": self.ui_set}[self.kind]()
            ig.dummy((0, 4 * s))
            self.ui_sequence()
            ig.dummy((0, 6 * s))
            if ig.collapsing_header("Cloth and accuracy"):
                self.ui_cloth()
            return
        cur = next((n for n, w, l_ in SHEETS if (P["sheet"]["w"], P["sheet"]["l"]) == (w, l_)), "Custom size")
        ig.set_next_item_width(-1)
        if ig.begin_combo("##sheet", cur if cur == "Custom size" else self.preset(cur)):
            for n, w, l_ in SHEETS:
                if ig.selectable(self.preset(n), n == cur)[0]:
                    P["sheet"].update(w=float(w), l=float(l_))
                    self.changed()
            ig.end_combo()
        self.dims(P["sheet"], [("w", "Width"), ("l", "Length"), ("t", "Thickness")])
        ig.dummy((0, 4 * s))
        self.heading("Board")
        b = P["board"]
        self.dims(b, [("w", "Width"), ("l", "Length"), ("t", "Thickness")])
        self.ui_board_place()
        for key, label in (("turned", "Turn 90\u00b0"), ("foldable", "Board can be folded")):
            ch, b[key] = ig.checkbox(label, b[key])
            ig.same_line(0, 18 * s)
            if ch:
                self.changed()
        ig.new_line()
        ig.dummy((0, 4 * s))
        self.ui_sequence()
        ig.dummy((0, 6 * s))
        if ig.collapsing_header("Cloth and accuracy"):
            self.ui_cloth()

    def switch_sheet(self, kind: str):
        """Change what is folded. The folds that work on both stay; Undo brings the rest back. A set starts empty."""
        q = copy.deepcopy(self.plan)
        size = {"fitted": FITTED[2][1:], "cases": (*CASES[0][1:], 0)}.get(kind, (*SHEETS[2][1:], 0))
        q["sheet"].update(zip(("w", "l", "drop"), map(float, size)), cases=2.0 if kind == "cases" else 0.0)
        q["set"] = kind == "set"
        q["steps"] = [] if "set" in (kind, self.kind) else [t for t in q["steps"] if works(kind, t["kind"])]
        if q["set"]:
            q["name"] = "My set"
        gone = len(self.plan["steps"]) - len(q["steps"])
        self.set_plan(q, None, home=False)
        if gone:
            self.say(f"{gone} step{'s' * (gone > 1)} left out. Undo brings {'them' if gone > 1 else 'it'} back.")

    def ui_fitted(self):
        ig, d = self.ig, self.plan["sheet"]
        cur = next((n for n, *q in FITTED if [d["w"], d["l"], d["drop"]] == q), "Custom size")
        ig.set_next_item_width(-1)
        if ig.begin_combo("##fitted", cur if cur == "Custom size" else self.preset(cur)):
            for n, w, l_, drop in FITTED:
                if ig.selectable(self.preset(n), n == cur)[0]:
                    d.update(w=float(w), l=float(l_), drop=float(drop))
                    self.changed()
            ig.end_combo()
        self.dims(d, [("w", "Mattress width"), ("l", "Mattress length"), ("drop", "Wall height"), ("t", "Thickness")], 2)
        self.text("Starts halved, one end tucked into the other, with the elastic pulled in.", MUTED, size=14)

    def ui_cases(self):
        ig, d = self.ig, self.plan["sheet"]
        cur = next((n for n, *q in CASES if [d["w"], d["l"]] == q), "Custom size")
        ig.set_next_item_width(-1)
        if ig.begin_combo("##cases", cur if cur == "Custom size" else self.preset(cur)):
            for n, w, l_ in CASES:
                if ig.selectable(self.preset(n), n == cur)[0]:
                    d.update(w=float(w), l=float(l_))
                    self.changed()
            ig.end_combo()
        self.dims(d, [("w", "Width"), ("l", "Length"), ("t", "Thickness")])
        ig.align_text_to_frame_padding()
        self.text("Pillowcases folded together", MUTED, size=14, wrap=False)
        ig.same_line()
        n = int(d["cases"])
        if self.button(" - ##cases", enabled=n > 1):
            n -= 1
        ig.same_line()
        self.text(str(int(d["cases"])), INK, self.f_num, wrap=False)
        ig.same_line()
        if self.button(" + ##cases", enabled=n < 6):
            n += 1
        if n != d["cases"]:
            d["cases"] = float(n)
            self.changed()
        self.text("Each one is a bag of two layers. The opening is at the back.", MUTED, size=14)

    def ui_set(self):
        self.text("Saved runs placed on each other, then folded together. The first one lies at the bottom and is the "
                  "one that closes over the others. A change to a saved run shows here the next time the set is folded.",
                  MUTED, size=14)

    def ui_board_place(self):
        """Board position as the distance from the cloth's left and front edges (kept as an offset from centre)."""
        ig, b = self.ig, self.plan["board"]
        at = next((i for i, q in enumerate(self.plan["steps"]) if q["kind"] == "board"), None)
        k = self.state_of(at - 1) if at is not None and self.run and self.run.states else None
        if k is None:
            self.text("Add 'Place the board' to the sequence to position it.", MUTED, size=14)
            return
        x0, x1, y0, y1, _ = self.run.states[k]["bbox_extents_mm"]      # the cloth just before the board
        pos = self.board_pos((x1 - x0, y1 - y0))
        w = (ig.get_content_region_avail().x - 2 * ig.get_style().item_spacing.x) / 3
        u, dec = UNITS[self.unit][0], FIELD_DEC[self.unit]
        for i, (key, label) in enumerate((("left", "From left edge"), ("front", "From front edge"))):
            self.column(i, w)
            self.text(label, MUTED, size=14, wrap=False)
            v = self.number(f"place{key}", pos[i], self.unit, u, dec, w)
            self.column_end()
            if v != pos[i]:
                b[key], b[("dx", "dy")[i]] = round(v, 3), 0.0
                self.changed()
        self.column(2, w)
        self.text(" ", size=14)
        if self.button("Centre", enabled=any((b["dx"], b["dy"], b["left"] is not None, b["front"] is not None)), w=w,
                       tip="Keep the board in the middle of the cloth"):
            b.update(dx=0.0, dy=0.0, left=None, front=None)
            self.changed()
        self.column_end()

    def board_pos(self, cloth):
        """Distance of the board from the left and front edges of a cloth of this size."""
        b, size = self.plan["board"], fp.board_size(self.plan)
        return [b[e] if b[e] is not None else (cloth[i] - size[i]) / 2 + b[d]
                for i, (e, d) in enumerate((("left", "dx"), ("front", "dy")))]

    def ui_sequence(self):
        ig, s = self.ig, self.s
        steps = self.plan["steps"]
        self.heading("Fold sequence")
        self.right(204 * s)
        if self.button("Add a fold", True, w=102 * s):
            ig.open_popup("add")
        ig.same_line(0, 6 * s)
        if self.button("Templates", enabled=not self.mesh, w=96 * s, tip="Replace the sequence with a ready-made one"):
            ig.open_popup("templates")
        if ig.begin_popup("templates"):
            for name, seq in fp.TEMPLATES.items():
                if ig.menu_item_simple(name):
                    self.plan["steps"] = fp.normalise({"steps": seq})["steps"]
                    self.sel = self.vi = None
                    self.changed()
            ig.end_popup()
        ig.set_next_window_size((360 * s, 0))
        if ig.begin_popup("add"):
            for kind, name, hint in ADD:
                off = kind in ("board", "sleeve", "open") and any(q["kind"] == kind for q in steps)
                if off or not works(self.kind, kind):
                    continue
                p = ig.get_cursor_screen_pos()
                if ig.selectable(f"##add{kind}", False, 0, (0, 44 * s))[0]:
                    self.add(kind)
                dl = ig.get_window_draw_list()
                dl.add_text(self.f_bold, 16 * s, (p.x + 6 * s, p.y + 2 * s), self.c(INK), name)
                dl.add_text(self.f_body, 14 * s, (p.x + 6 * s, p.y + 22 * s), self.c(MUTED), hint)
            ig.end_popup()
        ig.push_style_var(ig.StyleVar_.item_spacing, (8 * s, 2 * s))
        for i in range(len(self.plan["steps"])):
            if i < len(self.plan["steps"]):     # a template, a removal or a move can change the list mid-frame
                self.ui_step(i)
        ig.pop_style_var()

    def add(self, kind: str):
        steps = self.plan["steps"]
        last = next((k for k, q in enumerate(steps) if q["kind"] == "sleeve"), len(steps))     # stays the last step
        at = last if self.sel is None or kind == "sleeve" else min(self.sel + 1, last)
        steps.insert(at, fp.new_step(kind))
        if kind == "place":                 # the first run that is not in the set yet
            used, free = {q["run"] for q in steps if q["kind"] == "place"}, self.placeable()
            steps[at]["run"] = next((f for _, f in free if f not in used), free[0][1] if free else "")
        self.sel = at
        self.changed()

    def placeable(self) -> list[tuple]:
        """(name, file name) of the saved runs that can be an item of a set."""
        if self.mine is not self.items_of:          # looked up again when a run was saved
            self.items_of, self.items = self.mine, [(n, os.path.basename(p)) for n, p in self.mine
                                                    if not fp.load_plan(p)["set"]]
        return self.items

    def remove(self, i: int):
        del self.plan["steps"][i]
        self.sel = None if not self.plan["steps"] else max(0, i - 1)
        self.changed()

    def move(self, i: int, j: int):
        steps = self.plan["steps"]
        if 0 <= j < len(steps) and i != j:
            steps.insert(j, steps.pop(i))
            self.sel = j
            self.changed()

    def ui_step(self, i: int):
        ig, s = self.ig, self.s
        st, on = self.plan["steps"][i], self.sel == i
        w = ig.get_content_region_avail().x
        sub, col = "", MUTED
        if self.busy():
            sub = "Updating"
        elif self.run.error and self.run.error[0] == i:
            sub, col = self.run.error[1], RED
        elif self.run.error and self.run.error[0] < i:
            sub = "Not reached"
        else:
            k = self.state_of(i)
            if k is not None:
                sub = self.size(self.run.states[k]["shown"])
        tw = w - 44 * s
        sh = self.measure(self.f_body, 14 * s, sub, tw).y if sub else 0
        h = 31 * s + sh
        p = ig.get_cursor_screen_pos()
        if ig.invisible_button(f"##step{i}", (w, h)):
            self.select(None if on else i)
        hov = ig.is_item_hovered()
        if ig.begin_drag_drop_source():
            ig.set_drag_drop_payload_py_id("step", i)
            ig.text_unformatted(fp.describe(st, self.fmt))
            ig.end_drag_drop_source()
        if ig.begin_drag_drop_target():
            got = ig.accept_drag_drop_payload_py_id("step")
            if got is not None:
                self.move(got.data_id, i)
            ig.end_drag_drop_target()
        dl = ig.get_window_draw_list()
        if on or hov:
            dl.add_rect_filled(p, (p.x + w, p.y + h), self.c(TINT, 1.0 if on else 0.6), 4 * s)
        dot = self.c(RED if col == RED else BLUE if st["kind"] == "board" else ACTION)
        dl.add_circle_filled((p.x + 18 * s, p.y + 18 * s), 11 * s, dot)
        n = str(i + 1)
        nw = self.measure(self.f_num, 14 * s, n)
        dl.add_text(self.f_num, 14 * s, (p.x + 18 * s - nw.x / 2, p.y + 18 * s - nw.y / 2), self.c(FIELD), n)
        dl.add_text(self.f_bold if on else self.f_body, 16 * s, (p.x + 38 * s, p.y + 5 * s), self.c(INK),
                    fp.describe(st, self.fmt))
        if sub:
            dl.add_text(self.f_body, 14 * s, (p.x + 38 * s, p.y + 26 * s), self.c(col), sub, tw)
        if on:
            ig.indent(38 * s)
            ig.push_style_var(ig.StyleVar_.item_spacing, (8 * s, 6 * s))
            ig.push_id(i)
            self.ui_step_editor(i, self.plan["steps"][i])
            ig.pop_id()
            ig.pop_style_var()
            ig.unindent(38 * s)
            ig.dummy((0, 4 * s))

    def ui_step_editor(self, i: int, st: dict):
        ig, s = self.ig, self.s
        old = json.dumps(st)
        k = st["kind"]
        full = ig.get_content_region_avail().x
        lab = {"half": "Side that moves", "flap": "Side that moves", "edge": "Side that moves", "roll": "Roll towards",
               "close": "End that moves"}
        if k in lab:
            self.text(lab[k], MUTED, size=14)
            st["side"] = self.seg("side", SIDE_OPTS, st["side"])
        half = (full - ig.get_style().item_spacing.x) / 2
        unit_k, dec = UNITS[self.unit][0], FIELD_DEC[self.unit]
        if k == "flap":
            self.text("Flap depth", MUTED, size=14)
            st["depth"] = self.number(f"depth{i}", st["depth"], "%" if st["pct"] else self.unit,
                                      1.0 if st["pct"] else unit_k, dec, half)
            ig.same_line()
            pct = self.seg("pct", [(False, "Length"), (True, "Share")], st["pct"], half)
            if pct != st["pct"]:       # keep the flap the same size where the packet size is known
                j = self.state_of(i - 1) if i else 0
                size = self.run.states[j]["bbox"][fp.SIDES[st["side"]][0]] if self.run and j is not None else 0
                if size:
                    st["depth"] = round(100 * st["depth"] / size, 1) if pct else round(size * st["depth"] / 100, 1)
                st["pct"] = pct
        if k == "edge":
            self.text("Gap between board edge and fold", MUTED, size=14)
            st["gap"] = self.number(f"gap{i}", st["gap"], self.unit, unit_k, dec, half)
        if k == "place":
            ig.set_next_item_width(-1)
            if ig.begin_combo("##run", fp.run_name(st["run"])):
                for name, file in self.placeable():
                    if ig.selectable(f"{name}##{file}", file == st["run"])[0]:
                        st["run"] = file
                ig.end_combo()
            if any(q["kind"] == "place" for q in self.plan["steps"][:i]):
                self.text("Where on the first run", MUTED, size=14)
                st["at"] = self.seg("at", [("front", "Front end"), ("middle", "Middle"), ("back", "Back end"),
                                           ("distance", "Distance")], st["at"])
                if st["at"] == "distance":
                    st["dist"] = self.number(f"dist{i}", st["dist"], self.unit, unit_k, dec, half)
                    ig.same_line()
                    self.text("from the front end", INK, wrap=False)
            st["turned"] = ig.checkbox("Turn 90\u00b0", st["turned"])[1]
            if self.button("Open this run", enabled=os.path.exists(os.path.join(MY_RUNS, st["run"])) and bool(st["run"]),
                           tip="Look at it or change its folds. Undo comes back here."):
                self.open(os.path.join(MY_RUNS, st["run"]))
                return
        if k == "press":
            self.text("Looseness after pressing", MUTED, size=14)
            st["loose"] = self.number(f"loose{i}", st["loose"], "", 1.0, 2, half)
            self.text("1 = the layers lie on each other without air.", MUTED, size=14)
        if k == "sleeve":
            for key, label, d in (("height", "Inside height", dec), ("band", "Width of the band", dec),
                                  ("paper", "Paper thickness", dec + 1)):
                st[key] = self.number(f"{key}{i}", st[key], self.unit, unit_k, d, half)
                ig.same_line()
                self.text(label, INK, wrap=False)
            self.text("Measure the height inside a sleeve that is standing open. It fits the width of the pack.", MUTED, size=14)
        if k == "wrap":
            st["axis"] = self.seg("axis", [("x", "Left and right"), ("y", "Front and back")], st["axis"])
            st["method"] = self.seg("method", [("fold", "Fold flaps over"), ("roll", "Roll the board")], st["method"])
        if k == "line":
            self.text("Draw the line on the top view, or type its position.", MUTED, size=14)
            j = self.state_of(i - 1)
            if st["a"] is not None and j is not None:
                self.line_fields(f"pt{i}", st, self.run.states[j], full)
                if self.button("Move the other side instead"):
                    st["flip"] = "R" if st["flip"] == "L" else "L"
        if "times" in st:
            ig.align_text_to_frame_padding()
            self.text("Repeat", MUTED, size=14, wrap=False)
            ig.same_line()
            if self.button(" - ", enabled=st["times"] > 1):
                st["times"] -= 1
            ig.same_line()
            self.text(str(st["times"]), INK, self.f_num, wrap=False)
            ig.same_line()
            if self.button(" + ", enabled=st["times"] < 20):
                st["times"] += 1
        if k == "board":
            self.text("Drag the board on the top view, or type its position above.", MUTED, size=14)
        if json.dumps(st) != old:
            self.changed()
        n = len(self.plan["steps"])
        w = (full - 3 * ig.get_style().item_spacing.x) / 4
        if self.button("Up", enabled=i > 0, w=w):
            self.move(i, i - 1)
        ig.same_line()
        if self.button("Down", enabled=i < n - 1, w=w):
            self.move(i, i + 1)
        ig.same_line()
        if self.button("Copy", enabled=k not in ("board", "sleeve", "open"), w=w, tip="Add the same fold again after this one"):
            self.plan["steps"].insert(i + 1, copy.deepcopy(st))
            self.sel = i + 1
            self.changed()
        ig.same_line()
        if self.button("Remove", w=w):
            self.remove(i)

    def ui_cloth(self):
        ig, c = self.ig, self.plan["cloth"]
        old = json.dumps(c)
        if not self.mesh:
            self.text("Method", MUTED, size=14)
            c["model"] = self.seg("model", [("cad", "Exact fold"), ("cloth", "Cloth-like")], c["model"])
            self.text("Exact fold treats the cloth as sheet metal. Cloth-like also separates overlapping layers and "
                      "squashes them under a press.", MUTED, size=14)
        w = ig.get_content_region_avail().x * 0.36
        rows = [("loft", "Layer looseness (1 = pressed)", "", 2), ("bend", "Fold edge roundness (0 = crease)", "", 2)]
        if self.kind == "set":
            self.text("The thickness of the layers comes from each run.", MUTED, size=14)
            self.ui_live()
            return
        if self.mesh:
            rows = rows[:1]
        elif c["model"] == "cloth":
            rows += [("press_kpa", "Press", "kPa", 1), ("loft_free", "Loose / pressed thickness", "", 2)]
        for key, label, unit, dec in rows:
            c[key] = self.number(f"cloth{key}", c[key], unit, 1.0, dec, w)
            ig.same_line()
            self.text(label, INK, wrap=False)
        c["press_flat"] = ig.checkbox("Press out air gaps after each fold", c["press_flat"])[1]
        if not self.mesh:
            self.ui_precision(c, w)
        if json.dumps(c) != old:
            self.changed()
        self.ui_live()

    def ui_precision(self, c: dict, w: float):
        ig = self.ig
        opts = [(0.0, f"Automatic ({self.fine(fp.auto_res(self.plan['sheet']['w'], self.plan['sheet']['l']))})")] + \
               [(r, self.fine(r)) for r in (1.0, 2.0, 2.5, 5.0, 10.0)]
        ig.set_next_item_width(w)
        if ig.begin_combo("##res", dict(opts).get(c["res"], self.fine(c["res"]))):
            for r, label in opts:
                if ig.selectable(label, r == c["res"])[0]:
                    c["res"] = r
            ig.end_combo()
        ig.same_line()
        self.text("Precision", INK, wrap=False)

    def ui_live(self):
        """Fabric settings of the live cloth. The plan is not folded again for them."""
        ig, s, c = self.ig, self.s, self.plan["cloth"]
        ig.dummy((0, 4 * s))
        self.text("Live cloth", INK, wrap=False)
        self.text("For Turn into cloth. These do not change the finished size.", MUTED, size=14)
        if self.mesh:
            c["drape"] = ig.checkbox("Natural drape", c["drape"])[1]
            self.text("The layers sink to the cloth's own thickness, and cloth without a stiffener goes soft.", MUTED, size=14)
        for key, name, hi, show, hint in (
                ("elasticity", "Elasticity", 30.0, f"{c['elasticity']:.0f} %",
                 "How far the cloth gives when pulled tight while folding. It then shrinks back. "
                 "0 = none, 3 = woven sheet, 15 = jersey"),
                ("live_kpa", "Packing pressure", 20.0, f"{c['live_kpa']:.1f} kPa",
                 "Squeezes the layers; let go and they spring back. 1 = light hand, 5 = firm"),
                ("soft", "Fabric softness", 0.8, f"{100 * c['soft']:.0f} %",
                 "Part of the thickness that pressure can squeeze. 0 = card, 30 = sheet, 60 = fleece"),
                ("wrinkle", "Wrinkle height", 8.0, self.fmt(c["wrinkle"]), "0 = ironed smooth")):
            if key == "elasticity" and self.mesh:
                continue
            self.text(f"{name}: {show}", INK, wrap=False)
            ig.set_next_item_width(-1.0)
            flags = ig.SliderFlags_.always_clamp
            if key == "live_kpa":
                flags |= ig.SliderFlags_.logarithmic
            ch, v = ig.slider_float(f"##{key}", c[key], 0.0, hi, " ", flags)
            if ch:
                c[key] = v
                if key == "live_kpa" and self.live:
                    self.live.sim.set_press(v)
            if ig.is_item_deactivated_after_edit() and key != "live_kpa" and self.live:
                self.start_cloth()
            if ig.is_item_deactivated_after_edit() and key == "soft" and self.run and self.run.kind == "set" \
                    and any(q["kind"] == "sleeve" for q in self.plan["steps"]):
                self.changed()                          # decides whether the sleeve can close
            self.text(hint, MUTED, size=14)

    # ---------------------------------------------------------------- right: result, top view, methods
    def ui_result(self):
        ig, s = self.ig, self.s
        r = self.run
        if r is None:
            self.text("Preparing the fold engine. The first start takes up to a minute.", MUTED)
            return
        if r.error:
            i, msg = r.error
            self.text(f"Stopped at step {i + 1}" if i >= 0 else "Check the inputs", RED, self.f_bold)
            self.text(msg, RED)
            if i >= 0 and self.sel != i and self.button("Go to this step"):
                self.select(i)
        elif r.shown:
            if self.clean is not None:
                self.text(f"Looking for a board size that suits the cloth, {self.clean.tried} tried", MUTED, size=14)
                if self.button("Stop"):
                    self.clean = None
            elif not self.mesh and self.button("Make a clean fold", enabled=not self.busy(),
                             tip="Find the nearest board size that leaves no part-layers, so the packet is flat"):
                self.clean_note = ("", False)
                self.clean = fp.CleanFold(self.plan, self.fmt)
            if self.clean_note[0]:
                self.text(self.clean_note[0].message, RED if self.clean_note[1] else INK, size=14)
            worn = r.states[-1].get("sleeve")
            if worn:
                self.text(fp.sleeve_text(worn, self.fmt), INK, size=14)
                if not worn["spare"]:
                    self.text("The height is the one you typed for the sleeve. The pressure is an estimate from the cloth "
                              "thickness and Fabric softness.", MUTED, size=14)
            now = self.which_run()
            if r.packet.eased:
                self.text(f"Up to {self.fmt(max(map(abs, r.packet.eased)))} of cloth is eased into or out of a fold, "
                          "so the last flap ends at the edge.", MUTED, size=14)
            if r.packet.free is None and r.packet.press and r.packet.has_board and now is None \
                    and not any(q["kind"] == "line" for q in r.plan["steps"]):
                if getattr(r, "slope", None) is None:
                    r.slope = max(fp.uneven(r))
                if r.slope > 0:
                    self.text(f"Layers end up to {self.fmt(r.slope)} short of an edge, so it is not level. "
                              "Try Make a clean fold.", MUTED, size=14)
            if r.packet.free is not None and self.plan["cloth"]["press_flat"]:
                self.text("Air gaps are not pressed out in plans with angled folds, so the height can read high.",
                          MUTED, size=14)
        ig.dummy((0, 6 * s))
        if r.states:
            self.ui_top_view()
            ig.dummy((0, 6 * s))

    def flat(self, st: dict):
        """Outlines of the cloth and the board in a state (fp.flat_box), kept with the state."""
        if "_flat" not in st:
            st["_flat"] = fp.flat_box(st, self.run.params.res)
        return st["_flat"]

    def grid(self, st: dict) -> float:
        """Step for fold line positions: the grid, or 0.5 mm once the packet has an angled fold."""
        return self.run.params.res if "pile" in st else 0.5

    def canvas(self, base: dict, W: float, Hc: float, name: str, margin: float = 0.10):
        """A picture area W x Hc showing a state from above. Gives the mapping between millimetres and screen."""
        ig = self.ig
        x0, x1, y0, y1, _ = base["bbox_extents_mm"]
        m = margin * max(x1 - x0, y1 - y0)
        v = (x0 - m, x1 + m, y0 - m, y1 + m)
        k = min(W / (v[1] - v[0]), Hc / (v[3] - v[2]))
        o = ig.get_cursor_screen_pos()
        cx, cy = o.x + W / 2, o.y + Hc / 2
        mx, my = (v[0] + v[1]) / 2, (v[2] + v[3]) / 2
        ig.invisible_button(name, (W, Hc))
        mp = ig.get_io().mouse_pos
        seen = (mx - W / 2 / k, mx + W / 2 / k, my - Hc / 2 / k, my + Hc / 2 / k)
        return SimpleNamespace(o=o, W=W, H=Hc, k=k, view=seen, box=(x0, x1, y0, y1), dl=ig.get_window_draw_list(),
                               scr=lambda q: ig.ImVec2(cx + (q[0] - mx) * k, cy - (q[1] - my) * k),
                               mouse=[mx + (mp.x - cx) / k, my - (mp.y - cy) / k])

    def paint_packet(self, c, base: dict, alpha: float, moved=None):
        """Cloth, board and outline. moved: where the board is being dragged to."""
        ig, s, dl = self.ig, self.s, c.dl

        def rect(q, col):
            a, b = c.scr((q[0], q[3])), c.scr((q[1], q[2]))      # whole pixels, so neighbours meet without a seam
            dl.add_rect_filled((round(a.x), round(a.y)), (round(b.x), round(b.y)), col)
        dl.add_rect_filled(c.o, (c.o.x + c.W, c.o.y + c.H), self.c("#DCE3E9"), 4 * s)
        dl.push_clip_rect(c.o, (c.o.x + c.W, c.o.y + c.H), True)
        cloth, board = top_view(base, self.run.params.res)
        for q in cloth:
            g = 1.0 - 0.30 * q[4]
            rect(q, ig.color_convert_float4_to_u32(ig.ImVec4(g, g, min(1.0, g + 0.02), 1)))
        for q in [moved] if moved else board:
            rect(q, self.c(BLUE, 0.75 if moved else alpha))
        x0, x1, y0, y1 = c.box
        dl.add_rect(c.scr((x0, y1)), c.scr((x1, y0)), self.c(ORANGE), 0.0, 1.5 * s)

    def paint_line(self, c, line, landing: bool = False):
        """The fold line with the moving side shaded; landing: also the outline of where that side ends up."""
        if not line or np.hypot(*np.subtract(line["a"], line["b"])) <= 1e-6:
            return
        dl, s = c.dl, self.s
        x0, x1, y0, y1 = c.box
        a, u, n, _ = line_frame(line)
        poly = _clip_halfplane([np.array(q) for q in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))], a, n)
        if len(poly) >= 3:
            dl.add_convex_poly_filled([c.scr(q) for q in poly], self.c(MAGENTA, 0.20))
            if landing:
                to = [c.scr(q - 2 * float((q - a) @ n) * n) for q in poly]
                for p, q in zip(to, to[1:] + to[:1]):
                    dl.add_line(p, q, self.c(MAGENTA, 0.55), 1.2 * s)
        cut = _clip_line_to_rect(a, u, c.view)
        if cut:
            dl.add_line(c.scr(cut[0]), c.scr(cut[1]), self.c(MAGENTA), 2.5 * s)

    def paint_sides(self, c):
        fs = 13 * self.s
        for t, x, y in (("Back", 0.5, 0.0), ("Front", 0.5, 1.0), ("Left", 0.0, 0.5), ("Right", 1.0, 0.5)):
            z = self.measure(self.f_body, fs, t)
            c.dl.add_text(self.f_body, fs, (c.o.x + 5 * self.s + x * (c.W - z.x - 10 * self.s),
                                            c.o.y + 2 * self.s + y * (c.H - z.y - 4 * self.s)), self.c(MUTED), t)
        c.dl.pop_clip_rect()

    def on_line(self, c, line) -> bool:
        """Is the mouse on this fold line?"""
        if not line or line["a"] is None or np.hypot(*np.subtract(line["a"], line["b"])) <= 1e-6:
            return False
        a, _, n, _ = line_frame(line)
        return abs(float((np.array(c.mouse) - a) @ n)) * c.k < 7 * self.s

    def dragged_line(self, c, d: dict, base: dict):
        """The fold line a drag makes: the old line moved sideways if the drag began on it, else a new line.
        None while the mouse has hardly moved."""
        (box, board), g, near = self.flat(base), self.grid(base), 6 * self.s / c.k
        by = np.subtract(c.mouse, d["from"])
        if np.hypot(*by) * c.k <= (3 if d["old"] else 8) * self.s:
            return None
        if d["old"]:
            q = copy.deepcopy(d["old"])
            a, _, n, _ = line_frame(q)
            st = fp.straight(q)
            if st:
                q["a"][st[0]] = q["b"][st[0]] = round(fp.snap_pos(st[0], st[1] + float(by[st[0]]), box, board, g, near), 2)
            else:
                for key in "ab":
                    q[key] = [round(float(t), 2) for t in np.add(q[key], float(by @ n) * n)]
            return q
        got = fp.snap_line(d["from"], c.mouse, box, board, g, near, self.ig.get_io().key_shift)
        if got is None:
            return None
        q = {"a": got[0], "b": got[1], "flip": "L"}
        nl, nr = flip_side_counts(base["pos"][:, :2], q)
        q["flip"] = "L" if 0 < nl <= nr or nr == 0 else "R"      # the smaller part moves
        return q

    def dragged_board(self, c, d: dict, before: dict):
        """Move the board with the mouse on the cloth it lies on. Returns its outline."""
        b, e, snap = self.plan["board"], before["bbox_extents_mm"], self.run.params.res
        size = fp.board_size(self.plan)
        for ax, key in enumerate(("left", "front")):
            room = max(0.0, e[2 * ax + 1] - e[2 * ax] - size[ax])
            b[key] = float(np.clip(round((d["off"][ax] + c.mouse[ax] - d["from"][ax]) / snap) * snap, 0.0, room))
        b["dx"] = b["dy"] = 0.0
        x, y = e[0] + b["left"], e[2] + b["front"]
        return x, x + size[0], y, y + size[1]

    def start_drag(self, c, where: str, kind: str, step: int, before: dict, line=None):
        e = before["bbox_extents_mm"]
        self.drag = {"on": where, "kind": kind, "from": c.mouse, "step": step,
                     "old": copy.deepcopy(line) if self.on_line(c, line) else None,
                     "off": self.board_pos((e[1] - e[0], e[3] - e[2]))}

    def line_fields(self, key: str, q: dict, base: dict, width: float, cols: int = 2):
        """Type a fold line's position, measured from the left and front edges of the packet, and its angle."""
        ig, box = self.ig, self.flat(base)[0]
        u, dec = UNITS[self.unit][0], FIELD_DEC[self.unit]
        st, org = fp.straight(q), (box[0], box[2])
        cells = [("a", st[0], ("From left edge", "From front edge")[st[0]])] if st else \
            [(p, ax, f"{('Start', 'End')[p == 'b']}, {('left', 'front')[ax]}") for p in "ab" for ax in (0, 1)]
        gap = ig.get_style().item_spacing.x
        w = (width - gap * (cols - 1)) / cols
        for i, (p, ax, label) in enumerate(cells):
            self.column(i % cols, w)
            self.text(label, MUTED, size=14, wrap=False)
            old = q[p][ax] - org[ax]
            v = self.number(f"{key}{p}{ax}", old, self.unit, u, dec, w)
            self.column_end()
            if v != old:
                v += org[ax]
                if st:
                    g = self.grid(base)
                    q["a"][ax] = q["b"][ax] = round(round(v / g) * g, 2)
                else:
                    q[p][ax] = round(v, 2)
        self.column(len(cells) % cols, w)
        self.text("Angle", MUTED, size=14, wrap=False)
        d = np.subtract(q["b"], q["a"])
        raw = round(math.degrees(math.atan2(d[1], d[0])), 2)
        old = raw % 180
        v = self.number(f"{key}angle", old, "\u00b0", 1.0, 1, w)
        self.column_end()
        if v != old and np.hypot(*d) > 1e-6:      # turn it about its middle
            t, m = math.radians(raw + v - old), np.add(q["a"], q["b"]) / 2
            h = np.hypot(*d) / 2 * np.array([math.cos(t), math.sin(t)])
            if abs((v + 45) % 90 - 45) < 0.01:     # exactly level or upright, whatever the rounding
                h[int(abs(h[0]) > abs(h[1]))] = 0.0
            q["a"], q["b"] = ([round(float(x), 2) for x in e] for e in (m - h, m + h))
            st, g = fp.straight(q), self.grid(base)
            if st:
                q["a"][st[0]] = q["b"][st[0]] = round(round(st[1] / g) * g, 2)

    def ui_top_view(self):
        """The packet from above. Shows the fold line of the selected state on the packet BEFORE that fold.
        Drag the board to place it, drag a flap's fold line, or draw a new line."""
        ig, s, r = self.ig, self.s, self.run
        cur = r.states[self.view_i]
        failed = r.error is not None and self.sel == r.error[0]
        step = self.sel if failed else cur["step"]
        st = self.plan["steps"][step] if 0 <= step < len(self.plan["steps"]) else None
        rec = None if failed else cur["rec"]
        kind = st["kind"] if st else None
        base = r.states[self.view_i - 1] if rec else cur
        self.heading("Top view")
        hint = {"board": "Drag the board to place it.", "flap": "Drag the fold line to change the flap.",
                "line": "Drag the line to move it, or draw a new one. Shift keeps to 15\u00b0."
                }.get(kind) if self.sel is not None else None
        self.text(hint or ("Before this fold. The shaded side moves." if rec else "" if r.mesh else "Blue shows the board."), MUTED, size=14)
        W = ig.get_content_region_avail().x
        c = self.canvas(base, W, W * 0.92, "##top")
        live = self.sel is not None and kind in ("board", "line", "flap") and not self.busy()
        before = cur if failed or not self.view_i else r.states[self.view_i - 1]
        if ig.is_item_hovered() and live:
            ig.set_mouse_cursor(ig.MouseCursor_.hand)
        if ig.is_item_activated() and live:
            self.start_drag(c, "top", kind, step, before, st if kind == "line" else None)
        d = self.drag if self.drag and self.drag["on"] == "top" else None
        moved = None
        if d and d["step"] == step and st:
            if kind == "board":
                moved = self.dragged_board(c, d, before)
            elif kind == "line":
                st.update(self.dragged_line(c, d, base) or {})
            else:
                snap, (axis, far) = r.params.res, fp.SIDES[st["side"]]
                lo, hi = c.box[2 * axis:][:2]
                depth = float(np.clip(hi - c.mouse[axis] if far else c.mouse[axis] - lo, snap, hi - lo - snap))
                st["depth"] = round(100 * depth / (hi - lo), 1) if st["pct"] else round(depth / snap) * snap
                rec = {"axis": axis, "pos": hi - depth if far else lo + depth, "far": far}
        self.paint_packet(c, base, 0.75 if kind == "board" and not rec else 0.35, moved)
        line, (x0, x1, y0, y1) = None, c.box
        if kind == "line" and st["a"] is not None and (rec or failed or d):
            line = {"a": st["a"], "b": st["b"], "flip": st["flip"]}
        elif rec and "axis" in rec:
            ax, far = rec["axis"], rec["far"]
            line = {"a": [rec["pos"], y0], "b": [rec["pos"], y1], "flip": "R" if far else "L"} if ax == 0 else \
                {"a": [x0, rec["pos"]], "b": [x1, rec["pos"]], "flip": "L" if far else "R"}
        self.paint_line(c, line)
        self.paint_sides(c)
        if d and not ig.is_item_active():
            self.drag = None
            self.changed()

    # ---------------------------------------------------------------- centre: drawing folds on the cloth
    def draw_spot(self):
        """Where a drawn fold goes: (place in the sequence, "", None). If it cannot be drawn on the state on screen:
        (None, why, (button, action))."""
        r = self.run
        if self.busy():
            return None, "Folding", None
        step, n = r.states[self.view_i]["step"], len(r.states)
        if r.error and (self.sel is None and self.vi is None or self.sel is not None and self.sel >= r.error[0]):
            i = r.error[0]
            return None, f"Step {i + 1} cannot be folded. {r.error[1]}", ("Remove this step", lambda: self.remove(i))
        if self.view_i + 1 < n and r.states[self.view_i + 1]["step"] == step:
            return None, f"This is in the middle of step {step + 1}.", ("Go to its end", lambda: self.select(step))
        return step + 1, "", None

    def insert(self, at: int, st: dict):
        """Put a step into the sequence and look at the packet it gives, ready for the next one."""
        steps = self.plan["steps"]
        steps.insert(at, st)
        self.sel = None if at == len(steps) - 1 else at
        self.draft = None
        self.changed()

    def ui_draw(self):
        """Define a run by drawing: the packet from above, a fold line on it, then Fold, and so on."""
        ig, s, r = self.ig, self.s, self.run
        steps, base = self.plan["steps"], r.states[self.view_i]
        at, why, fix = self.draw_spot()
        if self.draft_on is not base:
            self.draft, self.draft_on = None, base
        on_board = bool(at) and steps[at - 1]["kind"] == "board"
        tool = self.tool if on_board else "line"
        # what to do now
        self.heading("Draw folds")
        has = self.mesh or any(q["kind"] == "board" for q in steps)
        self.right(((0 if has else 128 + 8) + (210 + 8 if on_board else 0) + 80) * s)
        if not has:
            if self.button("Place the board", enabled=at is not None, w=128 * s, tip="Put the board on the cloth at this point"):
                self.tool = "board"
                self.insert(at, fp.new_step("board"))
                at = None
            ig.same_line()
        if on_board:
            self.tool = tool = self.seg("tool", [("board", "Move board"), ("line", "Draw fold")], tool, 210 * s)
            ig.same_line()
        if self.button("Done", w=80 * s, tip="Back to the 3D view"):
            self.drawing, self.draft, self.redraw = False, None, True
        if why:
            self.text(why, RED if fix and r.error else MUTED, size=15)
        elif tool == "board":
            self.text("Drag the board to where it goes. Then choose Draw fold.", MUTED, size=15)
        elif self.draft:
            self.text("The shaded side folds over to the outline. Click a side to move that one. Drag the line to shift it.",
                      MUTED, size=15)
        else:
            self.text(f"Drag across the cloth to draw the line for step {(at or 0) + 1}. Shift keeps to 15\u00b0.", MUTED, size=15)
        # the picture
        room = ig.get_content_region_avail()
        narrow = room.x < 760 * s               # the buttons then get a row of their own
        c = self.canvas(base, room.x, max(120 * s, room.y - (100 if narrow else 62) * s),
                        "##draw", 0.06)
        ok = at is not None
        before = r.states[max(self.view_i - 1, 0)]
        if ig.is_item_hovered() and ok:
            ig.set_mouse_cursor(ig.MouseCursor_.resize_all if tool == "line" and self.on_line(c, self.draft)
                                else ig.MouseCursor_.hand)
        if ig.is_item_activated() and ok:
            self.start_drag(c, "draw", tool, at, before, self.draft)
        d, moved = self.drag if self.drag and self.drag["on"] == "draw" else None, None
        if d and d["kind"] == "board" and ok:
            moved = self.dragged_board(c, d, before)
        elif d and ok:
            q = self.dragged_line(c, d, base)
            if q:
                self.draft, d["made"] = q, True
        self.paint_packet(c, base, 0.6, moved)
        self.paint_line(c, self.draft, True)
        self.paint_sides(c)
        if d and not ig.is_item_active():
            self.drag = None
            if d["kind"] == "line" and not d.get("made") and not d["old"] and self.draft:      # a click: that side moves
                a, _, n, _ = line_frame(self.draft)
                if float((np.array(c.mouse) - a) @ n) < 0:
                    self.draft["flip"] = "R" if self.draft["flip"] == "L" else "L"
            self.changed()
        # exact position, and fold
        if not self.draft:
            for key in [q for q in self.edit if q.startswith("draft")]:
                del self.edit[key]
            if fix and self.button(fix[0], True):
                fix[1]()
            return
        ig.dummy((0, 1 * s))
        w = ig.get_content_region_avail().x
        p = ig.get_cursor_pos()
        self.line_fields("draft", self.draft, base, w if narrow else w - 300 * s, 5)
        good = np.hypot(*np.subtract(self.draft["a"], self.draft["b"])) > 1e-6 and \
            min(flip_side_counts(base["pos"][:, :2], self.draft)) > 0
        ig.set_cursor_pos((p.x + w - 278 * s, p.y + (58 if narrow else 20) * s))
        if self.button("Other side", w=94 * s, tip="Move the part on the other side of the line instead"):
            self.draft["flip"] = "R" if self.draft["flip"] == "L" else "L"
        ig.same_line()
        clear = self.button("Clear", w=68 * s, tip="Esc")
        ig.same_line()
        fold = self.button("Fold", True, enabled=ok and good, w=100 * s,
                           tip="Enter" if good else "The line does not cross the cloth")
        if not ig.get_io().want_text_input:
            clear |= ig.is_key_pressed(ig.Key.escape, False)
            fold |= ok and good and (ig.is_key_pressed(ig.Key.enter, False) or ig.is_key_pressed(ig.Key.keypad_enter, False))
        if fold and self.drag is None:
            self.insert(at, {"kind": "line", **copy.deepcopy(self.draft)})
        elif clear:
            self.draft = None

    # ---------------------------------------------------------------- centre
    def ui_views(self):
        ig, s = self.ig, self.s
        if self.button("Draw folds", True, tip="Draw fold lines on the cloth, seen from above"):
            self.drawing, self.shown, self.redraw = True, None, True
        ig.same_line(0, 10 * s)
        v = self.seg("view", [("iso", "3D"), ("top", "Top"), ("front", "Front"), ("side", "Side")], None, 236 * s)
        if v:
            self.frame(v)
        ig.same_line(0, 10 * s)
        if self.button("Solid cloth" if self.see else "See through", tip="Show what is inside the packet"):
            self.see, self.redraw = not self.see, True
        ig.same_line(0, 6 * s)
        tip = {"flat": "The flat sheet green, with its name", "fitted": "The layers in shades of red, with their names",
               "cases": "Each pillowcase in a shade of yellow, with its name",
               "set": "Flat sheet green, pillowcases yellow, fitted sheet red, stiffeners blue, with their names"}[self.kind]
        if self.button("One colour" if self.coloured else "Colour layers" if self.kind == "fitted" else "Colour items", tip=tip):
            self.coloured, self.redraw = not self.coloured, True
        end = ig.get_window_pos().x + ig.get_window_width()
        fits = ig.get_item_rect_max().x + (175 if self.live else 140) * s < end
        self.rows[0] = 1 if fits else 2         # a narrow window gets a second row
        if fits:
            ig.same_line(0, 10 * s)
        if self.live:
            if self.button("Exact fold", tip="Show the exact fold again"):
                self.shown, self.redraw = None, True
            ig.same_line(0, 6 * s)
            if self.button("Again", tip="Loosen the cloth and let it settle once more"):
                self.start_cloth()
        elif self.button("Turn into cloth", enabled=not self.busy() and bool(self.run.states),
                         tip="Make this fold soft cloth, loosen it and watch it settle"):
            self.start_cloth()

    def ui_strip(self):
        """Every state in order: the sheet, board, each fold. Click one to look at it."""
        ig, s, r = self.ig, self.s, self.run
        w, h = 124 * s, 60 * s
        for i, st in enumerate(r.states):
            if i:
                ig.same_line(0, 6 * s)
            p = ig.get_cursor_screen_pos()
            if ig.invisible_button(f"##st{i}", (w, h)):
                self.go(i)
            on = i == self.view_i and (not self.shown or self.live is not None)
            hov = ig.is_item_hovered()
            dl = ig.get_window_draw_list()
            dl.add_rect_filled(p, (p.x + w, p.y + h), self.c(ACTION if on else TINT if hov else FIELD), 4 * s)
            dl.add_rect(p, (p.x + w, p.y + h), self.c(ACTION if on else LINE), 4 * s, s)
            last = i == len(r.states) - 1 and r.ok
            kind = r.plan["steps"][st["step"]]["kind"] if st["step"] >= 0 else None
            n = sum(q["step"] == st["step"] for q in r.states[:i + 1])
            many = sum(q["step"] == st["step"] for q in r.states) > 1
            title = {"fitted": "Halved sheet", "cases": "Pillowcases"}.get(r.kind, "Flat sheet") if st["step"] < 0 else \
                "Finished" if last else "Board placed" if kind == "board" else f"Step {st['step'] + 1}" + (f", fold {n}" if many else "")
            b = st["shown"]
            fg, fg2 = (FIELD, "#D5E0EA") if on else (INK, MUTED)
            dl.add_text(self.f_bold, 15 * s, (p.x + 9 * s, p.y + 5 * s), self.c(fg), title)
            dl.add_text(self.f_num, 14 * s, (p.x + 9 * s, p.y + 24 * s), self.c(fg2),
                        f"{self.num(b[0], 0 if self.unit == 'mm' else 1)} \u00d7 "
                        f"{self.num(b[1], 0 if self.unit == 'mm' else 1)}")
            dl.add_text(self.f_num, 14 * s, (p.x + 9 * s, p.y + 40 * s), self.c(fg2), f"H {self.fmt(b[2])}")
            if on and self.scroll_to is not st:
                self.scroll_to = st
                ig.set_scroll_here_x(0.5)


def loop(app: App, until=None):
    t = 0.0
    while app.v.is_running() and not (until and until()):
        app.tick()
        app.draw_scene()
        app.v.begin_frame(t)
        app.v.end_frame()
        t += 1 / 60


def grab(app: App):
    """The whole window, UI included, as an (h, w, 3) array."""
    return app.v.get_frame(render_ui=True).numpy()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Welspun: finished size of a folded sheet before it is made.")
    ap.add_argument("plan", nargs="?", help="plan .json to open (default: the reference video fold)")
    ap.add_argument("--screenshot", help="save the window to this PNG and exit")
    ap.add_argument("--state", type=int, default=-1, help="state to show in the screenshot (0 = flat sheet)")
    ap.add_argument("--unit", choices=list(UNITS), default="mm", help="unit that lengths are shown in")
    ap.add_argument("--width", type=int, default=1600)
    ap.add_argument("--height", type=int, default=900)
    a = ap.parse_args(argv)
    try:
        plan = fp.load_plan(a.plan) if a.plan else fp.start_plan()
    except fp.PlanError as ex:
        print(ex, file=sys.stderr)
        return 2
    import newton.viewer as nv
    viewer = nv.ViewerGL(width=a.width, height=a.height, vsync=True,
                         enable_cuda_interop=nv.ViewerGL.CudaInterop.ALL)     # the live cloth stays on the GPU
    app = App(viewer, fp.normalise(plan), a.plan)
    app.unit = a.unit
    app.setup_ui()
    if a.screenshot:
        viewer.renderer.window.set_visible(False)
        loop(app, lambda: not app.busy())
        n = len(app.run.states)
        if a.state >= 0 or a.state < -1:
            app.vi = a.state % n
            app.sel = max(app.run.states[app.vi]["step"], 0) if app.vi else None
            app.redraw = True
        left = [6]

        def few():
            left[0] -= 1
            return left[0] < 0
        loop(app, few)
        from PIL import Image
        Image.fromarray(grab(app)).save(a.screenshot)
        print("wrote", os.path.abspath(a.screenshot))
    else:
        viewer.renderer.window.maximize()
        loop(app)
    viewer.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
