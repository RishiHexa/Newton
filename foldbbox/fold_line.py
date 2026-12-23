#!/usr/bin/env python3
"""
fold_line.py - CUSTOM folds about any straight line the user draws (any angle), NVIDIA Warp kernels.
No physics: a CAD / sheet-metal flat fold, the same rules as the axis-aligned engine (fold_warp.py),
written for points that are no longer on grid columns. ADDITIVE: fold_warp.py and the automatic plan
are untouched; a custom fold always starts from one stored stage of fold_warp (its "base").

Line = two points (mm, sheet coordinates, top view) + the side to flip:
    "L" = the part LEFT of the direction a -> b,  "R" = the part right of it.
The line is infinite: a real fold goes right across the packet.

Per fold (one kernel launch, every cloth and board point):
  * column height H(x, y) = top of the flat material there: each flat point splats its cell footprint
    (a res x res square, turned with the point) onto a raster of res/2 cells; bend points do not count
    (same rule as k_height in fold_warp)
  * hinge height D = max H within one cell of the line; bend allowance s = bend_factor * pi * D / 2 (mm)
  * normal fold (no board on the flipped side): a flipped point at distance d >= s lands mirrored at
    distance d - s on the other side, ON TOP of the stack there, layer order reversed:
        z' = H(landing) + (H(source) - top of the point) + th/2
    points with d < s wrap the hinge on their own half circle (concentric layers, as in fold_warp)
  * rigid fold (any board point on the flipped side: the board bundle rolls, or a board folds in half):
    the flipped part turns 180 deg about the hinge axis z = (Hs + Hf + lift) / 2, lifted so it rests on
    the highest point under it; the hinge material comes from the stationary side, which slides s
    toward the line (same as k_fold / k_rigid_lift)
  * bbox: flat point = its turned cell footprint, bend point = +- th/2; height = top of the highest point

Accuracy: the sheet is not re-meshed along the line, so a crease that does not run along cell edges is
resolved to about res/2 (lower res for more precision), the same as grid snapping in fold_warp.

    python foldbbox/fold_line.py --params-json ../video_estimates.json --base 0 \
        --lines "450,1100,690,1440,L; 300,1300,900,1300,R"   [--json]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from dataclasses import fields

import numpy as np
import warp as wp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fold_bbox import Params  # noqa: E402
from fold_warp import k_collide, load_params_json, simulate_states  # noqa: E402

wp.config.quiet = True
EPS = 1.0e-4   # mm: a point closer than this to the line counts as ON it (stationary)


# ------------------------------------------------------------------ kernels
@wp.func
def sample(R: wp.array2d(dtype=float), ox: float, oy: float, cell: float, x: float, y: float):
    i = int(wp.floor((x - ox) / cell))
    j = int(wp.floor((y - oy) / cell))
    if i < 0 or j < 0 or i >= R.shape[0] or j >= R.shape[1]:
        return float(0.0)
    return R[i, j]


@wp.kernel
def k_splat(P: wp.array(dtype=wp.vec3), O: wp.array(dtype=wp.vec2), phi: wp.array(dtype=float),
            th: wp.array(dtype=float), flat: wp.array(dtype=int), h: float,
            R: wp.array2d(dtype=float), ox: float, oy: float, cell: float):
    """Column height: every flat point raises the raster cells whose centres lie in its cell footprint."""
    t = wp.tid()
    if flat[t] == 0:
        return
    p = P[t]
    cx = p[0] - O[t][0]
    cy = p[1] - O[t][1]
    c = wp.cos(phi[t])
    s = wp.sin(phi[t])
    e = 0.5 * h * (wp.abs(c) + wp.abs(s))
    top = p[2] + 0.5 * th[t]
    i0 = wp.max(int(wp.floor((cx - e - ox) / cell)), 0)
    i1 = wp.min(int(wp.floor((cx + e - ox) / cell)), R.shape[0] - 1)
    j0 = wp.max(int(wp.floor((cy - e - oy) / cell)), 0)
    j1 = wp.min(int(wp.floor((cy + e - oy) / cell)), R.shape[1] - 1)
    lim = 0.5 * h + 1.0e-4
    for i in range(i0, i1 + 1):
        for j in range(j0, j1 + 1):
            qx = ox + (float(i) + 0.5) * cell - cx
            qy = oy + (float(j) + 0.5) * cell - cy
            u = qx * c + qy * s
            v = -qx * s + qy * c
            if wp.abs(u) <= lim and wp.abs(v) <= lim:
                wp.atomic_max(R, i, j, top)


@wp.kernel
def k_line_hinge(R: wp.array2d(dtype=float), ox: float, oy: float, cell: float, a: wp.vec2, n: wp.vec2,
                 h: float, out: wp.array(dtype=float)):
    i, j = wp.tid()
    q = wp.vec2(ox + (float(i) + 0.5) * cell, oy + (float(j) + 0.5) * cell)
    if wp.abs(wp.dot(q - a, n)) < h:
        wp.atomic_max(out, 0, R[i, j])


@wp.kernel
def k_line_lift(P: wp.array(dtype=wp.vec3), th: wp.array(dtype=float), flat: wp.array(dtype=int),
                R: wp.array2d(dtype=float), ox: float, oy: float, cell: float, a: wp.vec2, n: wp.vec2,
                s: float, h: float, eps: float, out: wp.array(dtype=float)):
    """Rigid fold: lift needed so no flipped flat point lands below the (slid) stationary stack."""
    t = wp.tid()
    if flat[t] == 0:
        return
    p = P[t]
    xy = wp.vec2(p[0], p[1])
    d = wp.dot(xy - a, n)
    if d <= eps:
        return
    foot = xy - d * n
    hs = sample(R, ox, oy, cell, foot[0] - n[0] * 0.5 * h, foot[1] - n[1] * 0.5 * h)
    hf = sample(R, ox, oy, cell, foot[0] + n[0] * 0.5 * h, foot[1] + n[1] * 0.5 * h)
    zmir = hs + hf - p[2]
    land = xy - 2.0 * d * n - s * n
    wp.atomic_max(out, 0, sample(R, ox, oy, cell, land[0], land[1]) - (zmir - 0.5 * th[t]))


@wp.func
def reflect_vec(o: wp.vec2, u: wp.vec2):
    return 2.0 * wp.dot(o, u) * u - o


@wp.kernel
def k_line_fold(P: wp.array(dtype=wp.vec3), O: wp.array(dtype=wp.vec2), phi: wp.array(dtype=float),
                th: wp.array(dtype=float), flat: wp.array(dtype=int),
                R: wp.array2d(dtype=float), ox: float, oy: float, cell: float,
                a: wp.vec2, n: wp.vec2, u: wp.vec2, two_alpha: float,
                s: float, rigid: int, lift: float, h: float, eps: float):
    t = wp.tid()
    p = P[t]
    xy = wp.vec2(p[0], p[1])
    z0 = p[2]
    tt = th[t]
    d = wp.dot(xy - a, n)                  # > 0: flipped side
    foot = xy - d * n
    hs = sample(R, ox, oy, cell, foot[0] - n[0] * 0.5 * h, foot[1] - n[1] * 0.5 * h)
    hf = sample(R, ox, oy, cell, foot[0] + n[0] * 0.5 * h, foot[1] + n[1] * 0.5 * h)
    if d > eps:
        if rigid == 1:                     # exact 180 deg turn about the hinge axis (+ rest on highest point)
            nxy = xy - 2.0 * d * n
            P[t] = wp.vec3(nxy[0], nxy[1], hs + hf + lift - z0)
            O[t] = reflect_vec(O[t], u)
            phi[t] = two_alpha - phi[t]
        else:
            depth = sample(R, ox, oy, cell, xy[0], xy[1]) - (z0 + 0.5 * tt)
            if d >= s:                     # lands mirrored, s nearer the line, on top of the stack there
                nxy = xy - (2.0 * d - s) * n
                zl = sample(R, ox, oy, cell, nxy[0], nxy[1]) + depth + 0.5 * tt
                P[t] = wp.vec3(nxy[0], nxy[1], zl)
                O[t] = reflect_vec(O[t], u)
                phi[t] = two_alpha - phi[t]
            else:                          # wraps the hinge: half circle from its own height to its landing
                th_ = d / s
                zb = hs + depth + 0.5 * tt
                r = 0.5 * wp.abs(zb - z0)
                z = 0.5 * (z0 + zb) - 0.5 * (zb - z0) * wp.cos(wp.pi * th_)
                nxy = foot + n * (r * wp.sin(wp.pi * th_))
                P[t] = wp.vec3(nxy[0], nxy[1], z)
                O[t] = wp.vec2(0.0, 0.0)
                flat[t] = 0
    elif rigid == 1:
        ds = -d
        if ds < s:                         # stationary material near the line wraps the rigid hinge
            th_ = ds / s
            za = hs + hf + lift - z0
            r = 0.5 * wp.abs(z0 - za)
            z = 0.5 * (za + z0) - 0.5 * (z0 - za) * wp.cos(wp.pi * th_)
            nxy = foot + n * (r * wp.sin(wp.pi * th_))
            P[t] = wp.vec3(nxy[0], nxy[1], z)
            O[t] = wp.vec2(0.0, 0.0)
            flat[t] = 0
        else:                              # the stationary side slides s toward the line
            nxy = xy + s * n
            P[t] = wp.vec3(nxy[0], nxy[1], z0)


@wp.kernel
def k_line_bbox(P: wp.array(dtype=wp.vec3), O: wp.array(dtype=wp.vec2), phi: wp.array(dtype=float),
                th: wp.array(dtype=float), flat: wp.array(dtype=int), h: float, box: wp.array(dtype=float)):
    t = wp.tid()
    p = P[t]
    cx = p[0]
    cy = p[1]
    e = 0.5 * th[t]
    if flat[t] == 1:
        cx = p[0] - O[t][0]
        cy = p[1] - O[t][1]
        e = 0.5 * h * (wp.abs(wp.cos(phi[t])) + wp.abs(wp.sin(phi[t])))
    wp.atomic_min(box, 0, cx - e)
    wp.atomic_max(box, 1, cx + e)
    wp.atomic_min(box, 2, cy - e)
    wp.atomic_max(box, 3, cy + e)
    wp.atomic_max(box, 4, p[2] + 0.5 * th[t])


# ------------------------------------------------------------------ driver
def parse_lines(spec: str | None) -> list[dict]:
    """'x1,y1,x2,y2,L; ...' (mm) -> [{"a": [x1, y1], "b": [x2, y2], "flip": "L"}, ...]"""
    out = []
    for tok in (spec or "").split(";"):
        tok = tok.strip()
        if not tok:
            continue
        v = [s_.strip() for s_ in tok.split(",")]
        if len(v) != 5 or v[4].upper() not in ("L", "R"):
            raise ValueError(f"bad custom fold '{tok}', expected x1,y1,x2,y2,L|R (mm)")
        out.append({"a": [float(v[0]), float(v[1])], "b": [float(v[2]), float(v[3])], "flip": v[4].upper()})
    return out


def format_lines(lines: list[dict]) -> str:
    return "; ".join(f"{l_['a'][0]:g},{l_['a'][1]:g},{l_['b'][0]:g},{l_['b'][1]:g},{l_['flip']}" for l_ in lines)


def line_frame(line: dict):
    """Unit direction u (a -> b), unit normal n pointing INTO the flipped side, angle of u."""
    a = np.asarray(line["a"], np.float64)
    b = np.asarray(line["b"], np.float64)
    L = float(np.linalg.norm(b - a))
    if not L > 1e-6:
        raise ValueError("fold line needs two different points")
    u = (b - a) / L
    left = np.array([-u[1], u[0]])
    n = left if line["flip"] == "L" else -left
    return a, u, n, math.atan2(u[1], u[0])


def flip_side_counts(pts_xy: np.ndarray, line: dict):
    """(points on the left, points on the right) of the line: used to pick the default (smaller) side."""
    a, u, _, _ = line_frame(line)
    left = np.array([-u[1], u[0]])
    d = (pts_xy - a) @ left
    return int((d > EPS).sum()), int((d < -EPS).sum())


class LineFold:
    """Free-line folds on the 3D points of one stored fold_warp stage (cloth grid + board grid)."""

    def __init__(self, base: dict, shape, p: Params, device: str | None = None):
        self.p, self.dev = p, wp.get_device(device)
        self._cloth_shape = tuple(shape)
        pc = base["pos"]
        pb = base.get("board_pos")
        self.nc = len(pc)
        self.board_shape = tuple(base.get("board_shape") or (0, 0))
        self.nb = 0 if pb is None else len(pb)
        pts = pc if pb is None else np.concatenate([pc, pb])
        n = len(pts)
        flat = np.asarray(base.get("flat", np.ones(n)), np.int32)[:n]
        th = np.asarray(base["th"], np.float32)[:n]
        if "foot_xy" in base and not base.get("settle_info"):
            off = pts[:, :2] - np.asarray(base["foot_xy"], np.float32)[:n]
        else:          # physics-settled points: no cell footprint to recover, the point is its centre
            off = np.zeros((n, 2), np.float32)
        off[flat == 0] = 0.0
        d = self.dev
        self.P = wp.array(pts.astype(np.float32), dtype=wp.vec3, device=d)
        self.O = wp.array(off.astype(np.float32), dtype=wp.vec2, device=d)
        self.phi = wp.zeros(n, dtype=float, device=d)
        self.th = wp.array(th, dtype=float, device=d)
        self.flat = wp.array(flat, dtype=int, device=d)
        self.n = n
        self.max_fix_iter = 0
        self.overlap_tol = 0.1

    # -- column heights on a raster of res/2 cells
    def _raster(self):
        h = self.p.res
        P = self.P.numpy()
        lo = P[:, :2].min(0) - 2 * h
        hi = P[:, :2].max(0) + 2 * h
        cell = 0.5 * h
        shape = (int(math.ceil((hi[0] - lo[0]) / cell)), int(math.ceil((hi[1] - lo[1]) / cell)))
        R = wp.zeros(shape, dtype=float, device=self.dev)
        wp.launch(k_splat, self.n, [self.P, self.O, self.phi, self.th, self.flat, float(h), R,
                                    float(lo[0]), float(lo[1]), float(cell)], device=self.dev)
        return R, float(lo[0]), float(lo[1]), cell

    def fold(self, line: dict) -> dict:
        p, h, dev = self.p, self.p.res, self.dev
        a, u, n, alpha = line_frame(line)
        P = self.P.numpy()
        dist = (P[:, :2] - a) @ n
        n_flip = int((dist > EPS).sum())
        if n_flip == 0:
            raise ValueError("nothing on the side to flip: move the line or swap the side")
        if n_flip == self.n:
            raise ValueError("everything is on the side to flip: the line must cross the material")
        b_d = dist[self.nc:]
        rigid = int(self.nb > 0 and bool((b_d > EPS).any()))
        straddle = bool(self.nb > 0 and (b_d > EPS).any() and (b_d < -EPS).any())
        R, ox, oy, cell = self._raster()
        av, nv, uv = wp.vec2(*map(float, a)), wp.vec2(*map(float, n)), wp.vec2(*map(float, u))
        D = wp.zeros(1, dtype=float, device=dev)
        wp.launch(k_line_hinge, R.shape, [R, ox, oy, cell, av, nv, float(h), D], device=dev)
        Dv = float(D.numpy()[0])
        s = p.bend_factor * math.pi * Dv / 2.0
        lift = 0.0
        if rigid:
            L = wp.zeros(1, dtype=float, device=dev)
            wp.launch(k_line_lift, self.n, [self.P, self.th, self.flat, R, ox, oy, cell, av, nv, float(s), float(h),
                                            EPS, L], device=dev)
            lift = max(0.0, float(L.numpy()[0]))
        wp.launch(k_line_fold, self.n, [self.P, self.O, self.phi, self.th, self.flat, R, ox, oy, cell, av, nv, uv,
                                        float(2.0 * alpha), float(s), rigid, float(lift), float(h), EPS], device=dev)
        rec = {"a_mm": [float(v) for v in line["a"]], "b_mm": [float(v) for v in line["b"]], "flip": line["flip"],
               "angle_deg": round(math.degrees(alpha), 3), "hinge_h_mm": round(Dv, 3), "bend_mm": round(s, 3),
               "points_flipped": n_flip}
        if rigid:
            rec["board"] = "folds" if straddle else "rolls"
            rec["lift_mm"] = round(lift, 3)
        return rec

    # -- state in the same layout as fold_warp stages (so the viewer draws it unchanged)
    def state(self) -> dict:
        dev, h = self.dev, self.p.res
        box = wp.array(np.array([1e30, -1e30, 1e30, -1e30, 0.0], np.float32), dtype=float, device=dev)
        wp.launch(k_line_bbox, self.n, [self.P, self.O, self.phi, self.th, self.flat, float(h), box], device=dev)
        pts = self.P.numpy().astype(np.float32)
        col, ov = self._check(pts)
        flat = self.flat.numpy().copy()
        return {"pos": pts[: self.nc], "board_pos": pts[self.nc:] if self.nb else None,
                "board_shape": self.board_shape, "collision": col, "overlap_pts": ov,
                "bbox_extents_mm": [float(v) for v in box.numpy()],
                "flat": flat, "th": self.th.numpy().copy(),
                "foot_xy": (pts[:, :2] - self.O.numpy()).astype(np.float32)}

    def _check(self, pts: np.ndarray):
        """3D overlap CHECK only (no fix), with fold_warp's k_collide: sheet neighbours within 2 cells are
        skipped; concentric bend layers sit exactly th apart by construction, so they pass."""
        from fold_warp import grid_tris
        dev = self.dev
        nx, ny = self._cloth_shape
        bx, by = self.board_shape if self.nb else (0, 1)
        tris = grid_tris(nx, ny)
        if self.nb and bx > 1 and by > 1:
            tris = np.concatenate([tris, grid_tris(bx, by, self.nc)])
        V = wp.array(pts, dtype=wp.vec3, device=dev)
        tri = wp.array(tris, dtype=int, device=dev)
        hv_np = 0.5 * self.th.numpy()
        hv = wp.array(hv_np, dtype=float, device=dev)
        mesh = wp.Mesh(points=V, indices=tri)
        n = len(pts)
        ones = wp.array(np.ones(n, np.int32), dtype=int, device=dev)       # no bend-bundle pairs to skip
        idx = wp.array(np.arange(n, dtype=np.int32), dtype=int, device=dev)
        neg = wp.array(np.full(n, -1, np.int32), dtype=int, device=dev)
        D = wp.zeros(n, dtype=wp.vec3, device=dev)
        N = wp.zeros(n, dtype=float, device=dev)
        S = wp.zeros(3, dtype=float, device=dev)
        W = wp.zeros(n, dtype=float, device=dev)
        K = wp.zeros(n, dtype=int, device=dev)
        wp.launch(k_collide, n, [mesh.id, V, tri, hv, float(hv_np.max()), self.nc, ny, by, idx, idx, ones, neg, 0,
                                 D, N, S, W, K, float(self.overlap_tol)], device=dev)
        s = S.numpy()
        col = {"checked": True, "fixed": False, "tolerance_mm": self.overlap_tol,
               "overlaps_before": int(s[0]), "max_overlap_before_mm": round(float(s[1]), 3),
               "overlaps_after": int(s[0]), "max_overlap_after_mm": round(float(s[1]), 3),
               "within_tolerance": int(s[2]), "iterations": 0}
        return col, pts[W.numpy() > 0.0].astype(np.float32)


def custom_fold_states(base: dict, shape, p: Params, lines: list[dict], device: str | None = None):
    """Apply the custom lines in order to one stored stage. Returns (states, records): states[i] is the
    packet after custom fold i + 1, each in the fold_warp stage layout with a "label"."""
    eng = LineFold(base, shape, p, device)
    states, recs = [], []
    for i, line in enumerate(lines, 1):
        rec = eng.fold(line)
        st = eng.state()
        st["label"] = (f"Custom {i}: ({line['a'][0]:.0f}, {line['a'][1]:.0f}) -> ({line['b'][0]:.0f}, "
                       f"{line['b'][1]:.0f}) flip {line['flip']}" + (f" (board {rec['board']})" if "board" in rec else ""))
        st["custom"] = rec
        states.append(st)
        recs.append(rec)
    return states, recs


def simulate_custom(params: Params, base_stage: int, lines: list[dict], device: str | None = None, folds=None) -> dict:
    """fold_warp stages (auto plan or explicit axis folds) up to base_stage, then the custom lines.
    base_stage: 0 = start (board placed), k = after fold k, -1 = final packet of the plan."""
    wp.init()
    S = simulate_states(params, device, folds, all_stages=True)
    stages = S["stages"]
    if not -len(stages) <= base_stage < len(stages):
        raise ValueError(f"base stage {base_stage} out of range (0..{len(stages) - 1})")
    bi = base_stage % len(stages)
    custom, recs = custom_fold_states(stages[bi], S["shape"], params, lines, device)
    end = custom[-1] if custom else stages[bi]
    x0, x1, y0, y1, hz = end["bbox_extents_mm"]
    S.update(base_index=bi, custom=custom, custom_end=end,
             custom_result={"bbox_mm": {"x": round(x1 - x0, 2), "y": round(y1 - y0, 2), "h": round(hz, 2)},
                            "base_stage": bi, "base_label": stages[bi].get("label", ""), "custom_folds": recs,
                            "lines": format_lines(lines), "collision": end.get("collision"),
                            "engine": "fold_line (free-line CAD fold, Warp)"})
    return S


def main(argv=None):
    ap = argparse.ArgumentParser(description="Custom folds about any drawn line (Warp, CAD fold): final bbox.")
    ap.add_argument("--params-json")
    for f in fields(Params):
        ap.add_argument("--" + f.name.replace("_", "-"), type=type(f.default), default=None)
    ap.add_argument("--folds", help="axis folds of fold_warp before the base stage (default: auto plan)")
    ap.add_argument("--base", type=int, default=0, help="stage to fold from: 0 = start, k = after fold k, -1 = final")
    ap.add_argument("--lines", required=True, help="'x1,y1,x2,y2,L|R; ...' mm, sheet coordinates")
    ap.add_argument("--device", default=None)
    ap.add_argument("--json", action="store_true")
    a = vars(ap.parse_args(argv))
    kw = load_params_json(a["params_json"]) if a["params_json"] else {}
    kw.update({f.name: a[f.name] for f in fields(Params) if a[f.name] is not None})
    from fold_warp import parse_folds
    S = simulate_custom(Params(**kw), a["base"], parse_lines(a["lines"]), a["device"], parse_folds(a["folds"]))
    r = S["custom_result"]
    if a["json"]:
        print(json.dumps(r, indent=2))
        return
    b = r["bbox_mm"]
    print(f"base: {r['base_label']}")
    for i, f in enumerate(r["custom_folds"], 1):
        print(f"  custom {i}: {f['a_mm']} -> {f['b_mm']} flip {f['flip']}  angle {f['angle_deg']} deg  "
              f"hinge {f['hinge_h_mm']} mm, bend {f['bend_mm']} mm" + (f"  board {f['board']}" if "board" in f else ""))
    print(f"Folded bbox: {b['x']:.1f} x {b['y']:.1f} x {b['h']:.1f} mm  (x * y * height)")


if __name__ == "__main__":
    main()
