#!/usr/bin/env python3
"""
fold_warp.py - NVIDIA Warp (GPU) geometry engine for the CAD-style sheet-around-board fold.
No physics: every fold is an exact flat fold (sheet-metal style) about a straight line.
The fold PLAN and Params live in fold_bbox.py; the spec is FOLD_BBOX_SPEC.md.

Cloth AND board are cells on a grid (cell size res). Each cell carries:
    ix, iy    current column (grid units)       zb, th   bottom z and thickness (mm)
    w         1 = flat, 0 = inside a bend       mat      0 = cloth, 1 = board (foldable cardboard)
    b_*       bend data: arc parameter theta, radius r, outward sign, axis, z direction
One fold = one kernel launch:
  - normal fold: cells past the line are mirrored onto the stack; cloth near the line wraps the
    hinge (pi*D/2 consumed, D = stack height at the hinge)
  - rigid fold (board on the flipped side, e.g. rolling the board bundle or folding the board in
    half): the flipped part mirrors exactly and the hinge cloth is pulled from the stationary side
Stacking is exact for mixed thicknesses: a flipped cell's new bottom is
    zb' = H[dest] + (H[src] - zb - th)       (H = column height before the fold)
Each layer in a hinge gets its own radius r = zc - z (zc = hinge axis height), so the bends nest
concentrically like a real folded stack.

    python foldbbox/fold_warp.py --params-json ../video_estimates.json [--folds ...] [--json]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from dataclasses import asdict, fields

import numpy as np
import warp as wp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fold_bbox import Params, plan_run  # noqa: E402

wp.config.quiet = True


# ------------------------------------------------------------------ kernels
@wp.func
def col_id(x: int, y: int, ox: int, oy: int, gy: int):
    return (x + ox) * gy + (y + oy)


@wp.func
def col_on(axis: int, a: int, other: int, ox: int, oy: int, gy: int):
    # column whose coordinate along `axis` is a and along the other axis is `other`
    if axis == 0:
        return col_id(a, other, ox, oy, gy)
    return col_id(other, a, ox, oy, gy)


@wp.kernel
def k_extents(ix: wp.array(dtype=int), iy: wp.array(dtype=int), mat: wp.array(dtype=int), want: int,
              out: wp.array(dtype=int)):
    t = wp.tid()
    if want >= 0 and mat[t] != want:
        return
    wp.atomic_min(out, 0, ix[t])
    wp.atomic_max(out, 1, ix[t])
    wp.atomic_min(out, 2, iy[t])
    wp.atomic_max(out, 3, iy[t])


@wp.kernel
def k_height(ix: wp.array(dtype=int), iy: wp.array(dtype=int), w: wp.array(dtype=int),
             zb: wp.array(dtype=float), th: wp.array(dtype=float), mat: wp.array(dtype=int),
             H: wp.array(dtype=float), C: wp.array(dtype=int), ox: int, oy: int, gy: int):
    # H = top surface of each column, C = number of flat cloth layers in it
    t = wp.tid()
    if w[t] == 1:
        c = col_id(ix[t], iy[t], ox, oy, gy)
        wp.atomic_max(H, c, zb[t] + th[t])
        if mat[t] == 0:
            wp.atomic_add(C, c, 1)


@wp.kernel
def k_hinge(H: wp.array(dtype=float), axis: int, k: int, lo: int, ox: int, oy: int, gy: int,
            out: wp.array(dtype=float)):
    j = wp.tid() + lo
    wp.atomic_max(out, 0, H[col_on(axis, k - 1, j, ox, oy, gy)])
    wp.atomic_max(out, 0, H[col_on(axis, k, j, ox, oy, gy)])


@wp.kernel
def k_fold(ix: wp.array(dtype=int), iy: wp.array(dtype=int), w: wp.array(dtype=int),
           zb: wp.array(dtype=float), th: wp.array(dtype=float),
           b_theta: wp.array(dtype=float), b_r: wp.array(dtype=float), b_sign: wp.array(dtype=float),
           b_axis: wp.array(dtype=int), b_zdir: wp.array(dtype=float), H: wp.array(dtype=float),
           axis: int, k: int, side_gt: int, s: int, rigid: int, bf: float, h: float,
           ox: int, oy: int, gy: int, lift: float):
    """Sheet-metal fold of a stack. All layers slide by the same s cells (s = pi*D/2 / res, the mean
    layer's consumption), so earlier fold edges stay square and connected (no creep/shingling);
    each layer still bends on its own concentric half circle of radius r.
    Layer by layer: A flipped layer rotates 180 deg about the hinge axis
    at height zc = (Hs + Hf) / 2 (stack tops either side of the line in this row). A layer at distance
    r = zc - z bends on its own half circle and uses pi*r of its length: taken from the flipped side, or
    for a rigid board bundle from the stationary side (which slides toward the line).
    zb of a bend cell is the straight-line height between the two layers it joins, so every cell's
    radius, and therefore its slide, varies smoothly along the sheet (no tears)."""
    t = wp.tid()
    x = ix[t]
    y = iy[t]
    a = x
    other = y
    if axis == 1:
        a = y
        other = x
    flip = a < k
    c_stat = k
    c_flip = k - 1
    sgn = -1.0            # bulge direction: toward the vacated side
    line_col = k          # column next to the line on the landing side
    if side_gt == 1:
        flip = a >= k
        c_stat = k - 1
        c_flip = k
        sgn = 1.0
        line_col = k - 1
    Hs = H[col_on(axis, c_stat, other, ox, oy, gy)]
    Hf = H[col_on(axis, c_flip, other, ox, oy, gy)]
    zc = 0.5 * (Hs + Hf + lift)     # a lifted rigid half rotates about an axis lift/2 higher
    z0 = zb[t]
    r = wp.max(zc - (z0 + 0.5 * th[t]), 0.5 * th[t])
    si = s
    zmir = Hs + Hf - z0 - th[t] + lift            # exact rotation about the hinge axis (+ rest on highest point)
    na = a
    if flip:
        d = k - 1 - a
        if side_gt == 1:
            d = a - k
        if rigid == 1:
            si = 0
        if d >= si:
            dn = d - si
            na = k + dn
            if side_gt == 1:
                na = k - 1 - dn
            if rigid == 1:
                zb[t] = zmir
            else:   # cloth drapes onto whatever stack is under its landing spot
                zb[t] = H[col_on(axis, na, other, ox, oy, gy)] + (H[col_id(x, y, ox, oy, gy)] - z0 - th[t])
            if w[t] == 0:
                if b_axis[t] == axis:
                    b_sign[t] = -b_sign[t]
                b_zdir[t] = -b_zdir[t]
        else:       # this cell becomes part of the new bend (or stays bent)
            na = line_col
            th_ = (float(d) + 0.5) / float(si)
            zl = H[col_on(axis, line_col, other, ox, oy, gy)] + (H[col_id(x, y, ox, oy, gy)] - z0 - th[t])
            zb[t] = z0 + th_ * (zl - z0)
            if w[t] == 1:
                w[t] = 0
            b_theta[t] = th_
            b_axis[t] = axis
            b_sign[t] = sgn
            b_r[t] = r
            b_zdir[t] = 1.0
    elif rigid == 1:
        ds = a - k
        if side_gt == 1:
            ds = k - 1 - a
        if ds < si:
            na = line_col
            th_ = (float(ds) + 0.5) / float(si)
            zb[t] = zmir + th_ * (z0 - zmir)
            if w[t] == 1:
                w[t] = 0
            b_theta[t] = th_
            b_axis[t] = axis
            b_sign[t] = sgn
            b_r[t] = r
            b_zdir[t] = -1.0
        else:
            na = a - si
            if side_gt == 1:
                na = a + si
    if axis == 0:
        ix[t] = na
    else:
        iy[t] = na


@wp.kernel
def k_rigid_lift(ix: wp.array(dtype=int), iy: wp.array(dtype=int), w: wp.array(dtype=int),
                 zb: wp.array(dtype=float), th: wp.array(dtype=float), H: wp.array(dtype=float),
                 axis: int, k: int, side_gt: int, s: int, ox: int, oy: int, gy: int, out: wp.array(dtype=float)):
    """Rigid fold (board bundle): the mirrored half is one stiff body, so it rests on the HIGHEST point of the
    stack it lands on, not just on the hinge height. out[0] = how far it must be lifted so no flipped cell
    goes below the (slid) stationary stack in its landing column."""
    t = wp.tid()
    if w[t] == 0:
        return
    a = ix[t]
    other = iy[t]
    if axis == 1:
        a = iy[t]
        other = ix[t]
    if side_gt == 1:
        if a < k:
            return
        d = a - k
        na = k - 1 - d
        src = na - s          # stationary cells slide toward the line by s
        c_stat = k - 1
        c_flip = k
    else:
        if a >= k:
            return
        d = k - 1 - a
        na = k + d
        src = na + s
        c_stat = k
        c_flip = k - 1
    Hs = H[col_on(axis, c_stat, other, ox, oy, gy)]
    Hf = H[col_on(axis, c_flip, other, ox, oy, gy)]
    zmir = Hs + Hf - zb[t] - th[t]
    wp.atomic_max(out, 0, H[col_on(axis, src, other, ox, oy, gy)] - zmir)


@wp.kernel
def k_board_init(ix: wp.array(dtype=int), iy: wp.array(dtype=int), zb: wp.array(dtype=float),
                 H: wp.array(dtype=float), base: int, ox: int, oy: int, gy: int):
    t = wp.tid() + base
    zb[t] = H[col_id(ix[t], iy[t], ox, oy, gy)]


@wp.kernel
def k_flat_z(w: wp.array(dtype=int), zb: wp.array(dtype=float), th: wp.array(dtype=float),
             base: int, ny: int, Z: wp.array2d(dtype=float)):
    i, j = wp.tid()
    t = base + i * ny + j
    Z[i, j] = zb[t] + 0.5 * th[t]


@wp.kernel
def k_smooth(Zi: wp.array2d(dtype=float), Zo: wp.array2d(dtype=float), w: wp.array(dtype=int),
             base: int, nx: int, ny: int):
    i, j = wp.tid()
    if w[base + i * ny + j] == 1:
        Zo[i, j] = Zi[i, j]
        return
    Zo[i, j] = 0.25 * (Zi[wp.max(i - 1, 0), j] + Zi[wp.min(i + 1, nx - 1), j]
                       + Zi[i, wp.max(j - 1, 0)] + Zi[i, wp.min(j + 1, ny - 1)])


@wp.kernel
def k_positions(ix: wp.array(dtype=int), iy: wp.array(dtype=int), w: wp.array(dtype=int),
                zb: wp.array(dtype=float), th: wp.array(dtype=float),
                b_theta: wp.array(dtype=float), b_r: wp.array(dtype=float), b_sign: wp.array(dtype=float),
                b_axis: wp.array(dtype=int), b_zdir: wp.array(dtype=float),
                Z: wp.array2d(dtype=float), base: int, ny: int, h: float,
                P: wp.array(dtype=wp.vec3), box: wp.array(dtype=float)):
    i, j = wp.tid()
    t = base + i * ny + j
    px = (float(ix[t]) + 0.5) * h
    py = (float(iy[t]) + 0.5) * h
    pz = Z[i, j]
    if w[t] == 1:
        # flat cloth ends AT a fold line, not at its cell centre: pull edge vertices that border a bend
        # out by half a cell so each bend's arc starts where the flat layer really ends (no saw-teeth)
        nx_ = Z.shape[0]
        sx = float(0.0)
        sy = float(0.0)
        for q in range(4):
            ni = i
            nj = j
            if q == 0:
                ni = i - 1
            if q == 1:
                ni = i + 1
            if q == 2:
                nj = j - 1
            if q == 3:
                nj = j + 1
            if ni >= 0 and ni < nx_ and nj >= 0 and nj < ny:
                nb = base + ni * ny + nj
                if w[nb] == 0 and b_axis[nb] >= 0:
                    if b_axis[nb] == 0:
                        sx = b_sign[nb] * 0.5 * h
                    else:
                        sy = b_sign[nb] * 0.5 * h
        px += sx
        py += sy
        wp.atomic_min(box, 0, float(ix[t]) * h)
        wp.atomic_max(box, 1, float(ix[t] + 1) * h)
        wp.atomic_min(box, 2, float(iy[t]) * h)
        wp.atomic_max(box, 3, float(iy[t] + 1) * h)
        wp.atomic_max(box, 4, zb[t] + th[t])
    else:
        if b_axis[t] >= 0:
            th_ = b_theta[t]
            r = b_r[t]
            zd = b_zdir[t]
            # Z is the straight line between the arc's two ends; put the cell on its own half circle
            zc = pz - zd * (th_ - 0.5) * 2.0 * r
            pz = zc - zd * r * wp.cos(wp.pi * th_)
            off = b_sign[t] * (0.5 * h + r * wp.sin(wp.pi * th_))
            if b_axis[t] == 0:
                px += off
            else:
                py += off
        wp.atomic_min(box, 0, px - 0.5 * th[t])
        wp.atomic_max(box, 1, px + 0.5 * th[t])
        wp.atomic_min(box, 2, py - 0.5 * th[t])
        wp.atomic_max(box, 3, py + 0.5 * th[t])
        wp.atomic_max(box, 4, pz + 0.5 * th[t])
    P[i * ny + j] = wp.vec3(px, py, pz)


@wp.kernel
def k_board_layers(ix: wp.array(dtype=int), iy: wp.array(dtype=int), w: wp.array(dtype=int),
                   C: wp.array(dtype=int), base: int, ox: int, oy: int, gy: int, out: wp.array(dtype=int)):
    t = wp.tid() + base
    if w[t] == 1:
        c = C[col_id(ix[t], iy[t], ox, oy, gy)]
        wp.atomic_min(out, 0, c)
        wp.atomic_max(out, 1, c)


# ------------------------------------------------------------------ 3D collision check / fix
@wp.func
def closest_on_tri(p: wp.vec3, a: wp.vec3, b: wp.vec3, c: wp.vec3):
    """Closest point to p on triangle abc (Ericson, Real-Time Collision Detection 5.1.5)."""
    ab = b - a
    ac = c - a
    ap = p - a
    d1 = wp.dot(ab, ap)
    d2 = wp.dot(ac, ap)
    if d1 <= 0.0 and d2 <= 0.0:
        return a
    bp = p - b
    d3 = wp.dot(ab, bp)
    d4 = wp.dot(ac, bp)
    if d3 >= 0.0 and d4 <= d3:
        return b
    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        return a + ab * (d1 / (d1 - d3))
    cp = p - c
    d5 = wp.dot(ab, cp)
    d6 = wp.dot(ac, cp)
    if d6 >= 0.0 and d5 <= d6:
        return c
    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        return a + ac * (d2 / (d2 - d6))
    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        return b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)))
    den = 1.0 / (va + vb + vc)
    return a + ab * (vb * den) + ac * (vc * den)


@wp.func
def grid_ij(v: int, nc: int, ny: int, by: int):
    if v < nc:
        return wp.vec2i(v // ny, v - (v // ny) * ny)
    u = v - nc
    return wp.vec2i(u // by, u - (u // by) * by)


@wp.func
def same_patch(v: int, u: int, nc: int, ny: int, by: int, ix: wp.array(dtype=int), iy: wp.array(dtype=int),
               w: wp.array(dtype=int), b_axis: wp.array(dtype=int)) -> bool:
    """Pairs the fold construction already keeps apart, so they are not collision pairs:
    sheet neighbours (within 2 cells on the flat sheet, same body) and two cells of one bend bundle
    (same column, same bend axis: concentric arcs, radii th apart by construction)."""
    if w[v] == 0 and w[u] == 0 and b_axis[v] == b_axis[u] and ix[v] == ix[u] and iy[v] == iy[u]:
        return True       # one bend bundle (cloth and board wrapped together): concentric by construction
    if (v < nc) != (u < nc):
        return False
    a = grid_ij(v, nc, ny, by)
    b = grid_ij(u, nc, ny, by)
    if wp.abs(a[0] - b[0]) <= 2 and wp.abs(a[1] - b[1]) <= 2:
        return True
    return False


@wp.kernel
def k_collide(mesh: wp.uint64, V: wp.array(dtype=wp.vec3), tri: wp.array(dtype=int), hv: wp.array(dtype=float),
              hmax: float, nc: int, ny: int, by: int, ix: wp.array(dtype=int), iy: wp.array(dtype=int),
              w: wp.array(dtype=int), b_axis: wp.array(dtype=int), fix: int,
              D: wp.array(dtype=wp.vec3), N: wp.array(dtype=float), stats: wp.array(dtype=float),
              W: wp.array(dtype=float), K: wp.array(dtype=int), tol: float):
    """Vertex-vs-triangle check over the whole packet (cloth + board). Two surfaces must stay at least
    (half thickness + half thickness) apart: cloth-cloth = one layer thickness, cloth-board = (th + board_t)/2.
    fix=1 accumulates a push-apart correction (Jacobi), split between the vertex and the triangle;
    the board is treated as rigid (only cloth moves)."""
    v = wp.tid()
    p = V[v]
    r = hv[v] + hmax
    q = wp.mesh_query_aabb(mesh, p - wp.vec3(r, r, r), p + wp.vec3(r, r, r))
    f = int(0)
    worst = float(0.0)
    kind = int(0)
    shallow = int(0)
    while wp.mesh_query_aabb_next(q, f):
        i0 = tri[3 * f]
        i1 = tri[3 * f + 1]
        i2 = tri[3 * f + 2]
        if i0 == v or i1 == v or i2 == v:
            continue
        if same_patch(v, i0, nc, ny, by, ix, iy, w, b_axis) or same_patch(v, i1, nc, ny, by, ix, iy, w, b_axis) \
                or same_patch(v, i2, nc, ny, by, ix, iy, w, b_axis):
            continue
        a = V[i0]
        b = V[i1]
        c = V[i2]
        nf = wp.cross(b - a, c - a)
        if wp.length(nf) < 1.0e-6:
            continue
        need = hv[v] + (hv[i0] + hv[i1] + hv[i2]) / 3.0
        cp = closest_on_tri(p, a, b, c)
        dv = p - cp
        d = wp.length(dv)
        pen = need - d
        if pen <= 0.05 * need:
            continue
        if pen <= tol:
            shallow = 1                    # within mesh tolerance: draped-step slope on the cell mesh
            continue
        if pen > worst:
            worst = pen
            kind = 1                       # cloth vs cloth
            if i0 >= nc:
                kind = 2                   # cloth vertex vs board
            if v >= nc:
                kind = 3                   # board vertex vs cloth
            K[v] = kind
        if fix == 1:
            n = wp.normalize(nf)
            if d > 1.0e-6:
                n = dv / d
            elif n[2] < 0.0:
                n = -n
            # only the penetrating cloth point moves, out along the separation direction, half a step per pass
            if v < nc:
                wp.atomic_add(D, v, n * (0.5 * pen))
                wp.atomic_add(N, v, 1.0)
            else:   # the board is rigid: the cloth triangle it pokes into moves off it
                for k in range(3):
                    u = tri[3 * f + k]
                    if u < nc:
                        wp.atomic_add(D, u, -n * (0.5 * pen))
                        wp.atomic_add(N, u, 1.0)
    W[v] = worst
    if shallow == 1 and worst == 0.0:
        wp.atomic_add(stats, 2, 1.0)
    if worst > 0.0:
        wp.atomic_add(stats, 0, 1.0)
        wp.atomic_max(stats, 1, worst)


@wp.kernel
def k_apply(V: wp.array(dtype=wp.vec3), D: wp.array(dtype=wp.vec3), N: wp.array(dtype=float),
            hv: wp.array(dtype=float)):
    v = wp.tid()
    if N[v] > 0.0:
        p = V[v] + D[v] / N[v]
        p = wp.vec3(p[0], p[1], wp.max(p[2], hv[v]))   # never through the table
        V[v] = p


@wp.kernel
def k_bbox(ix: wp.array(dtype=int), iy: wp.array(dtype=int), w: wp.array(dtype=int), zb: wp.array(dtype=float),
           th: wp.array(dtype=float), P0: wp.array(dtype=wp.vec3), P1: wp.array(dtype=wp.vec3), base: int, ny: int,
           h: float, box: wp.array(dtype=float)):
    """bbox after the collision fix: same rule as k_positions (flat cell = its footprint and top, bend cell =
    its 3D point +- th/2), moved by the fix's displacement of that cell."""
    i, j = wp.tid()
    t = base + i * ny + j
    v = i * ny + j
    d = P1[v] - P0[v]
    if w[t] == 1:
        wp.atomic_min(box, 0, float(ix[t]) * h + d[0])
        wp.atomic_max(box, 1, float(ix[t] + 1) * h + d[0])
        wp.atomic_min(box, 2, float(iy[t]) * h + d[1])
        wp.atomic_max(box, 3, float(iy[t] + 1) * h + d[1])
        wp.atomic_max(box, 4, zb[t] + th[t] + d[2])
    else:
        p = P1[v]
        wp.atomic_min(box, 0, p[0] - 0.5 * th[t])
        wp.atomic_max(box, 1, p[0] + 0.5 * th[t])
        wp.atomic_min(box, 2, p[1] - 0.5 * th[t])
        wp.atomic_max(box, 3, p[1] + 0.5 * th[t])
        wp.atomic_max(box, 4, p[2] + 0.5 * th[t])


def grid_tris(nx: int, ny: int, off: int = 0) -> np.ndarray:
    i, j = np.meshgrid(np.arange(nx - 1), np.arange(ny - 1), indexing="ij")
    a = (i * ny + j).ravel() + off
    b, c, d = a + ny, a + 1, a + ny + 1
    return np.stack([a, b, d, a, d, c], 1).reshape(-1).astype(np.int32)


MODEL_LABELS = {
    "cad": "CAD fold: exact geometry, no physics (collisions only checked)",
    "cloth": "Cloth-like: CAD fold + 3D collision fix + squash under press, no physics",
    "settle": "Cloth settle: cloth-like fold, then Newton VBD cloth physics (gravity, press, self-collision)",
}


def squash_factor(p) -> float:
    """Layer thickness under the packing press (Kawabata-style): a layer is cloth_t*loft when pressed hard
    and loft_free times thicker when loose. t(P) = t_pressed * (1 + (loft_free - 1) * exp(-P / 0.5 kPa))."""
    if p.model == "cad":
        return 1.0
    return 1.0 + (p.loft_free - 1.0) * math.exp(-max(p.press_kpa, 0.0) / 0.5)


# ------------------------------------------------------------------ driver
_FIELDS_I = ("ix", "iy", "w", "mat", "b_axis")
_FIELDS_F = ("zb", "th", "b_theta", "b_r", "b_sign", "b_zdir")


class WarpFold:
    def __init__(self, p: Params, device: str | None = None):
        self.p, self.dev = p, wp.get_device(device)
        h = p.res
        nx, ny = max(1, round(p.sheet_w / h)), max(1, round(p.sheet_l / h))
        self.shape, self.nc = (nx, ny), nx * ny
        self.board_shape, self.nb = (0, 0), 0
        # column grid with margin: columns stay within [-nx, 2nx) x [-ny, 2ny)
        self.ox, self.oy, self.gx, self.gy = nx, ny, 3 * nx, 3 * ny
        ii, jj = np.meshgrid(np.arange(nx, dtype=np.int32), np.arange(ny, dtype=np.int32), indexing="ij")
        te = p.cloth_t * p.loft * squash_factor(p)
        self.th_cloth = te
        self._upload({"ix": ii.ravel(), "iy": jj.ravel(), "w": np.ones(self.nc, np.int32),
                      "mat": np.zeros(self.nc, np.int32), "b_axis": np.full(self.nc, -1, np.int32),
                      "zb": np.zeros(self.nc, np.float32), "th": np.full(self.nc, te, np.float32),
                      "b_theta": np.zeros(self.nc, np.float32), "b_r": np.zeros(self.nc, np.float32),
                      "b_sign": np.zeros(self.nc, np.float32), "b_zdir": np.zeros(self.nc, np.float32)})
        self.H = wp.zeros(self.gx * self.gy, dtype=float, device=self.dev)
        self.C = wp.zeros(self.gx * self.gy, dtype=int, device=self.dev)
        self.has_board = False
        self.folds: list[dict] = []
        self.record, self.snaps, self.n_pre = False, [], 0
        self.max_fix_iter = 60
        self.overlap_tol = 0.1   # mm: shallower overlaps are mesh tolerance (5 mm cells), reported, not fixed

    def _upload(self, d: dict):
        for k_, v in d.items():
            setattr(self, k_, wp.array(v, dtype=int if k_ in _FIELDS_I else float, device=self.dev))
        self.n = len(d["ix"])

    def _arrays(self):
        return {k_: getattr(self, k_).numpy() for k_ in _FIELDS_I + _FIELDS_F}

    # -- queries used by the plan (fold_bbox.py)
    def _ext(self, want: int):
        out = wp.array(np.array([2**30, -2**30, 2**30, -2**30], np.int32), dtype=int, device=self.dev)
        wp.launch(k_extents, self.n, [self.ix, self.iy, self.mat, want, out], device=self.dev)
        e = out.numpy()
        return [int(e[0]), int(e[1]) + 1, int(e[2]), int(e[3]) + 1]

    def cell_extents(self):
        e = self._ext(-1)
        return [(e[0], e[1]), (e[2], e[3])]

    def board_rect(self):
        return self._ext(1) if self.has_board else None

    def _heights(self):
        self.H.zero_()
        self.C.zero_()
        wp.launch(k_height, self.n, [self.ix, self.iy, self.w, self.zb, self.th, self.mat, self.H, self.C,
                                     self.ox, self.oy, self.gy], device=self.dev)

    # -- operations
    def place_board(self):
        p, h = self.p, self.p.res
        e = self.cell_extents()
        start, size = [], []
        for axis, sz, off in ((0, p.board_w, p.board_dx), (1, p.board_l, p.board_dy)):
            lo, hi = e[axis]
            nb = max(1, round(sz / h))
            start.append(round((lo + hi - nb) / 2 + off / h))
            size.append(nb)
        bx, by = size
        self.board_shape, self.nb = (bx, by), bx * by
        ii, jj = np.meshgrid(np.arange(bx, dtype=np.int32), np.arange(by, dtype=np.int32), indexing="ij")
        A = self._arrays()
        nb = self.nb
        add = {"ix": ii.ravel() + start[0], "iy": jj.ravel() + start[1], "w": np.ones(nb, np.int32),
               "mat": np.ones(nb, np.int32), "b_axis": np.full(nb, -1, np.int32), "zb": np.zeros(nb, np.float32),
               "th": np.full(nb, p.board_t, np.float32), "b_theta": np.zeros(nb, np.float32),
               "b_r": np.zeros(nb, np.float32), "b_sign": np.zeros(nb, np.float32), "b_zdir": np.zeros(nb, np.float32)}
        self._heights()  # cloth-only column heights: the board lands on top of the cloth
        self._upload({k_: np.concatenate([A[k_], add[k_]]) for k_ in A})
        wp.launch(k_board_init, nb, [self.ix, self.iy, self.zb, self.H, self.nc, self.ox, self.oy, self.gy],
                  device=self.dev)
        self.has_board = True

    def on_board_placed(self):
        self.n_pre = len(self.folds)
        self.start = self.state()
        self.start["label"] = "Start (board placed)"

    def _hinge(self, axis: int, k: int) -> float:
        lo, hi = self.cell_extents()[1 - axis]
        D = wp.zeros(1, dtype=float, device=self.dev)
        wp.launch(k_hinge, hi - lo, [self.H, axis, k, lo, self.ox, self.oy, self.gy, D], device=self.dev)
        return float(D.numpy()[0])

    def fold(self, axis: int, k: int, side: str, align: bool = False):
        """align=True (folding a bundle in half): move the line by half the bend allowance so the two
        ends of the folded bundle come out flush, the way a person squares the packet."""
        e = self.cell_extents()[axis]
        gt = side == ">"
        if (gt and e[1] <= k) or (not gt and e[0] >= k):
            return
        self._heights()
        Dv = self._hinge(axis, k)
        s = int(round(self.p.bend_factor * math.pi * Dv / 2.0 / self.p.res))
        if align and s:
            k += (s // 2) if gt else -(s // 2)
            Dv = self._hinge(axis, k)
            s = int(round(self.p.bend_factor * math.pi * Dv / 2.0 / self.p.res))
        rigid, straddle = 0, False
        if self.has_board:
            b = self.board_rect()
            b0, b1 = b[2 * axis], b[2 * axis + 1]
            rigid = int((gt and b1 > k) or (not gt and b0 < k))
            straddle = b0 < k < b1
        lift = 0.0
        if rigid:
            L = wp.zeros(1, dtype=float, device=self.dev)
            wp.launch(k_rigid_lift, self.n, [self.ix, self.iy, self.w, self.zb, self.th, self.H, axis, k, int(gt), s,
                                             self.ox, self.oy, self.gy, L], device=self.dev)
            lift = max(0.0, float(L.numpy()[0]))
        wp.launch(k_fold, self.n, [self.ix, self.iy, self.w, self.zb, self.th, self.b_theta, self.b_r, self.b_sign,
                                   self.b_axis, self.b_zdir, self.H, axis, k, int(gt), s, rigid,
                                   float(self.p.bend_factor), float(self.p.res), self.ox, self.oy, self.gy,
                                   float(lift)], device=self.dev)
        f = {"axis": "xy"[axis], "line_mm": k * self.p.res, "flip": side, "hinge_h_mm": round(Dv, 2)}
        if rigid:
            f["board"] = "folds" if straddle else "rolls"
            f["lift_mm"] = round(lift, 3)
        self.folds.append(f)
        if self.record:
            st = self.state()
            st["label"] = (f"Fold {len(self.folds) - self.n_pre}: {f['axis']} {f['flip']} {f['line_mm']:g} mm"
                           + (f" (board {f['board']})" if "board" in f else ""))
            self.snaps.append(st)

    # -- 3D state + bbox
    def _grid_pos(self, base: int, shape, box):
        nx, ny = shape
        h = self.p.res
        Z = wp.zeros((nx, ny), dtype=float, device=self.dev)
        wp.launch(k_flat_z, (nx, ny), [self.w, self.zb, self.th, base, ny, Z], device=self.dev)
        P = wp.empty(nx * ny, dtype=wp.vec3, device=self.dev)
        wp.launch(k_positions, (nx, ny), [self.ix, self.iy, self.w, self.zb, self.th, self.b_theta, self.b_r,
                                          self.b_sign, self.b_axis, self.b_zdir, Z, base, ny, h, P, box],
                  device=self.dev)
        return P.numpy().astype(np.float32)

    def _new_box(self):
        return wp.array(np.array([1e30, -1e30, 1e30, -1e30, 0.0], np.float32), dtype=float, device=self.dev)

    def _collide(self, pc: np.ndarray, pb, box, fix: bool | None = None):
        """3D collision check of the whole packet; in the cloth-like models also the fix (push apart, Jacobi,
        until no overlap is left or max_iter). Returns (pc, pb, box, stats)."""
        fix = (self.p.model != "cad") if fix is None else fix
        nx, ny = self.shape
        bx, by = self.board_shape if pb is not None else (0, 1)
        pts = pc if pb is None else np.concatenate([pc, pb])
        tris = grid_tris(nx, ny)
        if pb is not None and bx > 1 and by > 1:
            tris = np.concatenate([tris, grid_tris(bx, by, self.nc)])
        dev = self.dev
        V0 = wp.array(pts, dtype=wp.vec3, device=dev)
        V = wp.array(pts, dtype=wp.vec3, device=dev)
        tri = wp.array(tris, dtype=int, device=dev)
        hv_np = 0.5 * self.th.numpy()[: len(pts)]
        hv = wp.array(hv_np, dtype=float, device=dev)
        mesh = wp.Mesh(points=V, indices=tri)
        D = wp.zeros(len(pts), dtype=wp.vec3, device=dev)
        N = wp.zeros(len(pts), dtype=float, device=dev)
        S = wp.zeros(3, dtype=float, device=dev)
        self._W = wp.zeros(len(pts), dtype=float, device=dev)   # per-vertex overlap depth (mm), last check
        self._K = wp.zeros(len(pts), dtype=int, device=dev)     # 1 cloth-cloth, 2 cloth-board, 3 board-cloth
        args = [mesh.id, V, tri, hv, float(hv_np.max()), self.nc, ny, by, self.ix, self.iy, self.w, self.b_axis,
                int(fix), D, N, S, self._W, self._K, self.overlap_tol]
        before = after = None
        it = 0
        for it in range(self.max_fix_iter + 1):
            S.zero_()
            D.zero_()
            N.zero_()
            self._K.zero_()
            wp.launch(k_collide, len(pts), args, device=dev)
            s = S.numpy()
            after = (int(s[0]), float(s[1]), int(s[2]))
            if before is None:
                before = after
            if not fix or after[0] == 0 or it == self.max_fix_iter:
                break
            wp.launch(k_apply, len(pts), [V, D, N, hv], device=dev)
            mesh.refit()
        stats = {"checked": True, "fixed": fix, "tolerance_mm": self.overlap_tol,
                 "overlaps_before": before[0], "max_overlap_before_mm": round(before[1], 3),
                 "overlaps_after": after[0], "max_overlap_after_mm": round(after[1], 3),
                 "within_tolerance": after[2], "iterations": it}
        Wn = self._W.numpy()
        self._overlap_pts = V.numpy()[Wn > 0.0].astype(np.float32)   # points still overlapping (> tolerance)
        if fix and before[0] > 0:
            box = self._new_box()
            h = self.p.res
            wp.launch(k_bbox, (nx, ny), [self.ix, self.iy, self.w, self.zb, self.th, V0[: self.nc], V[: self.nc],
                                         0, ny, h, box], device=dev)
            if pb is not None:
                wp.launch(k_bbox, (bx, by), [self.ix, self.iy, self.w, self.zb, self.th, V0[self.nc:], V[self.nc:],
                                             self.nc, by, h, box], device=dev)
            out = V.numpy().astype(np.float32)
            pc, pb = out[: self.nc], (out[self.nc:] if pb is not None else None)
        return pc, pb, box, stats

    def state(self) -> dict:
        box = self._new_box()
        pc = self._grid_pos(0, self.shape, box)
        pb = self._grid_pos(self.nc, self.board_shape, box) if self.has_board else None
        pre = pc if pb is None else np.concatenate([pc, pb])
        pc, pb, box, col = self._collide(pc, pb, box)
        st = {"pos": pc, "board_pos": pb, "board_shape": self.board_shape, "collision": col,
              "overlap_pts": self._overlap_pts}
        st["bbox_extents_mm"] = [float(v) for v in box.numpy()]     # [x0, x1, y0, y1, h]
        # per point (cloth, then board), for the free-line fold engine (fold_line.py); read-only extras that
        # change nothing above: flat flag, thickness, and the centre of the cell footprint the bbox uses
        # (cell centre + collision-fix shift, the same rule as k_bbox)
        post = pc if pb is None else np.concatenate([pc, pb])
        n = len(post)
        h = self.p.res
        st["flat"] = self.w.numpy()[:n].copy()
        st["th"] = self.th.numpy()[:n].copy()
        st["foot_xy"] = (np.stack([(self.ix.numpy()[:n] + 0.5) * h, (self.iy.numpy()[:n] + 0.5) * h], 1)
                         + (post[:, :2] - pre[:, :2])).astype(np.float32)
        return st

    def result(self, end: dict) -> dict:
        x0, x1, y0, y1, hz = end["bbox_extents_mm"]
        self._heights()
        out = wp.array(np.array([2**30, -2**30], np.int32), dtype=int, device=self.dev)
        if self.has_board:
            wp.launch(k_board_layers, self.nb, [self.ix, self.iy, self.w, self.C, self.nc, self.ox, self.oy, self.gy,
                                                out], device=self.dev)
        w = self.w.numpy()[: self.nc]
        return {
            "bbox_mm": {"x": round(x1 - x0, 2), "y": round(y1 - y0, 2), "h": round(hz, 2)},
            "model": self.p.model,
            "model_label": MODEL_LABELS.get(self.p.model, self.p.model),
            "layer_thickness_mm": round(self.th_cloth, 4),
            "collision": end.get("collision"),
            "settle": end.get("settle_info"),
            "max_flat_layers": int(self.C.numpy().max()),
            "layers_over_board_min_max": [int(v) for v in out.numpy()],
            "n_folds": len(self.folds) - self.n_pre,
            "folds": self.folds[self.n_pre:],
            "prefolds": self.folds[: self.n_pre],
            "material_in_bends_pct": round(100.0 * (1 - w.sum() / self.nc), 3),
            "backend": f"warp {wp.__version__} on {self.dev}",
            "params": asdict(self.p),
        }

    def run(self, folds=None, all_stages: bool = False) -> dict:
        self.record = False
        orig = self.on_board_placed

        def placed():
            orig()
            self.record = all_stages
        self.on_board_placed = placed
        plan_run(self, folds)
        self.record = False
        end = self.state()
        if self.p.model == "settle":
            from cloth_settle import settle_state   # Newton VBD physics on the final packet only
            label = end.get("label")
            end = settle_state(end, self.shape, self.board_shape, self.p, press_kpa=self.p.press_kpa,
                               device=str(self.dev))
            end["label"] = label
            # check (not fix) the settled geometry, so all three models report collisions the same way
            _, _, _, col = self._collide(end["pos"], end["board_pos"], self._new_box(), fix=False)
            end["collision"] = dict(col, fixed=False, note="checked after the physics settle")
            end["overlap_pts"] = self._overlap_pts
            if all_stages and self.snaps:
                self.snaps[-1] = dict(end, label=(self.snaps[-1].get("label", "") + "  + cloth settle"))
        out = {"shape": self.shape, "board_shape": self.board_shape, "start": self.start, "end": end,
               "result": self.result(end)}
        if all_stages:
            out["stages"] = [self.start] + self.snaps
        return out


def parse_folds(spec: str | None):
    """'x>1240,x<1040,y>1430' -> [(0, 1240.0, '>'), ...]. Line positions in mm, sheet coordinates.
    '>' flips the part beyond the line, '<' the part before it."""
    if not spec:
        return None
    out = []
    for tok in spec.replace(" ", "").split(","):
        if len(tok) < 3 or tok[0] not in "xy" or tok[1] not in "<>":
            raise ValueError(f"bad fold '{tok}', expected e.g. x>1240 or y<1100")
        out.append(("xy".index(tok[0]), float(tok[2:]), tok[1]))
    return out


def simulate_states(params: Params, device: str | None = None, folds=None, all_stages: bool = False) -> dict:
    """START/END 3D states + bbox result. folds: None (auto plan) or parse_folds(...) list.
    all_stages=True adds "stages": [start, after fold 1, ..., after last fold], each a static state
    with "pos" (cloth grid), "board_pos" (board grid), "bbox_extents_mm" [x0, x1, y0, y1, h], "label"."""
    wp.init()
    return WarpFold(params, device).run(folds, all_stages)


def compute_bbox(**kw) -> dict:
    return simulate_states(Params(**kw))["result"]


def load_params_json(path: str) -> dict:
    names = {f.name for f in fields(Params)}
    d = json.load(open(path))
    kw = {(k_[:-3] if k_.endswith("_mm") else k_): v for k_, v in d.items()}
    return {k_: v for k_, v in kw.items() if k_ in names}


def compare_models(p: Params, device=None, folds=None, as_json: bool = False) -> list[dict]:
    """Same inputs through all three models: 1 CAD fold, 2 cloth-like, 3 Newton VBD cloth settle."""
    import time
    from dataclasses import replace
    rows = []
    for m in ("cad", "cloth", "settle"):
        t0 = time.perf_counter()
        try:
            r = simulate_states(replace(p, model=m), device, folds)["result"]
            row = {"model": m, "label": r["model_label"], "bbox_mm": r["bbox_mm"], "collision": r["collision"],
                   "settle": r.get("settle"), "seconds": round(time.perf_counter() - t0, 1)}
        except Exception as ex:   # e.g. physics settle unavailable: still show the others
            row = {"model": m, "label": MODEL_LABELS[m], "error": f"{type(ex).__name__}: {ex}",
                   "seconds": round(time.perf_counter() - t0, 1)}
        rows.append(row)
    if as_json:
        print(json.dumps(rows, indent=2))
        return rows
    print(f"\nsheet {p.sheet_w:g} x {p.sheet_l:g}, board {p.board_w:g} x {p.board_l:g} x {p.board_t:g}, "
          f"cloth {p.cloth_t:g} mm, press {p.press_kpa:g} kPa (models 2-3)")
    print(f"{'model':<44}{'bbox x * y * h (mm)':<26}{'overlaps > tol (max mm)':<26}time")
    names = {"cad": "1 CAD fold (exact, no physics)", "cloth": "2 Cloth-like (collision fix + squash)",
             "settle": "3 Cloth settle (Newton VBD physics)"}
    for row in rows:
        if "error" in row:
            print(f"{names[row['model']]:<44}not available: {row['error']}")
            continue
        b, c = row["bbox_mm"], row["collision"] or {}
        ov = f"{c.get('overlaps_after', '-')} ({c.get('max_overlap_after_mm', 0):.2f})"
        print(f"{names[row['model']]:<44}{b['x']:.1f} x {b['y']:.1f} x {b['h']:.1f}{'':<6}{ov:<26}{row['seconds']} s")
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description="Warp CAD-style fold: final bbox in mm.")
    ap.add_argument("--params-json", help="JSON of Params fields (optional _mm suffix); CLI flags override")
    for f in fields(Params):
        ap.add_argument("--" + f.name.replace("_", "-"), type=type(f.default), default=None)
    ap.add_argument("--folds", help="explicit folds after board placement, e.g. 'x>690,x<450,y<1100' (mm)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--compare", action="store_true", help="run all three models on the same inputs, side by side")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = vars(ap.parse_args(argv))
    kw = load_params_json(a.pop("params_json")) if a.get("params_json") else {}
    dev, as_json, verbose, compare = a.pop("device"), a.pop("json"), a.pop("verbose"), a.pop("compare")
    folds = parse_folds(a.pop("folds"))
    kw.update({k_: v for k_, v in a.items() if v is not None})
    if compare:
        compare_models(Params(**kw), dev, folds, as_json)
        return
    r = simulate_states(Params(**kw), dev, folds)["result"]
    if as_json:
        print(json.dumps(r, indent=2))
        return
    b = r["bbox_mm"]
    print(f"Folded bbox: {b['x']:.1f} x {b['y']:.1f} x {b['h']:.1f} mm  (x * y * height)  [{r['backend']}]")
    if verbose:
        print(f"layers over board {r['layers_over_board_min_max']}, max layers {r['max_flat_layers']}, "
              f"in bends {r['material_in_bends_pct']}%")
        for i, f in enumerate(r["folds"], 1):
            print(f"  fold {i}: {f['axis']} {f['flip']} {f['line_mm']:g} mm  hinge {f['hinge_h_mm']} mm"
                  + (f"  board {f['board']}" if "board" in f else ""))


if __name__ == "__main__":
    main()

