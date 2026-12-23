#!/usr/bin/env python3
"""
view_fold.py - 3D view of the fold states, computed with Warp (fold_warp.py) and shown with
Newton's own OpenGL viewer (newton.viewer.ViewerGL). No browser or JS, and no animation.

A dropdown in the side panel picks one static state: Start, then the state after fold 1, 2, ... N.
Side-panel inputs change the starting sizes (sheet preset / width / length, cloth and board size) and
"Recompute fold" reruns the Warp fold live.
The last fold is the final packet. Each state shows its own bounding box (orange) and its size.
Geometry is at true scale by default (--zscale 1). The model works in mm; the viewer shows metres.

    python foldbbox/view_fold.py --params-json ../video_estimates.json
    python foldbbox/view_fold.py ... --stage 3 --screenshot out.png      # headless PNG of one state
    python foldbbox/view_fold.py ... --usd fold.usda                     # start + end, exact geometry
    python foldbbox/view_fold.py ... --base-stage 0 --custom-lines "450,1100,690,1440,L"   # drawn-line folds

"Custom fold (draw a line)" panel: drag a line on the top view (any angle), pick the side, "Fold along line".
The fold engine for these is fold_line.py (Warp); the line is stored as numbers (mm) and replayed exactly.
"""
from __future__ import annotations

import argparse
import math
import os
import sys
from dataclasses import fields, replace

import numpy as np
import warp as wp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fold_bbox import Params  # noqa: E402
from fold_warp import MODEL_LABELS, load_params_json, parse_folds, simulate_states  # noqa: E402
from fold_line import (custom_fold_states, flip_side_counts, format_lines, line_frame,  # noqa: E402
                       parse_lines)

MM = 1e-3
CLOTH, BOARD, BOX = (0.82, 0.85, 0.92), (0.10, 0.45, 0.95), (1.0, 0.45, 0.1)  # board: vivid blue
OVERLAP = (0.95, 0.1, 0.1)   # red markers: points where layers still overlap
MODELS = [("cad", "1  CAD fold (exact, no physics)"), ("cloth", "2  Cloth-like (collision fix + squash)"),
          ("settle", "3  Cloth settle (Newton VBD physics)")]


def grid_indices(nx: int, ny: int) -> np.ndarray:
    i, j = np.meshgrid(np.arange(nx - 1), np.arange(ny - 1), indexing="ij")
    a = (i * ny + j).ravel()
    b, c, d = a + ny, a + 1, a + ny + 1
    return np.stack([a, b, d, a, d, c], axis=1).astype(np.int32).ravel()


def vertex_normals(P: np.ndarray, idx: np.ndarray) -> np.ndarray:
    t = idx.reshape(-1, 3)
    fn = np.cross(P[t[:, 1]] - P[t[:, 0]], P[t[:, 2]] - P[t[:, 0]])
    N = np.zeros_like(P, dtype=np.float64)
    for c in range(3):
        for k in range(3):
            N[:, c] += np.bincount(t[:, k], weights=fn[:, c], minlength=len(P))
    n = np.linalg.norm(N, axis=1, keepdims=True)
    return (N / np.where(n > 0, n, 1)).astype(np.float32)


def box_mesh(x0, x1, y0, y1, z0, z1):
    v = np.array([[x, y, z] for z in (z0, z1) for y in (y0, y1) for x in (x0, x1)], np.float32)
    f = [0, 2, 1, 1, 2, 3, 4, 5, 6, 5, 7, 6, 0, 1, 4, 1, 5, 4, 2, 6, 3, 3, 6, 7, 0, 4, 2, 2, 4, 6, 1, 3, 5, 3, 7, 5]
    return v, np.array(f, np.int32)


def box_edges(x0, x1, y0, y1, z0, z1):
    c = np.array([[x, y, z] for z in (z0, z1) for y in (y0, y1) for x in (x0, x1)], np.float32)
    e = [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)]
    return c[[a for a, _ in e]], c[[b for _, b in e]]


class Stage:
    """One static state, uploaded to the GPU once (metres)."""

    def __init__(self, st: dict, idx_np: np.ndarray, idx_wp, board_t: float, zscale: float):
        self.st, self.zscale = st, zscale    # raw state (mm): base for custom folds + the top-view canvas
        self._top = None
        self.label = st.get("label", "")
        P = st["pos"].astype(np.float64).copy()
        P[:, 2] *= zscale
        P = (P * MM).astype(np.float32)
        self.cloth = wp.array(P, dtype=wp.vec3)
        self.cloth_n = wp.array(vertex_normals(P, idx_np), dtype=wp.vec3)
        self.idx = idx_wp
        # board: its own folded grid, drawn as top + bottom surfaces (thickness board_t)
        bx, by = st["board_shape"]
        B = st["board_pos"].astype(np.float64).copy()
        bi = grid_indices(bx, by)
        top, bot = B.copy(), B.copy()
        top[:, 2] += board_t / 2
        bot[:, 2] -= board_t / 2
        V = np.concatenate([top, bot])
        V[:, 2] *= zscale
        V = (V * MM).astype(np.float32)
        F = np.concatenate([bi, bi + len(B)]).astype(np.int32)
        self.board, self.board_i = wp.array(V, dtype=wp.vec3), wp.array(F, dtype=wp.int32)
        self.board_n = wp.array(vertex_normals(V, F), dtype=wp.vec3)
        x0, x1, y0, y1, h = st["bbox_extents_mm"]
        self.bbox_mm = (x1 - x0, y1 - y0, h)
        a, e = box_edges(x0, x1, y0, y1, 0.0, h * zscale)
        self.box_a = wp.array((a * MM).astype(np.float32), dtype=wp.vec3)
        self.box_b = wp.array((e * MM).astype(np.float32), dtype=wp.vec3)
        self.center = np.array([(x0 + x1) / 2, (y0 + y1) / 2, h * zscale / 2]) * MM
        self.size = max(x1 - x0, y1 - y0) * MM
        self.collision = st.get("collision") or {}
        self.settle = st.get("settle_info")
        O = st.get("overlap_pts")
        O = np.zeros((0, 3), np.float32) if O is None else O.astype(np.float64).copy()
        O[:, 2] *= zscale
        self.n_overlap = len(O)
        self.overlaps = wp.array((O * MM).astype(np.float32) if len(O) else np.zeros((1, 3), np.float32),
                                 dtype=wp.vec3)
        self.overlap_c = wp.array(np.tile(np.array(OVERLAP, np.float32), (max(1, len(O)), 1)), dtype=wp.vec3)

    def draw(self, viewer, look: dict | None = None):
        look = look or {}
        op = float(look.get("cloth_opacity", 1.0))
        viewer.log_mesh("cloth", self.cloth, self.idx, normals=self.cloth_n, backface_culling=False, color=CLOTH,
                        hidden=not look.get("show_cloth", True), opacity=op)
        viewer.log_mesh("board", self.board, self.board_i, normals=self.board_n, backface_culling=False,
                        color=tuple(look.get("board_color", BOARD)))
        viewer.log_lines("bbox", self.box_a, self.box_b, BOX)
        viewer.log_points("overlaps", self.overlaps, 0.0005, self.overlap_c,
                          hidden=not (look.get("show_overlaps", False) and self.n_overlap))

    def top_view(self, res: float):
        """Coarse top-down picture for the drawing canvas (display only, never used by the fold):
        rects [x0, x1, y0, y1, shade 0..1] in mm, shade = stack height; board rects drawn on top."""
        if self._top is None:
            x0, x1, y0, y1, h = self.st["bbox_extents_mm"]
            c = max(max(x1 - x0, y1 - y0) / 140.0, 1.5 * res)

            def runs(P, val):
                if P is None or not len(P):
                    return []
                i = np.floor((P[:, 0] - x0) / c).astype(int)
                j = np.floor((P[:, 1] - y0) / c).astype(int)
                G = np.full((i.max() + 1, j.max() + 1), -1.0)
                np.maximum.at(G, (i, j), val(P))
                out = []
                for a_ in range(G.shape[0]):
                    col, b_ = G[a_], 0
                    while b_ < len(col):
                        if col[b_] < 0:
                            b_ += 1
                            continue
                        e_ = b_
                        while e_ + 1 < len(col) and col[e_ + 1] >= 0 and abs(col[e_ + 1] - col[b_]) < 1e-6:
                            e_ += 1
                        out.append((x0 + a_ * c, x0 + (a_ + 1) * c, y0 + b_ * c, y0 + (e_ + 1) * c, float(col[b_])))
                        b_ = e_ + 1
                return out
            hmax = max(h, 1e-6)
            cloth = runs(self.st["pos"], lambda P: np.round(np.clip(P[:, 2] / hmax, 0, 1) * 5) / 5)
            board = runs(self.st.get("board_pos"), lambda P: np.ones(len(P)))
            self._top = (cloth, board)
        return self._top

    def collision_text(self) -> str:
        c = self.collision
        if not c:
            return "collision check: -"
        if c.get("fixed"):
            return (f"collisions: {c['overlaps_before']} -> {c['overlaps_after']} pts > {c['tolerance_mm']:g} mm "
                    f"(max {c['max_overlap_before_mm']:.2f} -> {c['max_overlap_after_mm']:.2f} mm)")
        return (f"collisions: {c['overlaps_before']} pts > {c['tolerance_mm']:g} mm, max {c['max_overlap_before_mm']:.2f} mm"
                f"  (checked, not fixed)")


def frame_camera(viewer, stage: Stage, view: str = "iso"):
    """iso: from the front, above. side: close-up of the +x side face. end: close-up of the -y end face."""
    c, ext = stage.center, stage.size
    if view == "side":
        pos = wp.vec3(float(c[0] + 0.9 * ext), float(c[1] - 0.25 * ext), float(c[2] + 0.15 * ext))
    elif view == "end":
        pos = wp.vec3(float(c[0] + 0.25 * ext), float(c[1] - 0.9 * ext), float(c[2] + 0.15 * ext))
    else:
        pos = wp.vec3(float(c[0]), float(c[1] - 1.2 * ext), float(c[2] + 0.8 * ext))
    viewer.set_camera(pos)
    viewer.camera.look_at(wp.vec3(*map(float, c)))
    viewer.camera.sync_pivot_to_view()


SHEET_PRESETS = [
    ("Single  60 x 90 in (1520 x 2280)", (1520.0, 2280.0)),
    ("Double  90 x 100 in (2280 x 2540)", (2280.0, 2540.0)),
    ("Queen   90 x 105 in (2290 x 2670)", (2290.0, 2670.0)),
    ("King   108 x 108 in (2740 x 2740)", (2740.0, 2740.0)),
]
INPUTS = [("sheet_w", "sheet width  (x, side folds)"), ("sheet_l", "sheet length (y, end folds)"),
          ("cloth_t", "cloth thickness"), ("board_w", "board width"), ("board_l", "board length"),
          ("board_t", "board thickness")]
CLOTH_INPUTS = [("press_kpa", "press (kPa)"), ("loft_free", "loose / pressed thickness")]   # models 2 and 3


def build(p: Params, folds, zscale: float):
    """Warp fold -> static stages ready to draw."""
    S = simulate_states(p, folds=folds, all_stages=True)
    nx, ny = S["shape"]
    idx_np = grid_indices(nx, ny)
    idx_wp = wp.array(idx_np, dtype=wp.int32)
    stages = [Stage(st, idx_np, idx_wp, p.board_t, zscale) for st in S["stages"]]
    labels = [s_.label for s_ in stages]
    labels[-1] += "  = final"
    return S, stages, labels


def report(p: Params, S: dict):
    r = S["result"]
    b = r["bbox_mm"]
    print(f"[{r['model_label']}]\n[sheet {p.sheet_w:g} x {p.sheet_l:g}, board {p.board_w:g} x {p.board_l:g} x "
          f"{p.board_t:g}, cloth {p.cloth_t:g}] Folded bbox: {b['x']:.1f} x {b['y']:.1f} x {b['h']:.1f} mm  "
          f"(x * y * height), folds {r['n_folds']}  [{r['backend']}]", flush=True)


def build_custom(S: dict, p: Params, base: int, lines: list, zscale: float):
    """Custom drawn-line folds (fold_line.py) from grid stage `base` -> static stages ready to draw."""
    sts, _ = custom_fold_states(S["stages"][base], S["shape"], p, lines)
    nx, ny = S["shape"]
    idx_np = grid_indices(nx, ny)
    idx_wp = wp.array(idx_np, dtype=wp.int32)
    return [Stage(st, idx_np, idx_wp, p.board_t, zscale) for st in sts]


FOLD_LINE = (1.0, 0.1, 0.85)   # magenta: the drawn fold line in 3D


def _clip_line_to_rect(a, u, r):
    """Infinite line a + t*u clipped to the rect r = (x0, x1, y0, y1): two end points, or None."""
    t0, t1 = -1e12, 1e12
    for k, (lo, hi) in enumerate(((r[0], r[1]), (r[2], r[3]))):
        if abs(u[k]) < 1e-12:
            if not lo <= a[k] <= hi:
                return None
            continue
        ta, tb = (lo - a[k]) / u[k], (hi - a[k]) / u[k]
        t0, t1 = max(t0, min(ta, tb)), min(t1, max(ta, tb))
    if t0 > t1:
        return None
    return a + t0 * u, a + t1 * u


def _clip_halfplane(poly, a, n):
    """Polygon (list of 2D points) clipped to {q : (q - a) . n >= 0} (Sutherland-Hodgman)."""
    out = []
    for i, q in enumerate(poly):
        r = poly[(i + 1) % len(poly)]
        dq, dr = float((q - a) @ n), float((r - a) @ n)
        if dq >= 0:
            out.append(q)
        if (dq >= 0) != (dr >= 0):
            out.append(q + (r - q) * (dq / (dq - dr)))
    return out


class CustomFoldUI:
    """'Custom fold (draw a line)' section of the side panel.
    Drag on the top-view canvas to draw the fold line (or type the two points in mm), pick the side to flip,
    then 'Fold along line'. The fold starts from the stage selected in the Fold-state dropdown: a stage of the
    automatic plan starts a new custom chain from it, a custom stage continues that chain (later ones dropped).
    Every custom fold is kept as numbers (two points in mm + side) and replayed exactly on recompute."""

    def __init__(self, res: float, lines=None, base=None):
        self.lines = list(lines or [])           # committed custom folds, in order
        self.base = base                         # grid stage index they start from (None = no custom folds)
        self.draft = None                        # {"a": [x, y], "b": [x, y], "flip": "L"|"R"} being drawn
        self.drag_start = None
        self.snap_grid, self.snap_angle = True, False
        self.res = res
        self.job = None                          # deferred heavy work for the main loop: ("fold", stage_i) ...
        self.msg = ""
        self.line_dirty = True

    # -- canvas helpers
    def _snap(self, q):
        if self.snap_grid:
            return [round(q[0] / self.res) * self.res, round(q[1] / self.res) * self.res]
        return [round(q[0], 1), round(q[1], 1)]

    def _angle_snap(self, a, b):
        v = np.subtract(b, a)
        L = float(np.hypot(*v))
        if L < 1e-9:
            return b
        ang = round(math.atan2(v[1], v[0]) / math.radians(15)) * math.radians(15)
        return [round(a[0] + L * math.cos(ang), 1), round(a[1] + L * math.sin(ang), 1)]

    def _default_side(self, stage):
        P = stage.st["pos"][:, :2]
        if stage.st.get("board_pos") is not None:
            P = np.concatenate([P, stage.st["board_pos"][:, :2]])
        nl, nr = flip_side_counts(P, dict(self.draft, flip="L"))
        if nl == 0 or nr == 0:
            self.msg = "the line does not cross the material"
        else:
            self.msg = ""
        self.draft["flip"] = "L" if (nl <= nr and nl > 0) or nr == 0 else "R"

    def draw_3d_line(self, viewer, stage):
        """Fold line in the 3D view: across the selected state's bbox, just above its top."""
        self.line_dirty = False
        if not self.draft or np.hypot(*np.subtract(self.draft["b"], self.draft["a"])) < 1e-6:
            viewer.log_lines("fold_line", None, None, FOLD_LINE, hidden=True)
            return
        x0, x1, y0, y1, h = stage.st["bbox_extents_mm"]
        m = 0.1 * max(x1 - x0, y1 - y0)
        a, u, _, _ = line_frame(self.draft)
        seg = _clip_line_to_rect(a, u, (x0 - m, x1 + m, y0 - m, y1 + m))
        if seg is None:
            viewer.log_lines("fold_line", None, None, FOLD_LINE, hidden=True)
            return
        z = (h + 2.0) * stage.zscale
        s_ = np.array([[seg[0][0], seg[0][1], z]], np.float32) * MM
        e_ = np.array([[seg[1][0], seg[1][1], z]], np.float32) * MM
        viewer.log_lines("fold_line", wp.array(s_, dtype=wp.vec3), wp.array(e_, dtype=wp.vec3), FOLD_LINE)

    def ui(self, imgui, stage, stage_i: int, n_grid: int):
        if not imgui.collapsing_header("Custom fold (draw a line)", imgui.TreeNodeFlags_.default_open):
            return
        imgui.text_wrapped("Drag on the top view to draw the fold line (y up). Hold Shift to snap the angle to 15 deg. "
                           f"Folds start from the selected state: {stage.label}")
        # --- canvas
        avail = imgui.get_content_region_avail().x
        W = max(200.0, avail - 4)
        x0, x1, y0, y1, _ = stage.st["bbox_extents_mm"]
        mg = max(0.15 * max(x1 - x0, y1 - y0), 30.0)
        vx0, vx1, vy0, vy1 = x0 - mg, x1 + mg, y0 - mg, y1 + mg
        Hc = float(np.clip(W * (vy1 - vy0) / (vx1 - vx0), 180.0, 1.1 * W))
        k = min(W / (vx1 - vx0), Hc / (vy1 - vy0))
        o = imgui.get_cursor_screen_pos()
        cx = o.x + 0.5 * (W - k * (vx1 - vx0))
        cy = o.y + 0.5 * (Hc + k * (vy1 - vy0))

        def scr(q):
            return imgui.ImVec2(float(cx + (q[0] - vx0) * k), float(cy - (q[1] - vy0) * k))

        def world(mx, my):
            return [vx0 + (mx - cx) / k, vy0 + (cy - my) / k]

        col = imgui.color_convert_float4_to_u32
        dl = imgui.get_window_draw_list()
        imgui.invisible_button("##foldcanvas", imgui.ImVec2(W, Hc))
        hovered = imgui.is_item_hovered()
        mp = imgui.get_io().mouse_pos
        if imgui.is_item_activated():
            self.drag_start = self._snap(world(mp.x, mp.y))
        if imgui.is_item_active() and self.drag_start is not None:
            b = self._snap(world(mp.x, mp.y))
            if self.snap_angle or imgui.get_io().key_shift:
                b = self._angle_snap(self.drag_start, b)
            if np.hypot(*np.subtract(b, self.drag_start)) >= self.res:
                keep = self.draft["flip"] if self.draft else "L"
                self.draft = {"a": list(self.drag_start), "b": list(b), "flip": keep}
                self.line_dirty = True
        if imgui.is_item_deactivated() and self.drag_start is not None:
            self.drag_start = None
            if self.draft:
                self._default_side(stage)
                self.line_dirty = True
        dl.add_rect_filled(o, imgui.ImVec2(o.x + W, o.y + Hc), col(imgui.ImVec4(0.11, 0.12, 0.14, 1.0)))
        dl.push_clip_rect(o, imgui.ImVec2(o.x + W, o.y + Hc), True)
        cloth, board = stage.top_view(self.res)
        for (a0, a1, b0, b1, sh) in cloth:
            g = 0.92 - 0.55 * sh
            dl.add_rect_filled(scr((a0, b1)), scr((a1, b0)), col(imgui.ImVec4(g, g, g + 0.04, 1.0)))
        for (a0, a1, b0, b1, _) in board:
            dl.add_rect_filled(scr((a0, b1)), scr((a1, b0)), col(imgui.ImVec4(0.10, 0.45, 0.95, 0.35)))
        dl.add_rect(scr((x0, y1)), scr((x1, y0)), col(imgui.ImVec4(1.0, 0.45, 0.1, 1.0)), 0.0, 1.5)
        if self.draft and np.hypot(*np.subtract(self.draft["b"], self.draft["a"])) > 1e-6:
            a, u, n, _ = line_frame(self.draft)
            corners = [np.array(c_) for c_ in ((vx0, vy0), (vx1, vy0), (vx1, vy1), (vx0, vy1))]
            poly = _clip_halfplane(corners, a, n)
            if len(poly) >= 3:
                dl.add_convex_poly_filled([scr(q) for q in poly], col(imgui.ImVec4(1.0, 0.1, 0.85, 0.16)))
            seg = _clip_line_to_rect(a, u, (vx0, vx1, vy0, vy1))
            if seg is not None:
                dl.add_line(scr(seg[0]), scr(seg[1]), col(imgui.ImVec4(1.0, 0.1, 0.85, 0.55)), 1.0)
            dl.add_line(scr(self.draft["a"]), scr(self.draft["b"]), col(imgui.ImVec4(1.0, 0.1, 0.85, 1.0)), 2.5)
            for q in (self.draft["a"], self.draft["b"]):
                dl.add_circle_filled(scr(q), 4.0, col(imgui.ImVec4(1.0, 0.1, 0.85, 1.0)))
            # arrow: flipped side -> where it lands
            mid = 0.5 * (np.array(self.draft["a"]) + np.array(self.draft["b"]))
            L = 0.12 * max(vx1 - vx0, vy1 - vy0)
            p0, p1 = mid + n * L, mid - n * L
            white = col(imgui.ImVec4(1.0, 1.0, 1.0, 0.95))
            dl.add_line(scr(p0), scr(p1), white, 2.0)
            hd = 0.25 * L
            for sgn in (1, -1):
                dl.add_line(scr(p1), scr(p1 + n * hd + u * hd * 0.6 * sgn), white, 2.0)
        dl.pop_clip_rect()
        if hovered:
            q = world(mp.x, mp.y)
            imgui.set_tooltip(f"x {q[0]:.0f}  y {q[1]:.0f} mm")
        # --- numbers (the fold uses exactly these)
        _, self.snap_grid = imgui.checkbox(f"snap to {self.res:g} mm", self.snap_grid)
        imgui.same_line()
        _, self.snap_angle = imgui.checkbox("snap angle 15 deg", self.snap_angle)
        d = self.draft or {"a": [0.0, 0.0], "b": [0.0, 0.0], "flip": "L"}
        c1, A = imgui.input_float2("point A (mm)", list(map(float, d["a"])), "%.1f")
        c2, B = imgui.input_float2("point B (mm)", list(map(float, d["b"])), "%.1f")
        if c1 or c2:
            self.draft = {"a": [float(A[0]), float(A[1])], "b": [float(B[0]), float(B[1])], "flip": d["flip"]}
            self.line_dirty = True
        if self.draft:
            v = np.subtract(self.draft["b"], self.draft["a"])
            if np.hypot(*v) > 1e-6:
                imgui.text(f"angle {math.degrees(math.atan2(v[1], v[0])):.1f} deg, flip side:")
                imgui.same_line()
                if imgui.radio_button("left of A->B", self.draft["flip"] == "L"):
                    self.draft["flip"], self.line_dirty = "L", True
                imgui.same_line()
                if imgui.radio_button("right", self.draft["flip"] == "R"):
                    self.draft["flip"], self.line_dirty = "R", True
        ok = bool(self.draft) and np.hypot(*np.subtract(self.draft["b"], self.draft["a"])) > 1e-6
        imgui.begin_disabled(not ok)
        if imgui.button("Fold along line"):
            self.job = ("fold", stage_i)
            self.msg = "folding..."
        imgui.end_disabled()
        imgui.same_line()
        imgui.begin_disabled(not self.lines)
        if imgui.button("Undo custom fold"):
            self.job = ("undo", None)
        imgui.same_line()
        if imgui.button("Clear custom folds"):
            self.job = ("clear", None)
        imgui.end_disabled()
        if self.lines:
            imgui.text_wrapped(f"custom folds from stage {self.base}: {format_lines(self.lines)}")
        if self.msg:
            imgui.text_wrapped(self.msg)


def widen_side_panel(px: int):
    """Newton's side panel is 300 px wide (too narrow for the numbers). Its width is a module constant, used only
    the first time the window appears; after that ImGui restores the saved size from imgui.ini. So set the
    constant and drop the saved size of that one window from imgui.ini (the rest of the file is kept)."""
    try:
        import newton
        from newton._src.viewer import viewer_gui
        viewer_gui._SIDEBAR_WIDTH_PX = float(px)
        ini = os.path.join(os.getcwd(), "imgui.ini")
        if os.path.exists(ini):
            title = f"[Window][Newton Viewer v{newton.__version__}]"
            out, skip = [], False
            for line in open(ini, encoding="utf-8").read().splitlines():
                if line.startswith("["):
                    skip = line.strip() == title
                if not skip:
                    out.append(line)
            open(ini, "w", encoding="utf-8").write("\n".join(out) + "\n")
    except Exception as ex:   # cosmetic only: never stop the viewer over this
        print(f"(could not widen the side panel: {ex})")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Warp fold -> Newton ViewerGL: fold-stage dropdown + editable sizes.")
    ap.add_argument("--params-json")
    for f in fields(Params):
        ap.add_argument("--" + f.name.replace("_", "-"), type=type(f.default), default=None)
    ap.add_argument("--folds", help="explicit folds after board placement, e.g. 'x>690,x<450,y<1100' (mm); default: auto")
    ap.add_argument("--stage", type=int, default=-1, help="initial stage: 0 = start, n = after fold n, -1 = final")
    ap.add_argument("--base-stage", type=int, default=None,
                    help="custom drawn-line folds start from this stage of the plan (0 = start, -1 = final)")
    ap.add_argument("--custom-lines", help="custom folds 'x1,y1,x2,y2,L|R; ...' (mm), see fold_line.py")
    ap.add_argument("--zscale", type=float, default=1.0, help="vertical exaggeration for viewing only (1 = true scale)")
    ap.add_argument("--screenshot", help="render the --stage headless to this PNG and exit")
    ap.add_argument("--usd", help="also write start + end (true scale) to this .usd/.usda file")
    ap.add_argument("--view", choices=["iso", "side", "end"], default="iso", help="initial camera")
    ap.add_argument("--panel-width", type=int, default=520, help="left panel width in px (drag its corner to resize)")
    ap.add_argument("--width", type=int, default=1600)
    ap.add_argument("--height", type=int, default=900)
    a = vars(ap.parse_args(argv))
    kw = load_params_json(a["params_json"]) if a["params_json"] else {}
    kw.update({f.name: a[f.name] for f in fields(Params) if a[f.name] is not None})
    p = Params(**kw)
    folds = parse_folds(a["folds"])

    S, stages, labels = build(p, folds, a["zscale"])
    report(p, S)
    n_grid = len(stages)
    c_lines = parse_lines(a["custom_lines"])
    c_base = None
    if c_lines:
        c_base = (a["base_stage"] if a["base_stage"] is not None else 0) % n_grid
        cst = build_custom(S, p, c_base, c_lines, a["zscale"])
        stages, labels = stages + cst, labels + [c_.label for c_ in cst]
        x_, y_, h_ = cst[-1].bbox_mm
        print(f"[custom folds from stage {c_base}: {format_lines(c_lines)}] bbox: {x_:.1f} x {y_:.1f} x {h_:.1f} mm",
              flush=True)
    cf = CustomFoldUI(p.res, c_lines, c_base)

    if a["usd"]:
        import newton.viewer as nv
        nx, ny = S["shape"]
        idx_np = grid_indices(nx, ny)
        idx_wp = wp.array(idx_np, dtype=wp.int32)
        u = nv.ViewerUSD(a["usd"], up_axis="Z", num_frames=1)
        u.begin_frame(0.0)
        for name, st in (("start", S["start"]), ("end", S["end"])):
            s_ = Stage(st, idx_np, idx_wp, p.board_t, 1.0)
            u.log_mesh(f"cloth_{name}", s_.cloth, s_.idx, normals=s_.cloth_n, backface_culling=False, color=CLOTH)
            u.log_mesh(f"board_{name}", s_.board, s_.board_i, normals=s_.board_n, color=BOARD)
        if len(stages) > n_grid:   # custom drawn-line folds: their end state too
            s_ = Stage(stages[-1].st, idx_np, idx_wp, p.board_t, 1.0)
            u.log_mesh("cloth_custom_end", s_.cloth, s_.idx, normals=s_.cloth_n, backface_culling=False, color=CLOTH)
            u.log_mesh("board_custom_end", s_.board, s_.board_i, normals=s_.board_n, color=BOARD)
        u.end_frame()
        u.close()
        print("wrote", os.path.abspath(a["usd"]))

    import newton.viewer as nv
    widen_side_panel(a["panel_width"])
    headless = bool(a["screenshot"])
    viewer = nv.ViewerGL(width=a["width"], height=a["height"], headless=headless)
    st_ = {"p": p, "S": S, "stages": stages, "labels": labels, "i": a["stage"] % len(stages), "n_grid": n_grid,
           "draw": None, "recompute": False, "status": "", "preset": -1,
           "edit": {k_: float(getattr(p, k_)) for k_, _ in INPUTS + CLOTH_INPUTS},
           "model": [m for m, _ in MODELS].index(p.model) if p.model in dict(MODELS) else 0,
           "look": {"board_color": list(BOARD), "cloth_opacity": 1.0, "show_cloth": True, "show_overlaps": False}}
    preset_names = [n for n, _ in SHEET_PRESETS]

    def ui(imgui):
        imgui.text("Model")
        changed, m = imgui.combo("##model", st_["model"], [lbl for _, lbl in MODELS])
        if changed and m != st_["model"]:
            st_["model"] = m
            st_["recompute"] = True
            st_["status"] = "computing..." + ("  (physics settle: up to ~1 min)" if MODELS[m][0] == "settle" else "")
        imgui.text_wrapped(st_["S"]["result"]["model_label"])
        imgui.separator()
        imgui.text("Fold state")
        changed, i = imgui.combo("##stage", st_["i"], st_["labels"])
        if changed and i != st_["i"]:
            st_["i"], st_["draw"] = i, i
        x, y, h = st_["stages"][st_["i"]].bbox_mm
        b = st_["S"]["result"]["bbox_mm"]
        imgui.text(f"bbox (this state): {x:.1f} x {y:.1f} x {h:.1f} mm")
        imgui.text(f"bbox (final):      {b['x']:.1f} x {b['y']:.1f} x {b['h']:.1f} mm")
        if len(st_["stages"]) > st_["n_grid"]:
            cx_, cy_, ch_ = st_["stages"][-1].bbox_mm
            imgui.text(f"bbox (custom end): {cx_:.1f} x {cy_:.1f} x {ch_:.1f} mm")
        cur = st_["stages"][st_["i"]]
        imgui.text_wrapped(cur.collision_text() + ("   (tick show overlaps to see them as red dots)" if cur.n_overlap else ""))
        if cur.settle:
            si = cur.settle
            imgui.text_wrapped(f"settle: {si.get('solver', '')}, {si.get('steps', '?')} steps, "
                               f"{si.get('seconds', 0):.1f} s, max move {si.get('max_disp_mm', 0):.2f} mm"
                               + (f", height without the top 0.1 % of points {si['h_p999_mm']:.1f} mm"
                                  if si.get("h_p999_mm") is not None else ""))
            if si.get("notes"):
                imgui.text_wrapped(f"  {si['notes']}")
        for v_ in ("iso", "side", "end"):
            if imgui.button(f"view {v_}"):
                frame_camera(viewer, st_["stages"][st_["i"]], v_)
            imgui.same_line()
        imgui.new_line()
        imgui.separator()
        cf.ui(imgui, st_["stages"][st_["i"]], st_["i"], st_["n_grid"])
        imgui.separator()
        imgui.text("Display")
        lk = st_["look"]
        c1, col = imgui.color_edit3("board colour", lk["board_color"])
        c2, op = imgui.slider_float("cloth opacity", lk["cloth_opacity"], 0.05, 1.0, "%.2f")
        c3, sc = imgui.checkbox("show cloth", lk["show_cloth"])
        c4, so = imgui.checkbox("show overlaps (red)", lk["show_overlaps"])
        if c1 or c2 or c3 or c4:
            lk.update(board_color=list(col), cloth_opacity=op, show_cloth=sc, show_overlaps=so)
            st_["draw"] = st_["i"]
        imgui.separator()
        imgui.text("Starting sizes (mm)")
        changed, j = imgui.combo("sheet preset", st_["preset"], preset_names)
        if changed:
            st_["preset"] = j
            st_["edit"]["sheet_w"], st_["edit"]["sheet_l"] = SHEET_PRESETS[j][1]
        for key, label in INPUTS:
            changed, v = imgui.input_float(label, st_["edit"][key], 1.0 if key.endswith("_t") else 10.0,
                                           0.1 if key.endswith("_t") else 100.0, "%.2f" if key.endswith("_t") else "%.0f")
            if changed:
                st_["edit"][key] = v
                if key.startswith("sheet"):
                    st_["preset"] = -1
        imgui.text("Squash (models 2 and 3)")
        for key, label in CLOTH_INPUTS:
            changed, v = imgui.input_float(label, st_["edit"][key], 0.1, 1.0, "%.2f")
            if changed:
                st_["edit"][key] = v
        imgui.text(f"layer thickness used: {st_['S']['result']['layer_thickness_mm']:.3f} mm")
        if imgui.button("Recompute fold"):
            st_["recompute"] = True
            st_["status"] = "computing..."
        if st_["status"]:
            imgui.text(st_["status"])
        q = st_["p"]
        imgui.text(f"current: sheet {q.sheet_w:g}x{q.sheet_l:g}, board {q.board_w:g}x{q.board_l:g}x{q.board_t:g}")
        imgui.text(f"cloth {q.cloth_t:g} mm, loft {q.loft:g}, folds {st_['S']['result']['n_folds']}, z x{a['zscale']:g}")

    def recompute():
        e = st_["edit"]
        if min(v for k_, v in e.items() if k_ != "press_kpa") <= 0 or e["press_kpa"] < 0:
            st_["status"] = "all sizes must be > 0 (press >= 0)"
            return
        if e["loft_free"] < 1:
            st_["status"] = "loose / pressed thickness must be >= 1"
            return
        if e["sheet_w"] < e["board_w"] or e["sheet_l"] < e["board_l"]:
            st_["status"] = "sheet must be at least as large as the board"
            return
        q = replace(st_["p"], model=MODELS[st_["model"]][0], **e)
        try:
            S2, stages2, labels2 = build(q, folds, a["zscale"])
        except Exception as ex:  # keep the viewer alive on bad input
            st_["status"] = f"error: {ex}"
            return
        st_.update(p=q, S=S2, stages=stages2, labels=labels2, i=len(stages2) - 1, status="done", n_grid=len(stages2))
        report(q, S2)
        if cf.lines:   # replay the custom folds (stored as numbers) on the new plan
            if cf.base < len(stages2):
                if not set_custom(cf.base, cf.lines):   # e.g. a line no longer crosses the new packet
                    cf.base, cf.lines = None, []
                    cf.msg += "  (custom folds dropped)"
            else:
                cf.base, cf.lines, cf.msg = None, [], "custom folds dropped: their start stage no longer exists"
        st_["stages"][st_["i"]].draw(viewer, st_["look"])
        frame_camera(viewer, st_["stages"][st_["i"]])
        cf.line_dirty = True

    def set_custom(base, lines) -> bool:
        """Rebuild the custom stages; on error keep the old ones and say why."""
        n = st_["n_grid"]
        try:
            cst = build_custom(st_["S"], st_["p"], base, lines, a["zscale"]) if lines else []
        except Exception as ex:   # e.g. the line misses the material: keep the viewer alive
            cf.msg = f"cannot fold: {ex}"
            return False
        st_["stages"] = st_["stages"][:n] + cst
        st_["labels"] = st_["labels"][:n] + [c_.label for c_ in cst]
        cf.base, cf.lines = (base if lines else None), list(lines)
        st_["i"] = len(st_["stages"]) - 1 if cst else (base if base is not None else min(st_["i"], n - 1))
        if cst:
            x_, y_, h_ = cst[-1].bbox_mm
            cf.msg = f"custom fold {len(cst)} done: bbox {x_:.1f} x {y_:.1f} x {h_:.1f} mm"
            print(f"[custom folds from stage {base}: {format_lines(lines)}] bbox: {x_:.1f} x {y_:.1f} x {h_:.1f} mm",
                  flush=True)
        else:
            cf.msg = "custom folds cleared"
        return True

    def custom_job():
        kind, si = cf.job
        cf.job = None
        n = st_["n_grid"]
        if kind == "fold":
            if si < n:
                ok = set_custom(si, [dict(cf.draft)])
            else:
                ok = set_custom(cf.base, cf.lines[: si - n + 1] + [dict(cf.draft)])
        elif kind == "undo":
            b0 = cf.base
            ok = set_custom(b0, cf.lines[:-1])
            if not cf.lines:
                st_["i"] = b0
        else:
            b0 = cf.base
            ok = set_custom(None, [])
            st_["i"] = b0 if b0 is not None else st_["i"]
        if ok:
            st_["stages"][st_["i"]].draw(viewer, st_["look"])
            cf.line_dirty = True

    viewer.register_ui_callback(ui, position="side")
    st_["stages"][st_["i"]].draw(viewer, st_["look"])
    frame_camera(viewer, st_["stages"][st_["i"]], a["view"])

    if headless:
        for _ in range(3):
            viewer.begin_frame(0.0)
            viewer.end_frame()
        from PIL import Image
        Image.fromarray(viewer.get_frame().numpy()).save(a["screenshot"])
        print(f"wrote {os.path.abspath(a['screenshot'])}  [{st_['labels'][st_['i']]}]")
        viewer.close()
        return
    t = 0.0
    while viewer.is_running():
        if st_["recompute"]:          # heavy work outside the UI pass
            st_["recompute"] = False
            recompute()
        elif cf.job is not None:      # custom drawn-line fold / undo / clear
            custom_job()
        elif st_["draw"] is not None:  # static state swap only when the dropdown changes
            st_["stages"][st_["draw"]].draw(viewer, st_["look"])
            st_["draw"] = None
            cf.line_dirty = True
        if cf.line_dirty:
            cf.draw_3d_line(viewer, st_["stages"][st_["i"]])
        viewer.begin_frame(t)
        viewer.end_frame()
        t += 1 / 60
    viewer.close()


if __name__ == "__main__":
    main()
