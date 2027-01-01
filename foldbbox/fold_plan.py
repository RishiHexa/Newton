#!/usr/bin/env python3
"""
fold_plan.py - an editable fold SEQUENCE (plan) and the runner that turns it into sizes.

A plan is plain data (JSON): the sheet, the board and a list of steps, in the order a person does them.
The geometry comes from the existing Warp engines, which are not modified:
  fold_warp.WarpFold  for folds parallel to the sheet's edges
  fold_line.LineFold  from the first angled fold onwards (same fold rules, any angle)

Directions, seen from above: left/right = x (sheet width), front/back = y (sheet length, front = y 0).
A side always names the material that MOVES: "right" = the right-hand part is folded over to the left.

Steps
  {"kind": "board"}                                              put the board on the cloth (exactly once)
  {"kind": "half", "side": "right"}                              fold the whole packet in half
  {"kind": "edge", "side": "left", "gap": 0}                     fold what sticks out past the board edge over it
  {"kind": "flap", "side": "left", "depth": 300, "pct": false}   fold a flap of this depth (mm, or % of the size)
  {"kind": "roll", "side": "back"}                               turn the board over, wrapped, towards a side
  {"kind": "wrap", "axis": "x", "method": "fold"|"roll"}         repeat until nothing sticks out past the board
  {"kind": "line", "a": [x, y], "b": [x, y], "flip": "L"|"R"}    fold along any line (mm, table coordinates);
                                                                 flip = the side of a -> b that moves
half, edge, flap and roll take "times" (default 1).
Only in a set:
  {"kind": "open"}                                               open the last fold of the first run again, before
                                                                 anything is placed on it
  {"kind": "press", "loose": 1.0}                                press the pile by hand; 1 = no air between the layers
  {"kind": "close", "side": "front"}                             fold that end of the first run tight around the pile

A sheet with "drop" (wall height, mm) more than 0 is a FITTED sheet, w x l on the mattress. It starts halved across
its length, one end tucked into the other, crease on the right, and is folded by fitted_fold.py on its own mesh.
It takes half, flap and line; there is no board for it.

    python foldbbox/fold_plan.py plans/reference-video.json            # size after every fold
    python foldbbox/fold_plan.py plan.json --json
    python foldbbox/fold_plan.py plan.json --compare out_dir           # all three models (1 to 2 min)
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time

import numpy as np
import warp as wp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fold_bbox import Params  # noqa: E402
from fold_line import LineFold, k_line_hinge, line_frame, sample  # noqa: E402
from fitted_fold import Cases, FittedPacket, Map, settle as settle_fitted, solid_height, thickest  # noqa: E402
from set_fold import SetPacket, body  # noqa: E402
from fold_warp import _FIELDS_F, _FIELDS_I, WarpFold  # noqa: E402

SIDES = {"left": (0, False), "right": (0, True), "front": (1, False), "back": (1, True)}   # axis, far side?
OPPOSITE = {"left": "right", "right": "left", "front": "back", "back": "front"}
KINDS = ("board", "half", "edge", "flap", "roll", "wrap", "line", "place", "sleeve", "press", "close", "open")
AT = ("front", "middle", "back", "distance")        # where a run is placed in a set
MY_RUNS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "plans", "my-runs")
MAX_CELLS = 1_600_000
MAX_FOLDS = 60


class PlanError(ValueError):
    """A plan that cannot be folded. The message is written for the person using the app: a text, or a function of
    a length formatter (see mm_text) that returns it, so the app can show its lengths in any unit."""

    def text(self, fmt) -> str:
        return self.args[0](fmt) if self.args and callable(self.args[0]) else super().__str__()

    def __str__(self) -> str:
        return self.text(mm_text)


# ------------------------------------------------------------------ plan data
# settings that only the live cloth uses, with their range: they never change the finished size
LIVE_ONLY = (("elasticity", 0.0, 30.0), ("live_kpa", 0.0, 20.0), ("soft", 0.0, 0.8), ("wrinkle", 0.0, 8.0))


def default_plan() -> dict:
    """The fold in the reference video, as a sequence."""
    return {
        "name": "Reference video",
        "sheet": {"w": 2280.0, "l": 2540.0, "t": 0.35, "drop": 0.0,       # drop: wall of a fitted sheet
                  "cases": 0.0},                                         # number of pillowcases w x l, 0 = a sheet
        "set": False,                                                    # True: saved runs placed on each other
        "board": {"w": 225.0, "l": 420.0, "t": 2.0, "dx": 0.0, "dy": 0.0,
                  "left": None, "front": None,      # distance from the cloth's edges; None = centred (+ dx, dy)
                  "turned": False, "foldable": True},
        "cloth": {"model": "cad", "loft": 1.0, "bend": 1.0, "press_kpa": 3.0, "loft_free": 2.0, "res": 0.0,
                  "press_flat": True, "elasticity": 0.0, "live_kpa": 1.0, "soft": 0.3,
                  "wrinkle": 1.6, "drape": False},       # drape: live cloth only, see fitted_fold.MeshCloth
        "steps": [{"kind": "half", "side": "right"}, {"kind": "board"},
                  {"kind": "wrap", "axis": "x", "method": "fold"}, {"kind": "wrap", "axis": "y", "method": "roll"},
                  {"kind": "half", "side": "back"}],
    }


def start_plan() -> dict:
    """What the app opens with: the reference video fold, with a board that suits the cloth (no part-layers)."""
    d = default_plan()
    d["name"] = "Best case"
    d["sheet"]["w"] = 2286.0          # 90 in exactly
    d["board"].update(w=224.0, l=400.0, left=0.0, front=0.0)
    d["cloth"]["res"] = 4.0           # on this grid the last flap ends exactly at the packet's edge
    return d


def centred_plan() -> dict:
    """A longer board (more than 2:1) in the middle of the cloth. This size also folds level everywhere."""
    d = start_plan()
    d["name"] = "Centred long board"
    d["board"].update(l=488.0, left=None, front=None)
    return d


def video_plan() -> dict:
    """The hand fold in the reference video, in its order. Sizes are estimates read from the footage
    (video_estimates.json); layer looseness 1.2 is set so the height matches the hand-folded packet."""
    d = default_plan()
    d["name"] = "Real run from the video"
    d["sheet"].update(w=2540.0, l=2286.0)
    d["board"].update(front=0.0)
    d["cloth"]["loft"] = 1.2
    d["steps"] = [{"kind": "half", "side": "back"}, {"kind": "half", "side": "right"},      # folded before it starts
                  {"kind": "board"}, {"kind": "wrap", "axis": "x", "method": "fold"},       # 4 s and 14 s
                  {"kind": "roll", "side": "back"},                                         # 33 s: board end goes over
                  {"kind": "flap", "side": "back", "depth": 140.0},                         # 39 s: other end comes back
                  {"kind": "half", "side": "front"}]                                        # 42 s: closed like a book
    return d


def video_clean_plan() -> dict:
    """The video's sheet and first folds, with a board that suits the cloth and the end rolled up all the way:
    every layer ends at an edge, so there is no gap in the middle of the packet."""
    d = video_plan()
    d["name"] = "Estimate run"
    d["board"].update(w=245.0, l=370.0, left=0.0, front=0.0)
    d["cloth"].update(loft=1.0, res=5.0)
    d["steps"][4:6] = [{"kind": "wrap", "axis": "y", "method": "roll"}]
    return d


# ready-made runs: button, plan, tooltip (a text, or a function of a length formatter)
RUNS = [
    ("Best case", start_plan, "Board size and position that fold level everywhere"),
    ("Centred", centred_plan, lambda fmt: f"A longer board, {fmt(224)} x {fmt(488)}, in the middle of the cloth"),
    ("Real run", video_plan, "The hand fold in the reference video, step by step"),
    ("Estimate run", video_clean_plan,
     lambda fmt: f"The video's sheet with a {fmt(245)} x {fmt(370)} board, rolled up fully: level everywhere"),
]


def run_of(plan: dict) -> int | None:
    """Which ready-made run this plan is, whatever its name. None = changed by the user."""
    def key(p):
        q = normalise(p)
        for k in [k for k, *_ in LIVE_ONLY] + ["drape"]:
            del q["cloth"][k]
        return json.dumps({k: v for k, v in q.items() if k != "name"}, sort_keys=True)
    try:
        k = key(plan)
    except PlanError:
        return None
    return next((i for i, r in enumerate(RUNS) if key(r[1]()) == k), None)


def blank_plan(old: dict) -> dict:
    """Start of a run the user defines from scratch: the same sheet, board size and cloth, and no folds yet."""
    d = normalise(dict(old, name="My run", steps=[], set=False))
    d["board"].update(dx=0.0, dy=0.0, left=None, front=None)
    return d


TEMPLATES = {
    "Reference video": default_plan()["steps"],
    "Wrap the board, no rolling": [{"kind": "board"}, {"kind": "wrap", "axis": "x", "method": "fold"},
                                   {"kind": "wrap", "axis": "y", "method": "fold"}],
    "Quarter, then wrap": [{"kind": "half", "side": "right"}, {"kind": "half", "side": "back"}, {"kind": "board"},
                           {"kind": "wrap", "axis": "x", "method": "fold"},
                           {"kind": "wrap", "axis": "y", "method": "roll"}],
    "Board only (start from scratch)": [{"kind": "board"}],
}


def new_step(kind: str) -> dict:
    return copy.deepcopy({
        "board": {"kind": "board"},
        "half": {"kind": "half", "side": "right", "times": 1},
        "edge": {"kind": "edge", "side": "right", "gap": 0.0, "times": 1},
        "flap": {"kind": "flap", "side": "right", "depth": 300.0, "pct": False, "times": 1},
        "roll": {"kind": "roll", "side": "back", "times": 1},
        "wrap": {"kind": "wrap", "axis": "x", "method": "fold"},
        "place": {"kind": "place", "run": "", "at": "front", "turned": False, "dist": 0.0},      # run: file name in My runs
        "sleeve": {"kind": "sleeve", "height": 80.0, "band": 140.0, "paper": 0.3},  # inside height, mm
        "press": {"kind": "press", "loose": 1.0},               # height / layers without air
        "close": {"kind": "close", "side": "front"},
        "open": {"kind": "open"},
        "line": {"kind": "line", "a": None, "b": None, "flip": "L"},   # None: a corner of the packet, set on run
    }[kind])


def straight(line: dict):
    """(axis, position, far side moves?) of a line parallel to an edge of the sheet, or None for an angled one."""
    (ax, ay), (bx, by) = line["a"], line["b"]
    if (abs(ax - bx) < 1e-6) == (abs(ay - by) < 1e-6):      # angled, or both points the same
        return None
    axis = 0 if abs(ax - bx) < 1e-6 else 1
    n = line_frame(line)[2]
    return axis, float(line["a"][axis]), bool(n[axis] > 0)


def snap_line(a, b, box, board, grid: float, near: float, step15: bool = False):
    """Tidy up a line drawn by hand from a to b (mm). Returns its two points, or None if they are the same.
    Almost level or upright lines become exactly so and stop at the middle of the cloth or at an edge of the
    board when close to it. The ends of angled lines catch the corners and edge middles of the cloth.
    box, board: (x0, x1, y0, y1), board may be None. near: catching distance. step15: only 15 degree steps."""
    a, b = np.array(a, float), np.array(b, float)
    v = b - a
    if np.hypot(*v) < 1e-6:
        return None
    ang = math.degrees(math.atan2(v[1], v[0]))
    if step15:
        ang = 15.0 * round(ang / 15)
        v = np.hypot(*v) * np.array([math.cos(math.radians(ang)), math.sin(math.radians(ang))])
        b = a + v
    elif abs((ang + 45) % 90 - 45) > 3.0:
        xs, ys = ((box[k], 0.5 * (box[k] + box[k + 1]), box[k + 1]) for k in (0, 2))
        marks = [np.array([x, y]) for i, x in enumerate(xs) for j, y in enumerate(ys) if (i, j) != (1, 1)]
        for q in (a, b):
            m = min(marks, key=lambda m: np.hypot(*(m - q)))
            if np.hypot(*(m - q)) <= near:
                q[:] = m
        if np.hypot(*(b - a)) < 1e-6:
            return None
        ang = math.degrees(math.atan2(*(b - a)[::-1]))
    if abs((ang + 45) % 90 - 45) <= (0.01 if step15 else 3.0):
        axis = 0 if abs(math.sin(math.radians(ang))) > 0.7 else 1
        pos = snap_pos(axis, 0.5 * (a[axis] + b[axis]), box, board, grid, near)
        a[axis] = b[axis] = pos
    return [round(float(t), 2) for t in a], [round(float(t), 2) for t in b]


def snap_pos(axis: int, pos: float, box, board, grid: float, near: float) -> float:
    """Position of a straight fold line: the middle of the cloth or a board edge when near, else on the grid."""
    marks = [0.5 * (box[2 * axis] + box[2 * axis + 1])] + ([] if board is None else list(board[2 * axis:][:2]))
    m = min(marks, key=lambda m: abs(m - pos))
    return round((m if abs(m - pos) <= near else pos) / grid) * grid


def flat_box(st: dict, res: float):
    """Outlines (x0, x1, y0, y1) of the cloth and of the board (or None) in a state, without the rounded edges."""
    n, flat = len(st["pos"]), st.get("flat")

    def box(P, f):
        P = P if f is None or not (np.asarray(f) == 1).any() else P[np.asarray(f) == 1]
        return [float(v) for k in (0, 1) for v in (P[:, k].min() - 0.5 * res, P[:, k].max() + 0.5 * res)]
    B = st.get("board_pos")
    return (box(st["pos"], None if flat is None else flat[:n]),
            None if B is None or not len(B) else box(B, None if flat is None else flat[n:]))


def _num(d: dict, key: str, what: str, lo: float, strict: bool = True) -> float:
    try:
        v = float(d[key])
    except (TypeError, ValueError):
        raise PlanError(f"{what} must be a number.") from None
    if not math.isfinite(v) or v < lo or (strict and v == lo):
        raise PlanError(f"{what} must be {'more than' if strict else 'at least'} {lo:g}.")
    return v


def normalise(d: dict) -> dict:
    """Fill in defaults and check types, so a hand-edited or older file cannot break the app."""
    if not isinstance(d, dict) or not isinstance(d.get("steps"), list):
        raise PlanError("This file is not a fold plan (no list of steps).")
    base = default_plan()
    out = {"name": str(d.get("name") or "Untitled plan"), "set": bool(d.get("set"))}
    for sec in ("sheet", "board", "cloth"):
        got = d.get(sec) or {}
        if not isinstance(got, dict):
            raise PlanError(f"'{sec}' in this file is not readable.")
        out[sec] = {k: got.get(k, v) for k, v in base[sec].items()}
        for k, v in base[sec].items():
            if isinstance(v, bool):
                out[sec][k] = bool(out[sec][k])
            elif isinstance(v, float) or (v is None and out[sec][k] is not None):
                out[sec][k] = _num(out[sec], k, f"{sec} {k}", -math.inf)
    for k, lo, hi in LIVE_ONLY:
        out["cloth"][k] = float(np.clip(out["cloth"][k], lo, hi))
    if out["cloth"]["model"] not in ("cad", "cloth"):
        out["cloth"]["model"] = "cad"
    out["steps"] = []
    for i, s in enumerate(d["steps"], 1):
        if not isinstance(s, dict) or s.get("kind") not in KINDS:
            raise PlanError(f"Step {i} in this file has an unknown kind.")
        t = new_step(s["kind"])
        t.update({k: s[k] for k in t if k in s})
        if "side" in t and t["side"] not in SIDES:
            raise PlanError(f"Step {i}: unknown side '{t['side']}'.")
        if t["kind"] == "wrap" and (t["axis"] not in ("x", "y") or t["method"] not in ("fold", "roll")):
            raise PlanError(f"Step {i}: unknown wrap direction or method.")
        if t["kind"] == "place":
            t.update(run=os.path.basename(str(t["run"])), turned=bool(t["turned"]))
            if t["at"] not in AT:
                raise PlanError(f"Step {i}: unknown place '{t['at']}'.")
        if t["kind"] == "line":
            for k in "ab":
                q = t[k]
                if q is not None:
                    if not isinstance(q, (list, tuple)) or len(q) != 2:
                        raise PlanError(f"Step {i}: a line point needs two numbers.")
                    t[k] = [_num({"v": v}, "v", f"Step {i}: line point", -math.inf) for v in q]
            if t["flip"] not in ("L", "R"):
                raise PlanError(f"Step {i}: the side to flip must be L or R.")
        if "times" in t:
            t["times"] = int(np.clip(int(_num(t, "times", f"Step {i}: repeat", 0)), 1, 20))
        for k in ("gap", "depth", "height", "band", "paper", "loose", "dist"):
            if k in t:
                t[k] = _num(t, k, f"Step {i}: {k}", -math.inf)
        out["steps"].append(t)
    return out


def load_plan(path: str) -> dict:
    try:
        with open(path, encoding="utf-8") as f:
            return normalise(json.load(f))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as ex:
        raise PlanError(f"Could not read {os.path.basename(path)}: {ex}") from None


def save_plan(plan: dict, path: str):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(dict(plan, format="fold-plan", version=1), f, indent=2)


def auto_res(w: float, l_: float) -> float:
    """Finest grid that still folds interactively. A bed sheet gets 5 mm, a napkin 1 mm."""
    for r in (1.0, 2.0, 2.5, 5.0, 10.0):
        if (w / r) * (l_ / r) <= 260_000:
            return r
    return 20.0


def plan_res(plan: dict) -> float:
    return plan["cloth"]["res"] or auto_res(plan["sheet"]["w"], plan["sheet"]["l"])


def board_size(plan: dict):
    b = plan["board"]
    return (b["l"], b["w"]) if b["turned"] else (b["w"], b["l"])


def kind_of(plan: dict) -> str:
    """flat, fitted, cases (pillowcases) or set."""
    s = plan["sheet"]
    return "set" if plan.get("set") else "cases" if s.get("cases", 0) >= 1 else "fitted" if s.get("drop", 0) > 0 else "flat"


def is_fitted(plan: dict) -> bool:
    return kind_of(plan) == "fitted"


def check_cases(plan: dict):
    s = plan["sheet"]
    if min(s["w"], s["l"]) < 100 or max(s["w"], s["l"]) > 1500:
        raise PlanError(lambda fmt: f"A pillowcase must be between {fmt(100)} and {fmt(1500)} wide and long.")
    if s["cases"] > 6:
        raise PlanError("At most 6 pillowcases can be folded together.")


def check_fitted(plan: dict):
    """A fitted sheet that can be made and laid down with its walls turned in."""
    s = plan["sheet"]
    room = min(s["w"], 0.5 * s["l"])
    if not 100 <= s["drop"] <= 0.45 * room:
        raise PlanError(lambda fmt: f"The wall of a fitted sheet this size must be between {fmt(100)} and "
                                    f"{fmt(round(0.45 * room))} high.")
    if s["w"] * s["l"] > 9.0e6:
        raise PlanError("This fitted sheet is too large to fold here (more than 9 square metres).")


def plan_params(plan: dict) -> Params:
    s, b, c = plan["sheet"], plan["board"], plan["cloth"]
    for d, k, what in ((s, "w", "Sheet width"), (s, "l", "Sheet length"), (s, "t", "Cloth thickness"),
                       (b, "w", "Board width"), (b, "l", "Board length"), (b, "t", "Board thickness"),
                       (c, "loft", "Layer looseness")):
        _num(d, k, what, 0.0)
    _num(c, "bend", "Fold edge roundness", 0.0, strict=False)
    _num(c, "press_kpa", "Press", 0.0, strict=False)
    _num(c, "loft_free", "Loose thickness", 1.0, strict=False)
    res = plan_res(plan)
    if not res > 0:
        raise PlanError("Precision must be more than 0.")
    if (s["w"] / res) * (s["l"] / res) > MAX_CELLS:
        raise PlanError(lambda fmt: f"A sheet this large needs a coarser precision than {fmt(res)}. Set it to Automatic.")
    if min(s["w"], s["l"]) < 4 * res:
        raise PlanError(lambda fmt: f"The sheet is too small for a precision of {fmt(res)}. Set it to Automatic.")
    bw, bl = board_size(plan)
    return Params(sheet_w=s["w"], sheet_l=s["l"], cloth_t=s["t"], loft=c["loft"], board_w=bw, board_l=bl,
                  board_t=b["t"], board_dx=b["dx"], board_dy=b["dy"], prefold="", order="", roll="", board_fold="",
                  res=res, bend_factor=c["bend"], model=c["model"], press_kpa=c["press_kpa"],
                  loft_free=c["loft_free"])


def rounding_notes(plan: dict) -> list[tuple]:
    """Sizes the grid cannot represent exactly: what was typed -> what is folded."""
    if kind_of(plan) != "flat":
        return []                           # folded on its own mesh, any size is exact
    r = plan_res(plan)
    out = []
    for sec, k, what in (("sheet", "w", "sheet width"), ("sheet", "l", "sheet length"), ("board", "w", "board width"),
                         ("board", "l", "board length")):
        v = plan[sec][k]
        g = max(1, round(v / r)) * r
        if abs(g - v) > 1e-6:
            out.append((what, v, g))
    return out


# ------------------------------------------------------------------ one packet, two engines
@wp.kernel
def k_sample_max(R: wp.array2d(dtype=float), ox: float, oy: float, cell: float, q: wp.array(dtype=wp.vec2),
                 out: wp.array(dtype=float)):
    t = wp.tid()
    wp.atomic_max(out, 0, sample(R, ox, oy, cell, q[t][0], q[t][1]))


def _keep_edges(g, A, col, f, c, z, t, new, start, first):
    """A rounded fold edge fills the columns it bulges into, although no flat cloth is stored there. So flat cloth
    in such a column stays level with the column the bend starts from instead of dropping into the bend."""
    b = np.flatnonzero((A["w"] == 0) & (A["b_axis"] >= 0))
    if not len(b):
        return new
    h, ucol = g.p.res, c[start]
    row, end = np.cumsum(first) - 1, np.r_[start[1:], len(f)]
    step = np.where(A["b_axis"][b] == 0, g.gy, 1) * np.sign(A["b_sign"][b]).astype(np.int64)
    pair = np.unique(np.stack([col[b], step, np.ceil(A["b_r"][b] / h).astype(np.int64)], 1), axis=0)
    src = np.full(len(ucol), -1)
    for d in range(int(pair[:, 2].max()), 0, -1):         # the nearest bend is written last and wins
        p = pair[pair[:, 2] >= d]
        to, frm = (np.minimum(np.searchsorted(ucol, q), len(ucol) - 1) for q in (p[:, 0] + d * p[:, 1], p[:, 0]))
        ok = (ucol[to] == p[:, 0] + d * p[:, 1]) & (ucol[frm] == p[:, 0])
        src[to[ok]] = frm[ok]
    far = 1.0e4
    for _ in range(4):                                    # a bend can start in a column that another bend fills
        # drop of the source column's layer at or below the same height
        i = np.searchsorted(row * far + z, src[row] * far + z + 1e-3, side="right") - 1
        ok = (src[row] >= 0) & (i >= start[src[row]]) & (i < end[src[row]])
        want = np.where(ok, z - (z[i] - new[i]), 0.0)
        # never below the stacked height, and every layer at least on top of the one under it
        run = np.cumsum(t) - t
        run -= run[start][row]
        lift = np.maximum.accumulate(np.maximum(want - run, 0.0) + row * far) - row * far
        nxt = run + np.maximum(lift, 0.0)
        if np.abs(nxt - new).max() < 1e-4:
            break
        new = nxt
    return new


def join_bends(g: WarpFold, pos: np.ndarray) -> np.ndarray:
    """Points of the cloth with every bend running from one of the layers it joins to the other. The engine sets
    a bend's height when the fold is made, with the flap still at table level, so bends drawn from it can cross.
    Only heights inside bends change: how far they stick out, and the packet's size, stay the same."""
    nx, ny = map(int, g.shape)
    w, ax, th = (getattr(g, k).numpy()[:nx * ny].reshape(nx, ny) for k in ("w", "b_axis", "b_theta"))
    pos = np.array(pos)
    Z = pos[:, 2].reshape(nx, ny).copy()
    for _ in range(2):                                    # where two folds cross, one bend ends on another
        for axis in (0, 1):
            z, t = (Z.T, th.T) if axis == 0 else (Z, th)  # rows run across the fold; z is a view
            bend = (w == 0) & (ax == axis)
            bend = bend.T if axis == 0 else bend
            n = bend.shape[1]
            if n < 3 or not bend.any():
                continue
            k = np.arange(n)
            lo = np.maximum.accumulate(np.where(bend, -1, k), axis=1)
            hi = np.minimum.accumulate(np.where(bend, n, k)[:, ::-1], axis=1)[:, ::-1]
            r, c = np.nonzero(bend & (lo >= 0) & (hi < n))
            a, b = lo[r, c], hi[r, c]
            t0, t1, m = t[r, a + 1], t[r, b - 1], b - a - 1
            one = np.abs(t1 - t0) * m >= (m - 1) * 0.99 - 1e-6      # one fold, not several back to back
            r, c, a, b, up = r[one], c[one], a[one], b[one], (t0 <= t1)[one]
            z0, z1 = np.where(up, z[r, a], z[r, b]), np.where(up, z[r, b], z[r, a])
            z[r, c] = 0.5 * (z0 + z1) - 0.5 * np.cos(np.pi * t[r, c]) * (z1 - z0)
    pos[:, 2] = Z.ravel()
    return pos


def press_flat(g: WarpFold):
    """Close the air left in a grid packet when a stiff bundle was lifted over a partial layer.
    In every column the flat material drops onto what is under it: same order, same thickness, so nothing can
    pass through anything. Bends follow the two layers they join."""
    A = {k: getattr(g, k).numpy() for k in ("ix", "iy", "w", "zb", "th", "b_theta", "b_r", "b_zdir", "b_axis", "b_sign")}
    col = (A["ix"].astype(np.int64) + g.ox) * g.gy + A["iy"] + g.oy
    zb, th = A["zb"].astype(np.float64), A["th"].astype(np.float64)
    f = np.flatnonzero(A["w"] == 1)
    f = f[np.lexsort((zb[f], col[f]))]
    c, t = col[f], th[f]
    first = np.r_[True, c[1:] != c[:-1]]
    start = np.flatnonzero(first)
    run = np.cumsum(t) - t
    new = run - run[start][np.cumsum(first) - 1]          # thickness below, within the column
    new = _keep_edges(g, A, col, f, c, zb[f], t, new, start, first)
    if np.abs(new - zb[f]).max() < 1e-3:
        return
    # height map old -> new per column, as one long table: columns are kept apart by a large offset
    far = 1.0e4
    ucol, last = c[start], np.r_[start[1:], len(f)] - 1
    base = np.arange(len(ucol)) * far
    row = np.cumsum(first) - 1
    old_k = np.concatenate([base, row * far + zb[f] + 1e-6, row * far + zb[f] + t, base + zb[f][last] + t[last] + 1e3])
    new_k = np.concatenate([np.zeros(len(ucol)), new, new + t, new[last] + t[last] + 1e3])
    o = np.argsort(old_k, kind="stable")
    old_k, new_k = old_k[o], new_k[o]
    b = np.flatnonzero(A["w"] == 0)
    if len(b):
        r = np.minimum(np.searchsorted(ucol, col[b]), len(ucol) - 1)
        hit = ucol[r] == col[b]
        b, r = b[hit], r[hit]

        def move(z):
            return np.interp(r * far + np.maximum(z, 0.0), old_k, new_k)
        mid = zb[b] + 0.5 * th[b]
        span = 2.0 * A["b_r"][b] * A["b_zdir"][b]          # from the layer at theta 0 to the one at theta 1
        z0, z1 = move(mid - A["b_theta"][b] * span), move(mid + (1.0 - A["b_theta"][b]) * span)
        zb[b] = z0 + A["b_theta"][b] * (z1 - z0) - 0.5 * th[b]
        rad = A["b_r"].copy()
        rad[b] = np.maximum(0.5 * np.abs(z1 - z0), 0.5 * th[b])
        g.b_r.assign(rad.astype(np.float32))
    zb[f] = new
    g.zb.assign(zb.astype(np.float32))


class Packet:
    """The cloth and board during folding, in mm. Uses the grid engine until the first angled fold."""

    def __init__(self, p: Params, foldable: bool, device=None, press: bool = False):
        self.p, self.foldable, self.device = p, foldable, device
        self.grid = WarpFold(p, device)
        self.free: LineFold | None = None
        self.press = press
        self.eased: list[float] = []      # cloth eased into each fold of the wraps, mm (minus = pulled tighter)
        self._ext = None

    @property
    def tol(self) -> float:
        """Cloth sticking out less than this counts as level with the edge. The free-line engine does not cut
        cells at a fold, so a cell can overhang its fold line by a fraction of its size."""
        return 1e-3 if self.free is None else self.p.res

    @property
    def has_board(self) -> bool:
        return self.grid.has_board if self.free is None else self.free.nb > 0

    def _free_ext(self):
        if self._ext is None:
            f, h = self.free, self.p.res
            P, O, phi, flat = f.P.numpy()[:, :2], f.O.numpy(), f.phi.numpy(), f.flat.numpy() == 1
            c = P - O
            e = np.where(flat, 0.5 * h * (np.abs(np.cos(phi)) + np.abs(np.sin(phi))), 0.0)[:, None]
            lo, hi = c - e, c + e

            def box(sel):
                return [(float(lo[sel, k].min()), float(hi[sel, k].max())) for k in (0, 1)]
            idx = np.arange(f.n)
            self._ext = box(flat if flat.any() else idx >= 0), (box(idx >= f.nc) if f.nb else None)
        return self._ext

    def ext(self, axis: int):
        """(low, high) of the packet along an axis, without the rounded fold edges."""
        if self.free is not None:
            return self._free_ext()[0][axis]
        lo, hi = self.grid.cell_extents()[axis]
        return lo * self.p.res, hi * self.p.res

    def board(self, axis: int):
        if self.free is not None:
            return self._free_ext()[1][axis]
        b = self.grid.board_rect()
        return b[2 * axis] * self.p.res, b[2 * axis + 1] * self.p.res

    def place_board(self, dx: float, dy: float, bw: float, bl: float, left=None, front=None):
        h = self.p.res
        if left is not None:       # from the cloth's edge: stays put when the sheet or board size changes
            dx = left + 0.5 * bw - 0.5 * (self.ext(0)[1] - self.ext(0)[0])
        if front is not None:
            dy = front + 0.5 * bl - 0.5 * (self.ext(1)[1] - self.ext(1)[0])
        self.p.board_dx, self.p.board_dy = dx, dy
        names = (("left", "right"), ("front", "back"))
        rect = []
        for axis, sz, off in ((0, bw, dx), (1, bl, dy)):
            lo, hi = self.ext(axis)
            n = max(1, round(sz / h))
            a = round(((lo + hi) / h - n) / 2 + off / h) * h
            b = a + n * h
            if n * h > hi - lo + 1e-3:
                raise PlanError(lambda fmt: f"The board is {fmt(n * h)} across here, but the cloth is only "
                                            f"{fmt(hi - lo)}. Use a smaller board, turn it, or place it before this fold.")
            for over, side in ((lo - a, names[axis][0]), (b - hi, names[axis][1])):
                if over > 1e-3:
                    raise PlanError(lambda fmt: f"The board hangs {fmt(over)} over the {side} edge of the cloth.")
            rect.append((a, n))
        if self.free is None:
            g = self.grid
            g.place_board()
            zb = g.zb.numpy()     # a stiff board rests level on the highest layer under it
            zb[g.nc:] = zb[g.nc:].max()
            g.zb.assign(zb)
            return
        f, dev = self.free, self.free.dev
        (ax, nx), (ay, ny) = rect
        i, j = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
        q = np.stack([ax + (i.ravel() + 0.5) * h, ay + (j.ravel() + 0.5) * h], 1).astype(np.float32)
        R, ox, oy, cell = f._raster()
        top = wp.zeros(1, dtype=float, device=dev)
        wp.launch(k_sample_max, len(q), [R, ox, oy, float(cell), wp.array(q, dtype=wp.vec2, device=dev), top],
                  device=dev)
        n, bt = len(q), self.p.board_t
        pts = np.concatenate([q, np.full((n, 1), float(top.numpy()[0]) + 0.5 * bt, np.float32)], 1)

        def add(name, extra, dtype):
            old = getattr(f, name).numpy()
            setattr(f, name, wp.array(np.concatenate([old, extra.astype(old.dtype)]), dtype=dtype, device=dev))
        add("P", pts, wp.vec3)
        add("O", np.zeros((n, 2)), wp.vec2)
        add("phi", np.zeros(n), float)
        add("th", np.full(n, bt), float)
        add("flat", np.ones(n), int)
        f.nb, f.n, f.board_shape = n, f.n + n, (nx, ny)
        self._ext = None

    def _check_board(self, crosses: bool):
        if crosses and not self.foldable:
            raise PlanError("This fold runs across the board, and the board is set as rigid. "
                            "Move the fold, or allow the board to fold.")

    def fold_axis(self, axis: int, pos: float, far: bool, flush: bool = False, ease: int = 0):
        """Fold the far (or near) part over the line axis = pos. flush: shift the line by half the cloth used
        in the bend so both halves end level, the way a person squares a packet."""
        lo, hi = self.ext(axis)
        eps = 1e-3
        if (far and hi <= pos + eps) or (not far and lo >= pos - eps):
            raise PlanError("There is no cloth past this fold line, so nothing moves.")
        if (far and lo >= pos - eps) or (not far and hi <= pos + eps):
            raise PlanError("The whole packet is on the moving side. Move the fold line into the cloth.")
        moves = crosses = False
        if self.has_board:
            b0, b1 = self.board(axis)
            crosses = b0 < pos - eps and b1 > pos + eps
            moves = (b1 > pos + eps) if far else (b0 < pos - eps)
            self._check_board(crosses)
        if self.free is None:
            g, h = self.grid, self.p.res
            k = int(round(pos / h))
            if flush and not moves:
                g._heights()
                s = int(round(self.p.bend_factor * math.pi * g._hinge(axis, k) / 2.0 / h))
                k += -(s // 2) if far else (s // 2)
            n0 = len(g.folds)
            bf = g.p.bend_factor
            if ease:                       # ease: grid cells of extra cloth taken up by this bend
                g._heights()
                unit = math.pi * g._hinge(axis, k) / 2.0 / h
                s = int(round(bf * unit))
                g.p.bend_factor = max(s + ease, min(s, 1)) / max(unit, 1e-9)
            try:
                g.fold(axis, k, ">" if far else "<", align=flush and moves)
            finally:
                g.p.bend_factor = bf
            if len(g.folds) == n0:
                raise PlanError("There is no cloth past this fold line, so nothing moves.")
            for e, n in zip(g.cell_extents(), g.shape):
                if e[0] < -n or e[1] > 2 * n:
                    raise PlanError("The packet has moved too far across the table. Fold back the other way.")
            if self.press:
                press_flat(g)
            line = g.folds[-1]["line_mm"]
            rec = {"axis": axis, "pos": float(line), "far": far, "board": g.folds[-1].get("board")}
        else:
            if flush:
                s = self._free_bend(axis, pos)
                pos += (0.5 if far == moves else -0.5) * s
            rec = {"axis": axis, "pos": pos, "far": far}
            a, b = ([pos, 0.0], [pos, 1000.0]) if axis == 0 else ([0.0, pos], [1000.0, pos])
            rec["board"] = self.free.fold({"a": a, "b": b, "flip": "R" if (axis == 0) == far else "L"}).get("board")
        self._ext = None
        return rec

    def _free_bend(self, axis: int, pos: float) -> float:
        f = self.free
        R, ox, oy, cell = f._raster()
        D = wp.zeros(1, dtype=float, device=f.dev)
        a, n = np.zeros(2), np.zeros(2)
        a[axis], n[axis] = pos, 1.0
        wp.launch(k_line_hinge, R.shape, [R, ox, oy, cell, wp.vec2(*map(float, a)), wp.vec2(*map(float, n)),
                                          float(self.p.res), D], device=f.dev)
        return self.p.bend_factor * math.pi * float(D.numpy()[0]) / 2.0

    def fold_drawn(self, line: dict):
        """A line drawn by the user. Parallel to an edge it is folded like every other straight fold, so the
        packet stays on the exact grid and is pressed; only a real angle needs the free-line engine."""
        s = straight(line)
        if s is None:
            return self.fold_line(line)
        axis, pos, far = s
        lo, hi = self.ext(axis)
        if not lo + 1e-3 < pos < hi - 1e-3:
            raise PlanError("The line does not cross the packet. Draw it across the cloth.")
        return self.fold_axis(axis, pos, far)

    def fold_line(self, line: dict):
        try:
            a, _, n, _ = line_frame(line)
        except ValueError:
            raise PlanError("The two points of the line are the same. Draw the line again.") from None
        if self.free is None:
            self.free = LineFold(self.grid.state(), self.grid.shape, self.p, self.device)
            self._ext = None
        if self.has_board:
            f = self.free
            d = (f.P.numpy()[f.nc:, :2] - a) @ n
            self._check_board(bool((d > 1e-3).any() and (d < -1e-3).any()))
        try:
            r = self.free.fold(line)
        except ValueError:
            raise PlanError("The line does not cross the packet. Draw it across the cloth.") from None
        self._ext = None
        return {"a": list(line["a"]), "b": list(line["b"]), "flip": line["flip"], "board": r.get("board")}

    def state(self) -> dict:
        if self.free is not None:
            return self.free.state()
        st = self.grid.state()
        st["pos"] = join_bends(self.grid, st["pos"]).astype(np.float32)
        w, ax, ix, iy = (getattr(self.grid, k).numpy().astype(np.int64) for k in ("w", "b_axis", "ix", "iy"))
        st["b_axis"] = np.where(w == 0, ax, -1)                         # for drawing the folds, see bends.py
        # flat cloth lies on the grid: the engine's small sideways nudges against overlaps are not needed any more
        n, h = len(st["pos"]), self.p.res
        sh = tuple(map(int, self.grid.shape))
        flat = (w[:n] == 1).reshape(sh)
        for a, cell in ((0, ix), (1, iy)):
            x = (cell[:n].reshape(sh) + 0.5) * h
            b = np.moveaxis(st["b_axis"][:n].reshape(sh) == a, a, 0)
            by = np.zeros_like(b)                                       # next to a fold it reaches the cell's edge
            by[1:] |= b[:-1]
            by[:-1] |= b[1:]
            old = st["pos"][:, a].reshape(sh)
            x = x + np.where(np.moveaxis(by, 0, a), 0.5 * h * np.sign(old - x), 0.0)
            st["pos"][:, a] = np.where(flat, x, old).ravel()
        # the pile each flat point is in; a point inside a fold is in none
        st["pile_dim"] = int(np.ptp(iy)) + 1
        st["pile"] = np.where(w == 1, (ix - ix.min()) * (np.ptp(iy) + 1) + iy - iy.min(), -1)
        return st


def corner_line(pk: Packet) -> dict:
    """Starting position of a new angled fold: the back right corner, a quarter of the shorter side."""
    (x0, x1), (y0, y1) = pk.ext(0), pk.ext(1)
    d = 0.25 * min(x1 - x0, y1 - y0)
    return {"a": [round(x1 - d, 1), round(y1, 1)], "b": [round(x1, 1), round(y1 - d, 1)], "flip": "L"}


def step_folds(pk: Packet, s: dict):
    """Carry out one step. Yields a record after every single fold, or None while working one out."""
    kind = s["kind"]
    if isinstance(pk, FittedPacket) and kind in ("board", "edge", "roll", "wrap"):
        raise PlanError("There is no board for this kind of sheet. Remove this step, or use half, flap or line.")
    if kind == "place":
        raise PlanError("Runs can only be placed in a set.")
    if kind == "sleeve":
        raise PlanError("A sleeve can only go on a set.")
    if kind in ("press", "close", "open"):
        raise PlanError("This step can only be used in a set.")
    if kind in ("edge", "roll", "wrap") and not pk.has_board:
        raise PlanError("This fold uses the board's edges. Move it after 'Place the board'.")
    if kind == "line":
        if s["a"] is None or s["b"] is None:
            s.update(corner_line(pk))
        yield pk.fold_drawn(s)
        return
    if kind == "wrap":
        axis = "xy".index(s["axis"])
        ease = yield from _find_ease(pk, axis, s["method"])
        yield from _wrap(pk, axis, s["method"], ease)
        return
    axis, far = SIDES[s["side"]]
    for _ in range(int(s.get("times", 1))):
        lo, hi = pk.ext(axis)
        if kind == "half":
            r = pk.p.res
            mid = ((round(lo / r) + round(hi / r)) // 2) * r if pk.free is None else 0.5 * (lo + hi)
            yield pk.fold_axis(axis, mid, far, flush=True)
        elif kind == "flap":
            if s["depth"] <= 0:
                raise PlanError("The flap depth must be more than 0.")
            d = s["depth"] * 0.01 * (hi - lo) if s["pct"] else s["depth"]
            if d >= hi - lo:
                raise PlanError("The flap is deeper than the packet. Use a smaller depth.")
            yield pk.fold_axis(axis, hi - d if far else lo + d, far)
        elif kind == "edge":
            b = pk.board(axis)
            pos = b[1] + s["gap"] if far else b[0] - s["gap"]
            if (far and hi <= pos + pk.tol) or (not far and lo >= pos - pk.tol):
                raise PlanError(f"No cloth sticks out past the {s['side']} edge of the board.")
            yield pk.fold_axis(axis, pos, far)
        elif kind == "roll":     # towards `side`: the hinge is that edge of the board, everything behind it turns
            b = pk.board(axis)
            pos = b[1] if far else b[0]
            if (far and hi <= pos + pk.tol) or (not far and lo >= pos - pk.tol):
                raise PlanError(f"There is no cloth on the {s['side']} side for the board to roll onto.")
            yield pk.fold_axis(axis, pos, not far)


EASE_MM = 4.0        # most cloth eased into, or pulled out of, one fold of a wrap


def _strips(g: WarpFold, axis: int, count: int = 14) -> WarpFold:
    """A copy of the packet with only a few strips of cloth along the axis, to try folds out quickly. Keeps the
    edges, the board's edges and the highest strip, which decides how much cloth a bend takes."""
    g._heights()
    H = g.H.numpy().reshape(g.gx, g.gy).max(axis)
    off = g.oy if axis == 0 else g.ox
    lo, hi = g.cell_extents()[1 - axis]
    pick = set(np.linspace(lo, hi - 1, count).round().astype(int)) | {int(H.argmax()) - off}
    if g.has_board:
        b = g.board_rect()[2 * (1 - axis):][:2]
        pick |= set(np.linspace(b[0], b[1] - 1, 4).round().astype(int))
    A = {k: getattr(g, k).numpy() for k in _FIELDS_I + _FIELDS_F}
    sel = np.isin(A["iy" if axis == 0 else "ix"], list(pick))
    c = copy.copy(g)
    c.nc, c.nb = int(sel[:g.nc].sum()), int(sel[g.nc:].sum())
    c.n = c.nc + c.nb
    c._upload({k: v[sel] for k, v in A.items()})
    c.H, c.C, c.folds = wp.zeros_like(g.H), wp.zeros_like(g.C), list(g.folds)
    return c


def _find_ease(pk: Packet, axis: int, method: str):
    """When a wrap would leave a narrow strip over, or a last flap just short of the edge, a person shares those
    millimetres out over the folds. Find the least easing that does it, by trying the wrap out. () = none.
    A generator: yields None after each try, so an app stays responsive."""
    if pk.free is not None or not pk.press or pk.p.bend_factor <= 0:
        return ()
    whole, g = pk.grid, _strips(pk.grid, axis)
    keep = {k: wp.clone(getattr(g, k)) for k in _FIELDS_I + _FIELDS_F}
    folds, eased = list(g.folds), list(pk.eased)

    def attempt(ease, full=False):
        """(mm of part-layers, number of folds), or None if the wrap fails. Pressing is slow, so it is done
        once at the end; full = after every fold, as in the real run."""
        try:
            pk.press, pk.grid = full, g
            n = sum(1 for _ in _wrap(pk, axis, method, ease))
            if not full:
                press_flat(g)
            return _uneven(g)[axis], n
        except PlanError:
            return None
        finally:
            pk.press, pk.grid = True, whole
            for k, v in keep.items():
                wp.copy(getattr(g, k), v)
            g.folds, pk.eased = list(folds), list(eased)
    base = attempt((), True)
    if base is None or base[1] > 16:
        return ()
    n, cap = base[1], max(1, int(EASE_MM / pk.p.res))
    best = base, ()
    for total in sorted((t for t in range(-n * cap, n * cap + 1) if t), key=lambda t: (abs(t), -t)):
        q, r = divmod(abs(total), n)
        ease = tuple((q + (j < r)) * (1 if total > 0 else -1) for j in range(n))
        got = attempt(ease)
        yield None
        if got is not None and got < best[0] and got[0] == 0:
            got = attempt(ease, True)
            if got is None or got >= best[0]:
                continue
            best = got, ease
            if got[0] == 0 and got[1] < n:
                break
    # only worth it when it gives full layers; a large leftover is a real part-layer
    return best[1] if best[0][0] == 0 else ()


def _wrap(pk: Packet, axis: int, method: str, ease=()):
    """Same rules as fold_to_board / roll_to_board in fold_bbox.py. ease: extra grid cells for each bend."""
    eps, n = pk.tol, 0

    def fold(pos, far):
        e = ease[n] if n < len(ease) else 0
        rec = pk.fold_axis(axis, pos, far, ease=e)
        if e:
            pk.eased.append(e * pk.p.res)
        return rec
    if method == "roll":
        (lo, hi), (b0, b1) = pk.ext(axis), pk.board(axis)
        up = hi - b1 >= b0 - lo - eps
        if up and lo < b0 - eps:
            yield fold(b0, False)
            n += 1
        elif not up and hi > b1 + eps:
            yield fold(b1, True)
            n += 1
        while n < MAX_FOLDS:
            (lo, hi), (b0, b1) = pk.ext(axis), pk.board(axis)
            L = b1 - b0
            if up and hi > b1 + eps:
                yield fold(b1, not hi - b1 >= L - eps)
            elif not up and lo < b0 - eps:
                yield fold(b0, b0 - lo >= L - eps)
            else:
                break
            n += 1
    b0, b1 = pk.board(axis)
    while n < MAX_FOLDS:
        lo, hi = pk.ext(axis)
        if hi > b1 + eps:
            yield fold(b1, True)
        elif lo < b0 - eps:
            yield fold(b0, False)
        else:
            break
        n += 1
    if n >= MAX_FOLDS:
        raise PlanError(f"The board is too small for this much cloth: more than {MAX_FOLDS} folds are needed.")
    if n == 0:
        raise PlanError("Nothing sticks out past the board in this direction, so there is nothing to wrap.")


# ------------------------------------------------------------------ sets
_names: dict[str, tuple] = {}           # file of a run -> (time it was saved, its name)
_bodies: dict[str, dict] = {}           # plan of a run -> its finished packet, for this session


def run_name(file: str) -> str:
    """Name of a saved run."""
    if not file:
        return "a run"
    path = os.path.join(MY_RUNS, file)
    try:
        t = os.path.getmtime(path)
        if _names.get(file, (None,))[0] != t:
            _names[file] = t, load_plan(path)["name"]
        return _names[file][1]
    except (OSError, PlanError):
        return file


def _body(file: str, undo: int = 0):
    """Generator: folds a saved run and returns its finished packet, see set_fold.body."""
    if not file:
        raise PlanError("Choose the run to place.")
    if not os.path.exists(os.path.join(MY_RUNS, file)):
        raise PlanError(f"The run {file} is not in My runs any more. Choose another one.")
    plan = load_plan(os.path.join(MY_RUNS, file))
    if plan["set"]:
        raise PlanError(f"{plan['name']} is a set itself. Place its runs instead.")
    key = json.dumps([undo, {k: v for k, v in plan.items() if k != "name"}])
    if key not in _bodies:
        run = PlanRun(plan)
        while run.advance():
            yield None
        if not run.ok:
            raise PlanError(lambda fmt: f"{plan['name']} cannot be folded. {run.failed[1].text(fmt)}")
        while len(_bodies) >= 8:
            del _bodies[next(iter(_bodies))]
        if undo and (len(run.states) <= undo or run.states[-undo]["rec"] is None):
            raise PlanError(f"{plan['name']} does not end with a fold that can be opened.")
        _bodies[key] = body(run, undo)
    return _bodies[key]


# ------------------------------------------------------------------ runner
def mm_text(v: float) -> str:
    return f"{v:.0f} mm" if abs(v - round(v)) < 0.05 else f"{v:.1f} mm"


def shown_size(st: dict) -> tuple[float, float, float]:
    """The size people are shown. Its height is the average of the tallest point (bbox) and of the same layers without
    air and wrinkles (flat_h). A sleeve that holds the pack down sets the height itself."""
    x, y, h = st["bbox"]
    held = st.get("sleeve") and not st["sleeve"]["spare"]
    return x, y, h if held else 0.5 * (h + st["flat_h"])


class PlanRun:
    """Runs a plan one fold at a time, so an app can stay responsive: call advance() until done.

    states     flat sheet, then one entry per fold (and one for the board). Each is an engine state plus
               "step" (index in plan["steps"], -1 = flat sheet), "bbox" (x, y, h) and "rec" (the fold line),
               "flat_h" (height without air and wrinkles) and "shown" (the size to show, see shown_size)
    error      None, or (step index, message in the units of fmt). Earlier states stay valid."""

    def __init__(self, plan: dict, device=None, fmt=mm_text, light: bool = False):
        self.light = light                      # sizes only: no 3D states (several times faster)
        self.kind = kind_of(plan)
        self.mesh = self.kind != "flat"         # folded on its own mesh, not on the grid
        self.plan, self.fmt = copy.deepcopy(plan), fmt
        self.states: list[dict] = []
        self.failed: tuple[int, PlanError] | None = None
        self.done, self.shape, self.params, self.packet = False, (0, 0), None, None
        self._it = self._go(device)

    def advance(self) -> bool:
        """One fold further. False when finished."""
        if self.done:
            return False
        try:
            next(self._it)
        except StopIteration:
            self.done = True
        except PlanError as ex:
            self.failed, self.done = (self._step, ex), True
        return not self.done

    def finish(self) -> "PlanRun":
        while self.advance():
            pass
        return self

    @property
    def error(self) -> tuple[int, str] | None:
        return None if self.failed is None else (self.failed[0], self.failed[1].text(self.fmt))

    @property
    def ok(self) -> bool:
        return self.done and self.failed is None

    @property
    def bbox(self):
        return self.states[-1]["bbox"] if self.states else None

    @property
    def shown(self):
        """The finished size to show. bbox keeps the height of the tallest point."""
        return self.states[-1]["shown"] if self.states else None

    def _push(self, rec, final: bool = False):
        # cloth-like: the collision fix takes seconds, so only the finished packet gets it (stages: check only)
        if not self.mesh:
            self.packet.grid.max_fix_iter = 60 if final else 0
        if self.light:
            self.states.append({"step": self._step, "rec": rec})
            return
        st = self.packet.state()
        x0, x1, y0, y1, h = st["bbox_extents_mm"]
        st.update(step=self._step, rec=rec, bbox=(x1 - x0, y1 - y0, h))
        st["flat_h"] = min(h, self._flat_height(st))
        st["shown"] = shown_size(st)
        self.states.append(st)

    def _flat_height(self, st: dict) -> float:
        """Height of the thickest place without air and wrinkles: cloth and board there x their own thickness."""
        p = self.params
        if self.mesh:
            solid = self.packet.solid if self.kind == "set" else st["solid"]
            paper = 2.0 * st["sleeve"]["paper"] if st.get("sleeve") else 0.0
            return solid_height(st["pos"], st["faces"], solid) + paper
        on, n = np.asarray(st["flat"]) == 1, len(st["pos"])
        solid = np.where(np.arange(len(on)) < n, p.cloth_t, p.board_t)[on]
        if "pile" in st:
            return float(np.bincount(st["pile"][on], solid).max())
        xy = np.asarray(st["foot_xy"], float)[on]           # after an angled fold the points are on no common grid
        return thickest(Map(xy), xy, solid * p.res ** 2)

    def _go(self, device):
        self._step = -1
        p = self.params = plan_params(self.plan)
        if self.kind == "set":
            yield from self._assemble(p)
            return
        n_board = sum(s["kind"] == "board" for s in self.plan["steps"])
        if n_board > 1:
            raise PlanError("The board can only be placed once. Remove the extra 'Place the board' step.")
        if self.kind == "cases":
            check_cases(self.plan)
            sheet = Cases(p.sheet_w, p.sheet_l, int(self.plan["sheet"]["cases"]), p.cloth_t * p.loft)
            pk = self.packet = FittedPacket(sheet, sheet.x, p, self.plan["cloth"]["press_flat"], PlanError)
        elif self.kind == "fitted":
            check_fitted(self.plan)
            sheet, x = yield from settle_fitted(p.sheet_w, p.sheet_l, self.plan["sheet"]["drop"])
            pk = self.packet = FittedPacket(sheet, x, p, self.plan["cloth"]["press_flat"], PlanError)
        else:
            pk = self.packet = Packet(p, self.plan["board"]["foldable"], device, self.plan["cloth"]["press_flat"])
            self.shape = pk.grid.shape
        self._push(None)
        yield
        for i, s in enumerate(self.plan["steps"]):
            self._step = i
            if s["kind"] == "board" and not self.mesh:
                b = self.plan["board"]
                pk.place_board(b["dx"], b["dy"], p.board_w, p.board_l, b["left"], b["front"])
                self._push(None)
                yield
                continue
            for rec in step_folds(pk, s):
                if rec is not None:
                    self._push(rec)
                yield
        if p.model != "cad" and not self.mesh and not self.light and pk.free is None and self.states[-1]["rec"] is not None:
            rec = self.states.pop()["rec"]
            self._push(rec, final=True)

    def _assemble(self, p):
        """A set: every run is folded first, then laid on the pile."""
        pk = self.packet = SetPacket(p, PlanError)
        if not self.plan["steps"]:
            raise PlanError("Add the first run of the set.")
        for i, s in enumerate(self.plan["steps"]):
            self._step = i
            if pk.sleeve:
                raise PlanError("The sleeve goes on last. Move this step before it.")
            if s["kind"] == "place":
                b = yield from _body(s["run"])
                pk.place(b, run_name(s["run"]), s["at"], s["turned"], s["dist"])
                self._push(None)
                yield
                continue
            if not pk.names:
                raise PlanError("Place a run before the first fold.")
            if s["kind"] == "sleeve":
                pk.wear(s["height"], s["band"], s["paper"], self.plan["cloth"]["soft"])
                self._push(None)
                yield
                continue
            if s["kind"] == "open":
                if i != 1:
                    raise PlanError("Open the end right after the first run is placed, before anything lies on it.")
                first = self.plan["steps"][0]
                if first["turned"]:
                    raise PlanError("The end of a turned run cannot be opened.")
                pk.reopen((yield from _body(first["run"], 1)))
                self._push(None)
                yield
                continue
            if s["kind"] == "press":
                pk.push_down(s["loose"])
                self._push(None)
                yield
                continue
            if s["kind"] == "close":
                self._push(pk.close(*SIDES[s["side"]]))
                yield
                continue
            for rec in step_folds(pk, s):
                self._push(rec)
                yield

    def summary(self) -> dict:
        def r(b):
            return {"x": round(b[0], 1), "y": round(b[1], 1), "h": round(b[2], 1)}

        def heights(s):                                     # bbox_mm keeps the tallest point
            return {"flat": round(s["flat_h"], 1), "max": round(s["bbox"][2], 1), "shown": round(s["shown"][2], 1)}
        rows = [{"step": s["step"] + 1, "action": {"fitted": "Halved fitted sheet", "cases": "Pillowcases"}.get(self.kind, "Flat sheet")
                 if s["step"] < 0 else
                 describe(self.plan["steps"][s["step"]], self.fmt), "bbox_mm": r(s["bbox"]),
                 "height_mm": heights(s)} for s in self.states]
        end = self.states[-1] if self.states else {}
        return {"bbox_mm": r(end["bbox"]) if self.ok else None, "height_mm": heights(end) if self.ok else None, "complete": self.ok,
                "error": None if self.error is None else {"step": self.error[0] + 1, "message": self.error[1]},
                "folds": sum(s["rec"] is not None for s in self.states), "stages": rows,
                "eased_mm": list(self.packet.eased) if self.packet else [],
                "sleeve": {k: round(v, 1) for k, v in end["sleeve"].items() if k in ("height", "before", "solid", "spare", "kpa")}
                if end.get("sleeve") else None,
                "overlaps": end.get("collision"), "precision_mm": self.params.res if self.params else None,
                "model": self.plan["cloth"]["model"]}


def uneven(run: PlanRun) -> tuple[float, float]:
    """How far part-layers reach into a finished packet, along x and y (mm). 0 = full layers everywhere.
    Compares stack height with the usual height; one grid cell at each rounded edge is normal."""
    return _uneven(run.packet.grid)


def _uneven(g: WarpFold) -> tuple[float, float]:
    g._heights()
    H = g.H.numpy().reshape(g.gx, g.gy)
    H = H[(H > 0).any(1)][:, (H > 0).any(0)]
    tol = 1.4 * g.th_cloth
    return tuple(float((np.abs(np.median(H, a) - np.median(H)) > tol).sum() * g.p.res) for a in (1, 0))


class CleanFold:
    """Search for the board size nearest to the plan's that leaves no part-layers in the packet. A layer ends
    part-way whenever the cloth is not a whole number of board lengths, so the board has to suit the cloth.
    The board starts at the front left corner of the cloth, which puts all leftover cloth in one place.
    Call advance() until done; then `plan` is the new plan, or None with `message` saying why."""

    CELLS = 420_000         # finest grid to try: more cells than this is too slow to step through

    def __init__(self, plan: dict, fmt=mm_text, reach: float = 0.2):
        self.old, self.fmt, self.reach = copy.deepcopy(plan), fmt, reach
        self.plan, self.note, self.done, self.tried = None, PlanError(""), False, 0
        self._it = self._go()

    def advance(self) -> bool:
        if not self.done:
            try:
                next(self._it)
            except StopIteration:
                self.done = True
            except PlanError as ex:
                self.note, self.done = ex, True
        return not self.done

    @property
    def message(self) -> str:
        return self.note.text(self.fmt)

    def finish(self) -> "CleanFold":
        while self.advance():
            pass
        return self

    def _try(self, size):
        """(uneven x, uneven y) for a board of this size (along x, along y) in the corner, or None."""
        q = copy.deepcopy(self.old)
        b = q["board"]
        b["w"], b["l"] = size[::-1] if b["turned"] else size
        b.update(dx=0.0, dy=0.0, left=0.0, front=0.0)
        q["cloth"]["res"] = self.grid
        self.tried += 1
        r = PlanRun(q, light=True).finish()
        return (q, uneven(r), float(r.packet.grid.H.numpy().max())) if r.ok else None

    def _go(self):
        steps = self.old["steps"]
        if any(s["kind"] == "line" for s in steps):
            raise PlanError("Clean fold does not work with drawn or angled folds: their lines do not move with the board.")
        at = next((i for i, s in enumerate(steps) if s["kind"] == "board"), None)
        if at is None:
            raise PlanError("Place the board first.")
        now = PlanRun(self.old, light=True).finish()
        if not now.ok:
            raise now.failed[1]
        yield
        uneven(now)
        high = float(now.packet.grid.H.numpy().max()) + 1.4 * now.packet.grid.th_cloth     # not thicker than now
        first = plan_res(self.old)
        s, found = self.old["sheet"], None
        # sizes are rounded to the grid, so a flap may only reach the edge exactly on a slightly finer one
        for r in [first] + [q for q in (0.8 * first, 0.6 * first, 0.5 * first)
                            if q >= 0.5 and s["w"] / q * s["l"] / q <= self.CELLS]:
            got = None
            for got in self._search(round(r, 3), steps[:at], high, self.reach if r == first else 0.08):
                yield
            if got and (found is None or got[1] < found[1]):
                found = got
            if found and found[1] == 0:
                break
        if found is None:
            raise PlanError("This plan does not fold with any board of a similar size.")
        q, left, size, r = found
        if left > 2 * r + 1e-6:
            raise PlanError(lambda fmt: f"No board within {self.reach:.0%} of this size gives full layers everywhere. "
                                        f"The best is {fmt(size[0])} x {fmt(size[1])}.")
        self.plan = q
        new, old = q["board"], self.old["board"]
        self.note = PlanError(lambda fmt: f"Board {fmt(new['w'])} x {fmt(new['l'])} at the front left corner "
                                          f"(was {fmt(old['w'])} x {fmt(old['l'])})."
                                          + (f" One layer still ends {fmt(left)} short." if left else ""))

    def _search(self, r: float, before: list, high: float, reach: float):
        """Best board on one grid size: yields None while searching, then (plan, leftover, size, grid)."""
        auto = r == round(plan_res(dict(self.old, cloth=dict(self.old["cloth"], res=0.0))), 3)
        self.grid = 0.0 if auto else r
        cloth = PlanRun(dict(self.old, cloth=dict(self.old["cloth"], res=self.grid), steps=before), light=True).finish()
        if not cloth.ok:
            raise cloth.failed[1]
        cloth = [cloth.packet.ext(k)[1] - cloth.packet.ext(k)[0] for k in (0, 1)]
        size = [max(1, round(v / r)) * r for v in board_size(self.old)]
        last = None
        for axis in (0, 1):
            start, best = size[axis], None
            n = int(reach * start / r)
            for d in sorted(range(-n, n + 1), key=abs):      # nearest size first
                size[axis] = start + d * r
                got = self._try(size) if r < size[axis] <= cloth[axis] + 1e-3 else None
                yield None
                if got is None:
                    continue
                rank = (got[2] > high, got[1][axis])
                if best is None or rank < best[0]:
                    best = rank, size[axis], got
                    if rank == (False, 0.0):
                        break
            if best is None:
                return
            size[axis], last = best[1], best
        yield last[2][0], max(last[2][1]), tuple(size), r


def sleeve_text(q: dict, fmt=mm_text) -> str:
    """What the sleeve does to the pack. q: SetPacket.sleeve."""
    if q["spare"] > 0:
        return f"The sleeve is loose: {fmt(round(q['spare']))} higher than the pack."
    t = f"The sleeve presses the pack from {fmt(round(q['before']))} to {fmt(q['height'])}. "
    if q["kpa"] <= 1.0:
        return t + "That takes only air out, a light hand is enough."
    return t + f"The layers themselves are squeezed, at roughly {q['kpa']:.0f} kPa."


def describe(s: dict, fmt=mm_text) -> str:
    """One readable line per step: used by the app, the CLI and the exports."""
    k = s["kind"]
    n = int(s.get("times", 1))
    rep = f", {n} times" if n > 1 else ""
    if k == "board":
        return "Place the board"
    if k == "place":
        return f"Place {run_name(s['run'])}"
    if k == "sleeve":
        return f"Put on the sleeve, {fmt(s['height'])} high inside"
    if k == "open":
        return "Open the last fold of the first run"
    if k == "press":
        return "Press the pile"
    if k == "close":
        return f"Close the {s['side']} end tight over the pile"
    if k == "half":
        return f"Fold in half, {s['side']} over {OPPOSITE[s['side']]}{rep}"
    if k == "edge":
        gap = f", {fmt(s['gap'])} gap" if abs(s["gap"]) > 1e-6 else ""
        return f"Fold {s['side']} flap over the board{gap}{rep}"
    if k == "flap":
        d = f"{s['depth']:g}%" if s["pct"] else fmt(s["depth"])
        return f"Fold {d} in from the {s['side']}{rep}"
    if k == "roll":
        return f"Roll the board to the {s['side']}{rep}"
    if k == "wrap":
        where = "sides" if s["axis"] == "x" else "ends"
        return f"{'Roll up' if s['method'] == 'roll' else 'Wrap'} the {where} to board size"
    if s["a"] is None or s["b"] is None:
        return "Fold along a drawn line"
    q = straight(s)
    if q:
        side = (("left", "right"), ("front", "back"))[q[0]][q[2]]
        return f"Fold {side} part over a drawn line"
    v = np.subtract(s["b"], s["a"])
    return f"Fold along a line at {math.degrees(math.atan2(v[1], v[0])) % 180:.0f}\u00b0"


# ------------------------------------------------------------------ three models on one plan
MODEL_NAMES = {"cad": "Exact fold", "cloth": "Cloth-like", "settle": "Newton cloth physics"}


SETTLE_POINTS = 25_000      # cloth points in the physics run: few enough to come to rest in about a minute
SETTLE_SECONDS = 150.0


def settle_start(pk: Packet) -> dict:
    """The folded packet the physics starts from. Bends must not cross, or the layers push each other apart."""
    if pk.free is not None:
        return pk.state()
    pk.grid.max_fix_iter = 0
    st = pk.grid.state()
    st["pos"] = join_bends(pk.grid, st["pos"]).astype(np.float32)
    return st


def compare(plan: dict, out_dir: str, models=("cad", "cloth", "settle"), log=lambda *_: None) -> dict:
    """Run the plan through each model. results.json is rewritten after every model, so another process can
    follow the progress; the final geometry of each goes to <model>.npz."""
    if kind_of(plan) != "flat":
        raise PlanError("The models can only be compared for a flat sheet.")
    os.makedirs(out_dir, exist_ok=True)
    res = {"rows": {}, "finished": False}

    def write():
        tmp = os.path.join(out_dir, "results.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
        for _ in range(50):      # Windows refuses the swap while the app is reading the old file
            try:
                os.replace(tmp, os.path.join(out_dir, "results.json"))
                return
            except PermissionError:
                time.sleep(0.05)
    for m in models:
        t0 = time.perf_counter()
        try:
            q = copy.deepcopy(plan)
            q["cloth"]["model"] = "cad" if m == "cad" else "cloth"
            run = PlanRun(q, light=m == "settle").finish()
            if run.error:
                raise PlanError(run.error[1])
            end, note = run.states[-1], ""
            if m == "settle":
                end = settle_start(run.packet)
                if end.get("board_pos") is None:
                    raise PlanError("The physics check needs the board in the packet.")
                from cloth_settle import settle_state
                nx, ny = run.shape
                end = settle_state(end, run.shape, end["board_shape"], run.params, press_kpa=run.params.press_kpa,
                                   stride=max(2, math.ceil(math.sqrt(nx * ny / SETTLE_POINTS) - 0.25)),
                                   excl_frac=0.9, steady_mm=0.1, max_seconds=SETTLE_SECONDS)
                info = end["settle_info"]
                if "unchanged" in info["notes"]:
                    raise PlanError("The physics run was not stable for this plan, so it has no result.")
                note = "" if info.get("settled") else "the cloth had not come to rest, so this size is approximate"
            else:
                from cloth_sim import bridge
                end = bridge(end, run.shape, float(end["th"][0]), run.params.board_t, run.params.res)
            x0, x1, y0, y1, h = end["bbox_extents_mm"]
            res["rows"][m] = {"bbox": [x1 - x0, y1 - y0, h], "note": note}
            np.savez(os.path.join(out_dir, f"{m}.npz"), pos=end["pos"], shape=run.shape,
                     board_shape=end["board_shape"], ext=end["bbox_extents_mm"],
                     **{k: end[k] for k in ("flat", "b_axis") if m != "settle" and k in end},
                     board_pos=np.zeros((0, 3)) if end.get("board_pos") is None else end["board_pos"])
        except Exception as ex:      # one model failing must not hide the others
            res["rows"][m] = {"error": str(ex) or type(ex).__name__}
        res["rows"][m]["seconds"] = round(time.perf_counter() - t0, 1)
        log(m, res["rows"][m])
        write()
    res["finished"] = True
    write()
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Fold a saved plan and print the size after every fold.")
    ap.add_argument("plan", nargs="?", help="plan .json (default: the reference video fold)")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--compare", metavar="DIR", help="run all three models and write results.json there")
    a = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    try:
        plan = load_plan(a.plan) if a.plan else default_plan()
    except PlanError as ex:
        print(ex, file=sys.stderr)
        return 2
    if a.compare:
        try:
            compare(plan, a.compare, log=lambda m, r: print(MODEL_NAMES[m], r, flush=True))
        except PlanError as ex:
            print(ex, file=sys.stderr)
            return 2
        return 0
    s = PlanRun(plan).finish().summary()
    if a.json:
        print(json.dumps(s, indent=2, ensure_ascii=False))
    else:
        for r in s["stages"]:
            b = r["bbox_mm"]
            print(f"{r['step']:>3}  {r['action']:<46}{b['x']:>8.1f} x {b['y']:>7.1f} x {r['height_mm']['shown']:>5.1f} mm")
        if s["error"]:
            print(f"Stopped at step {s['error']['step']}: {s['error']['message']}")
        else:
            b, h = s["bbox_mm"], s["height_mm"]
            print(f"\nFinished size: {b['x']:.1f} x {b['y']:.1f} x {h['shown']:.1f} mm")
            print(f"Height without air and wrinkles {h['flat']:.1f} mm, tallest point {h['max']:.1f} mm")
            if s["sleeve"]:
                print(sleeve_text(s["sleeve"]))
    return 0 if s["complete"] else 1


if __name__ == "__main__":
    sys.exit(main())
