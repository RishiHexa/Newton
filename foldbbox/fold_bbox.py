#!/usr/bin/env python3
"""
fold_bbox.py - parameters and fold PLAN for the sheet-around-board fold (CAD-style, no physics).

The geometry engine is NVIDIA Warp: fold_warp.py. This module holds:
  Params            all inputs (mm)
  plan_run(sim)     the fold sequence seen in the reference video
  CLI               prints the final bbox (runs fold_warp)

Fold plan (video):
  0. optional prefold halvings of the loose sheet               (prefold "x", "xy", ...)
  1. board laid on the sheet (centred, optional offset)
  2. side folds: flaps past the board's x-edges folded over it until cloth width == board width
  3. end folds: the short tail folded onto the board, then the board bundle ROLLED end over end
     along the strip (board turns over with the cloth)                      (roll="y")
  4. the board itself is folded in half with the bundle, across y            (board_fold="y")
Folds are flat (sheet-metal style): a fold mirrors everything on one side of a straight line.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass


@dataclass
class Params:
    sheet_w: float = 2280.0   # sheet size along x (side-fold axis), mm
    sheet_l: float = 2540.0   # sheet size along y (end-fold axis), mm
    cloth_t: float = 0.35     # single-layer thickness of the sheet (pressed), mm
    loft: float = 1.0         # multiplier on cloth_t for stacked layers (air, wrinkles). 1 = fully pressed
    board_w: float = 225.0    # board size along x, mm
    board_l: float = 420.0    # board size along y, mm
    board_t: float = 2.0      # board thickness, mm
    board_dx: float = 0.0     # board offset from the centre of the cloth footprint, mm
    board_dy: float = 0.0
    gap: float = 0.0          # fold lines sit this far outside the board edges, mm
    prefold: str = "x"        # halvings before the board is placed, e.g. "x", "xy", ""
    order: str = "xy"         # "xy": side folds then end folds (video)
    roll: str = "y"           # axes on which the board ROLLS over with the cloth ("" = board stays put)
    board_fold: str = "y"     # axes on which the board itself is folded in half at the end ("" = rigid board)
    res: float = 5.0          # grid cell size, mm (smaller = more exact, slower)
    bend_factor: float = 1.0  # bend size: hinge wraps the stack it folds over (1); 0 = ideal sharp crease
    # model: "cad"    = exact CAD/sheet-metal fold, no physics; overlaps are only checked and reported
    #        "cloth"  = CAD fold + 3D collision fix (layers pushed apart) + squash under the packing press
    #        "settle" = "cloth", then Newton VBD cloth physics settles/presses the final packet (cloth_settle.py)
    model: str = "cad"
    press_kpa: float = 3.0    # packing press on the packet, kPa ("cloth"/"settle"); ~3 = firm hand press
    loft_free: float = 2.0    # loose (unpressed) layer thickness / pressed thickness ("cloth"/"settle")


# ------------------------------------------------------------------ fold plan (engine-agnostic)
# `sim` provides: p, fold(axis, k, side), cell_extents() -> [(lo, hi), (lo, hi)], board_rect() -> [x0, x1, y0, y1]
def halve(sim, axis: int):
    lo, hi = sim.cell_extents()[axis]
    if hi - lo >= 2:
        sim.fold(axis, (lo + hi) // 2, ">")


def fold_to_board(sim, axis: int, max_folds: int = 500):
    """Fold everything sticking out past the board edges (+gap) over, until nothing sticks out."""
    g = round(sim.p.gap / sim.p.res)
    b = sim.board_rect()
    lo, hi = b[2 * axis] - g, b[2 * axis + 1] + g
    for _ in range(max_folds):
        e = sim.cell_extents()[axis]
        if e[1] > hi:
            sim.fold(axis, hi, ">")
        elif e[0] < lo:
            sim.fold(axis, lo, "<")
        else:
            return
    raise RuntimeError("fold_to_board did not converge")


def roll_to_board(sim, axis: int, max_folds: int = 500):
    """Fold the shorter tail onto the board, then ROLL the board bundle end over end along the strip.
    A last tail shorter than the board is folded onto the bundle instead of rolled onto."""
    g = round(sim.p.gap / sim.p.res)
    e, b = sim.cell_extents()[axis], sim.board_rect()
    lo, hi = b[2 * axis] - g, b[2 * axis + 1] + g
    up = (e[1] - hi) >= (lo - e[0])
    if up and e[0] < lo:
        sim.fold(axis, lo, "<")
    elif not up and e[1] > hi:
        sim.fold(axis, hi, ">")
    for _ in range(max_folds):
        b, e = sim.board_rect(), sim.cell_extents()[axis]
        L = b[2 * axis + 1] - b[2 * axis]
        lo, hi = b[2 * axis] - g, b[2 * axis + 1] + g
        if up and e[1] > hi:
            sim.fold(axis, hi, "<" if e[1] - hi >= L else ">")
        elif not up and e[0] < lo:
            sim.fold(axis, lo, ">" if lo - e[0] >= L else "<")
        else:
            break
    fold_to_board(sim, axis)


def fold_board_half(sim, axis: int):
    """Fold the whole bundle, board included, in half; the ends come out flush (align=True)."""
    e = sim.cell_extents()[axis]
    sim.fold(axis, (e[0] + e[1]) // 2, ">", align=True)


def plan_run(sim, folds=None):
    """prefold -> place board -> (auto plan | explicit folds). Calls sim.on_board_placed() after placing."""
    for c in sim.p.prefold.lower():
        if c in "xy":
            halve(sim, "xy".index(c))
    sim.place_board()
    sim.on_board_placed()
    if folds is None:
        for c in sim.p.order.lower():
            if c in "xy":
                (roll_to_board if c in sim.p.roll.lower() else fold_to_board)(sim, "xy".index(c))
        for c in sim.p.board_fold.lower():
            if c in "xy":
                fold_board_half(sim, "xy".index(c))
    else:
        for axis, line_mm, side in folds:
            sim.fold(axis, int(round(line_mm / sim.p.res)), side)


def compute_bbox(**kw) -> dict:
    from fold_warp import compute_bbox as warp_bbox
    return warp_bbox(**kw)


if __name__ == "__main__":
    from fold_warp import main as warp_main
    warp_main(sys.argv[1:])
