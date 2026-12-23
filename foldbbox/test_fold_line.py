"""Checks of the free-line (custom drawn) fold engine, fold_line.py.
Run: python foldbbox/test_fold_line.py   (or python -m pytest foldbbox)"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from fold_bbox import Params  # noqa: E402
from fold_line import LineFold, custom_fold_states, parse_lines, simulate_custom  # noqa: E402
from fold_warp import load_params_json, parse_folds, simulate_states  # noqa: E402

# ideal sharp creases (bend 0), flat rigid board, no prefold / auto plan extras
BASE = dict(cloth_t=0.5, loft=1.0, board_t=0.5, res=5.0, bend_factor=0.0, prefold="", roll="", board_fold="")


def axis_line(axis: str, mm: float, flip: str) -> dict:
    """fold_warp axis fold (x>690 ...) as a drawn line: vertical line upward, left = -x; horizontal
    line toward +x, left = +y."""
    if axis == "x":
        return {"a": [mm, 0.0], "b": [mm, 1.0], "flip": "R" if flip == ">" else "L"}
    return {"a": [0.0, mm], "b": [1.0, mm], "flip": "L" if flip == ">" else "R"}


def test_zero_custom_folds_reproduce_every_stage_bbox():
    p = Params(sheet_w=600, sheet_l=900, board_w=200, board_l=300, **BASE)
    S = simulate_states(p, all_stages=True)
    for st in S["stages"]:
        b = LineFold(st, S["shape"], p).state()["bbox_extents_mm"]
        assert np.allclose(b, st["bbox_extents_mm"], atol=1e-3), (b, st["bbox_extents_mm"])


def test_sharp_axis_folds_match_the_grid_engine_exactly():
    """bend 0: a drawn line along a grid line must give the same points and bbox as fold_warp."""
    p = Params(sheet_w=600, sheet_l=900, board_w=200, board_l=300, **BASE)
    spec = "x>400,x<200,y>600,y<300"
    G = simulate_states(p, folds=parse_folds(spec), all_stages=True)
    lines = [axis_line(t[0], float(t[2:]), t[1]) for t in spec.split(",")]
    C, _ = custom_fold_states(G["stages"][0], G["shape"], p, lines)
    for g, c in zip(G["stages"][1:], C):
        assert np.allclose(g["bbox_extents_mm"], c["bbox_extents_mm"], atol=1e-3)
        assert np.abs(g["pos"] - c["pos"]).max() < 1e-3
        assert np.abs(g["board_pos"] - c["board_pos"]).max() < 1e-3


def test_45_degree_fold_turns_a_strip_by_90_degrees():
    """Strip 1000 x 100, sharp fold on the 45 deg line (500,0)-(600,100), right end flipped: the end turns
    to run along +y. Exact: x 0..600, y 0..500, two cloth layers where it crosses itself."""
    p = Params(sheet_w=1000, sheet_l=100, board_w=100, board_l=100, board_dx=-450, **BASE)
    S = simulate_custom(p, 0, parse_lines("500,0,600,100,R"))
    r = S["custom_result"]
    assert r["bbox_mm"] == {"x": 600.0, "y": 500.0, "h": 1.0}, r["bbox_mm"]
    e = S["custom_end"]["bbox_extents_mm"]
    assert abs(e[0]) < 1e-3 and abs(e[2]) < 1e-3
    P = S["custom_end"]["pos"]
    # nothing is left on the flipped side of the line (x - y > 500), beyond the cell size
    assert (P[:, 0] - P[:, 1] > 500 + 5).sum() == 0
    # the crossing square 500..600 x 0..100 holds two layers: top at 2 * 0.5 mm
    sq = (P[:, 0] > 505) & (P[:, 0] < 595) & (P[:, 1] > 5) & (P[:, 1] < 95)
    assert abs(P[sq, 2].max() - 0.75) < 1e-4 and abs(P[sq, 2].min() - 0.25) < 1e-4


def test_video_plan_replayed_as_drawn_lines_matches_within_a_mm():
    """With real bends (bend 1) the drawn-line engine uses the exact allowance s (mm), fold_warp rounds it to
    whole cells: the bbox after every fold must still agree within 1 mm (height exactly)."""
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "video_estimates.json")
    if not os.path.exists(root):
        print("  (skipped: video_estimates.json not found)")
        return
    p = Params(**load_params_json(root))
    G = simulate_states(p, all_stages=True)
    lines = [axis_line(f["axis"], f["line_mm"], f["flip"]) for f in G["result"]["folds"]]
    C, recs = custom_fold_states(G["stages"][0], G["shape"], p, lines)
    for g, c, f, r in zip(G["stages"][1:], C, G["result"]["folds"], recs):
        gb, cb = g["bbox_extents_mm"], c["bbox_extents_mm"]
        assert abs((gb[1] - gb[0]) - (cb[1] - cb[0])) < 1.0
        assert abs((gb[3] - gb[2]) - (cb[3] - cb[2])) < 1.0
        assert abs(gb[4] - cb[4]) < 1e-3
        assert r.get("board") == f.get("board")


def test_line_that_misses_the_material_is_refused():
    p = Params(sheet_w=600, sheet_l=900, board_w=200, board_l=300, **BASE)
    for spec in ("700,0,700,10,R", "700,0,700,10,L"):   # right of the sheet: nothing / everything flips
        try:
            simulate_custom(p, 0, parse_lines(spec))
        except ValueError:
            continue
        raise AssertionError(f"{spec} should be refused")
    for bad in ("1,2,3,4", "1,2,1,2,L", "1,2,3,4,X"):
        try:
            simulate_custom(p, 0, parse_lines(bad))
        except ValueError:
            continue
        raise AssertionError(f"{bad} should be refused")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
