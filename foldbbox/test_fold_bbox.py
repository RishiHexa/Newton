"""Exact geometric checks of the Warp fold engine.
Run: python foldbbox/test_fold_bbox.py   (or python -m pytest foldbbox)"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from fold_bbox import Params  # noqa: E402
from fold_warp import compute_bbox, simulate_states  # noqa: E402

# ideal sharp creases (bend 0), rigid flat board, no prefold: results are exact by hand
BASE = dict(cloth_t=0.5, loft=1.0, board_w=200, board_l=300, board_t=3.0, res=5.0, bend_factor=0.0,
            prefold="", roll="", board_fold="")


def test_no_folds_when_sheet_equals_board():
    r = compute_bbox(sheet_w=200, sheet_l=300, **BASE)
    assert r["n_folds"] == 0
    assert r["bbox_mm"] == {"x": 200.0, "y": 300.0, "h": 3.5}


def test_double_width_gives_two_layers():
    r = compute_bbox(sheet_w=400, sheet_l=300, **BASE)
    assert r["layers_over_board_min_max"] == [2, 2]
    assert r["bbox_mm"] == {"x": 200.0, "y": 300.0, "h": 4.0}


def test_3x3_gives_nine_layers():
    r = compute_bbox(sheet_w=600, sheet_l=900, **BASE)
    assert r["layers_over_board_min_max"] == [9, 9]
    assert r["bbox_mm"] == {"x": 200.0, "y": 300.0, "h": 3.0 + 9 * 0.5}


def test_rolling_the_board_keeps_layers_and_puts_board_inside():
    S = simulate_states(Params(sheet_w=600, sheet_l=1500, **dict(BASE, roll="y")))
    r = S["result"]
    assert r["layers_over_board_min_max"] == [15, 15]
    assert r["bbox_mm"] == {"x": 200.0, "y": 300.0, "h": 3.0 + 15 * 0.5}
    assert any(f.get("board") == "rolls" for f in r["folds"])
    bz = S["end"]["board_pos"][:, 2]
    assert 0.2 * r["bbox_mm"]["h"] < bz.mean() < 0.8 * r["bbox_mm"]["h"]  # cloth on both faces


def test_board_folds_in_half():
    r = compute_bbox(sheet_w=600, sheet_l=900, **dict(BASE, board_fold="y"))
    assert r["folds"][-1].get("board") == "folds"
    # 9 layers doubled, board doubled; footprint halves along y
    assert r["bbox_mm"] == {"x": 200.0, "y": 150.0, "h": 2 * 3.0 + 18 * 0.5}


def test_video_case_bends_bulge_and_mesh_stays_connected():
    # video estimates: double sheet halved, 225 x 420 x 2 board rolled then folded in half
    p = Params(sheet_w=2280, sheet_l=2540, cloth_t=0.35, loft=1.0, board_w=225, board_l=420, board_t=2.0, res=5.0)
    S = simulate_states(p, all_stages=True)
    r = S["result"]
    assert r["folds"][-1].get("board") == "folds"
    assert 225 < r["bbox_mm"]["x"] < 240 and 210 < r["bbox_mm"]["y"] < 260 and 40 < r["bbox_mm"]["h"] < 52
    assert 0 < r["material_in_bends_pct"] < 25
    for st in S["stages"]:
        P = st["pos"].reshape(*S["shape"], 3)
        for ax in (0, 1):
            edge = np.linalg.norm(np.diff(P, axis=ax), axis=2)
            assert np.percentile(edge, 99.9) < 5 * p.res  # no tearing across folds


VIDEO = dict(sheet_w=2280, sheet_l=2540, cloth_t=0.35, loft=1.0, board_w=225, board_l=420, board_t=2.0, res=5.0)


def _column_overlaps(f):
    """Flat cells in one column whose [zb, zb+th] intervals overlap (cloth through cloth / board)."""
    ix, iy, w, zb, th = (getattr(f, k).numpy() for k in ("ix", "iy", "w", "zb", "th"))
    col = ix.astype(np.int64) * 1_000_000 + iy
    o = np.lexsort((zb, col))
    same = (col[o][1:] == col[o][:-1]) & (w[o][1:] == 1) & (w[o][:-1] == 1)
    gap = zb[o][1:] - (zb[o][:-1] + th[o][:-1])
    return int((same & (gap < -0.01)).sum())


def test_no_layer_passes_through_another_after_every_fold():
    # regression: folding the board bundle in half used to sink the flipped half 3.5 mm into the stack
    import warp as wp
    from fold_warp import WarpFold, plan_run
    wp.init()
    f = WarpFold(Params(**VIDEO))
    f.on_board_placed = lambda: None
    seen = []
    orig = f.fold

    def fold(*a, **k):
        orig(*a, **k)
        seen.append(_column_overlaps(f))
    f.fold = fold
    plan_run(f, None)
    assert seen and max(seen) == 0, seen
    assert f.folds[-1].get("board") == "folds" and f.folds[-1]["lift_mm"] > 0


def test_cloth_model_fixes_overlaps_and_keeps_bbox():
    cad = simulate_states(Params(**VIDEO))["result"]
    clo = simulate_states(Params(**dict(VIDEO, model="cloth", press_kpa=50.0)))["result"]
    c0, c1 = cad["collision"], clo["collision"]
    assert not c0["fixed"] and c1["fixed"]
    assert c1["overlaps_after"] < 0.2 * c0["overlaps_before"]
    assert c1["max_overlap_after_mm"] < 0.5 * c0["max_overlap_before_mm"]
    for k in "xyh":   # the fix is local: the packet size barely moves
        assert abs(clo["bbox_mm"][k] - cad["bbox_mm"][k]) < 2.0, (k, cad["bbox_mm"], clo["bbox_mm"])


def test_squash_under_press():
    from fold_warp import squash_factor
    assert squash_factor(Params(model="cad", press_kpa=0.0)) == 1.0          # CAD: no squash model
    assert abs(squash_factor(Params(model="cloth", press_kpa=0.0, loft_free=2.0)) - 2.0) < 1e-9   # loose
    assert squash_factor(Params(model="cloth", press_kpa=3.0, loft_free=2.0)) < 1.01             # pressed
    a = squash_factor(Params(model="cloth", press_kpa=0.5))
    b = squash_factor(Params(model="cloth", press_kpa=1.0))
    assert 1.0 < b < a < 2.0     # harder press -> thinner layers


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
