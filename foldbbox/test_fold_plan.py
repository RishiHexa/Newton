#!/usr/bin/env python3
"""Checks for the editable fold sequence (fold_plan.py).  python foldbbox/test_fold_plan.py [name part ...]"""
import copy
import json
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fold_plan as fp  # noqa: E402
from fold_bbox import Params  # noqa: E402
from fold_line import LineFold  # noqa: E402
from fold_warp import simulate_states  # noqa: E402


def plan(steps, sheet=(1000, 800, 1.0), board=(200, 300, 2.0), bend=0.0, res=10.0, **board_kw):
    d = fp.default_plan()
    d["sheet"] = dict(zip("wlt", map(float, sheet)))
    d["board"].update(dict(zip("wlt", map(float, board))), **board_kw)
    d["cloth"].update(bend=bend, res=res, press_flat=False)
    d["steps"] = [s if isinstance(s, dict) else {"kind": s} for s in steps]
    return fp.normalise(d)


def run(*a, **k):
    return fp.PlanRun(plan(*a, **k)).finish()


def fails(r, step, text):
    assert r.error and r.error[0] == step and text in r.error[1], r.error


def near(got, want, tol=0.05):
    assert np.allclose(got, want, atol=tol), (got, want)


def free_at_once(pl):
    """The same plan with every fold done by the free-line engine."""
    r = fp.PlanRun(pl)
    r.advance()
    pk = r.packet
    pk.free = LineFold(pk.grid.state(), pk.grid.shape, pk.p)
    return r.finish()


def test_reference_plan_equals_the_original_engine_after_every_fold():
    pl = fp.default_plan()
    pl["cloth"]["press_flat"] = False      # the original engine leaves the air in
    r = fp.PlanRun(pl).finish()
    S = simulate_states(Params(), all_stages=True)
    assert r.ok
    old = [s["bbox_extents_mm"] for s in S["stages"]]
    new = [s["bbox_extents_mm"] for s in r.states[2:]]      # after flat sheet + first halving = board placed
    assert len(old) == len(new)
    for a, b in zip(old, new):
        near(a, b, 1e-4)


def test_cloth_like_finish_equals_the_original_engine():
    pl = fp.default_plan()
    pl["cloth"].update(model="cloth", press_flat=False)
    r = fp.PlanRun(pl).finish()
    near(r.states[-1]["bbox_extents_mm"], simulate_states(Params(model="cloth"))["end"]["bbox_extents_mm"], 1e-3)
    assert r.states[-1]["collision"]["fixed"] and len(r.states) == 11


def test_pressing_leaves_no_air_and_keeps_the_sheet_whole():
    single = fp.default_plan()
    single["sheet"].update(w=1520.0, l=2280.0)
    del single["steps"][0]
    for pl, height in ((fp.default_plan(), 46.0), (single, 33.4)):
        r = fp.PlanRun(pl).finish()
        g = r.packet.grid
        ix, iy, zb, th, flat = (getattr(g, k).numpy() for k in ("ix", "iy", "zb", "th", "w"))
        m = flat == 1
        col = ix[m] * 100000 + iy[m]
        o = np.lexsort((zb[m], col))
        c, lo, t = col[o], zb[m][o], th[m][o]
        same = c[1:] == c[:-1]
        near(lo[1:][same], (lo + t)[:-1][same], 1e-2)          # every layer lies on the one below
        near(r.bbox[2], height, 0.06)
        near(r.bbox[2], max(np.bincount(np.unique(c, return_inverse=True)[1], t)), 0.05)
        P = r.states[-1]["pos"].reshape(*r.shape, 3)
        assert max(np.linalg.norm(np.diff(P, axis=a), axis=2).max() for a in (0, 1)) < 2.5 * r.params.res


def test_hand_computed_sharp_folds():
    r = run([{"kind": "half", "side": "right"}, {"kind": "half", "side": "front"}, "board"])
    near([s["bbox"] for s in r.states], [(1000, 800, 1), (500, 800, 2), (500, 400, 4), (500, 400, 6)])
    r = run([{"kind": "flap", "side": "left", "depth": 250}, {"kind": "flap", "side": "back", "depth": 25, "pct": True}])
    near([s["bbox"] for s in r.states][1:], [(750, 800, 2), (750, 600, 4)])
    r = run(["board", {"kind": "edge", "side": "right", "gap": 50}])
    near(r.bbox, (650, 800, 4))        # board 400..600, line at 650; flap 350 wide lies 300..650 over the board


def test_repeat_equals_separate_steps():
    f = {"kind": "flap", "side": "left", "depth": 100}
    near(run([dict(f, times=3)]).bbox, run([f, f, f]).bbox)
    near(run([dict(f, times=3)]).bbox, (700, 800, 4))    # rolled up: 1 + 3 layers on the last 100 mm


def test_roll_keeps_the_board_wrapped():
    r = run(["board", {"kind": "roll", "side": "back"}])
    assert r.states[-1]["rec"]["board"] == "rolls"
    z = r.states[-1]["board_pos"][:, 2]
    near([z.min(), z.max()], [2.0, 2.0])                 # cloth, board, cloth: the board turned over with it
    near(r.bbox[2], 4.0)


def test_board_is_level_on_uneven_cloth():
    for extra in ([], [{"kind": "line", "a": [450, 60], "b": [510, 0], "flip": "R"}]):   # grid / free engine
        r = run([{"kind": "flap", "side": "left", "depth": 450}] + extra + ["board"], dx=-150)
        assert r.ok, r.error
        assert np.ptp(r.states[-1]["board_pos"][:, 2]) < 1e-4
        near(r.bbox[2], 4.0)                             # 2 layers + board


def test_free_engine_agrees_with_grid_engine():
    for bend in (0.0, 1.0):
        steps = ["board", {"kind": "wrap", "axis": "x", "method": "fold"}, {"kind": "wrap", "axis": "y", "method": "roll"},
                 {"kind": "half", "side": "back"}]
        pl = plan(steps, sheet=(1000, 1500, 0.4), bend=bend, res=5.0)
        a, b = fp.PlanRun(pl).finish(), free_at_once(pl)
        assert a.ok and b.ok and len(a.states) == len(b.states), (a.error, b.error)
        for s, t in zip(a.states, b.states):
            near(s["bbox"], t["bbox"], 5.0 if bend else 0.05)    # bends: the grid engine rounds to whole cells


def test_any_angle_then_axis_folds():
    r = run(["board", {"kind": "line", "a": [900, 800], "b": [1000, 700], "flip": "L"}, {"kind": "half", "side": "right"}],
            res=5.0)
    assert r.ok, r.error
    assert r.states[2]["rec"]["flip"] == "L"
    near(r.states[2]["bbox"][:2], (1000, 800), 5.1)      # one corner folded in: the outline box stays
    near(r.bbox[0], 500, 5.1)
    new = run(["board", "line"])                         # a new line starts on the corner
    assert new.ok and new.plan["steps"][1]["a"], new.error


def test_drawn_straight_line_folds_like_the_other_straight_folds():
    """Drawn parallel to an edge, a line stays on the exact grid engine and equals a flap of the same depth."""
    for side, line in (("right", {"a": [700, 0], "b": [700, 800], "flip": "R"}),
                       ("left", {"a": [300, 0], "b": [300, 800], "flip": "L"}),
                       ("left", {"a": [300, 800], "b": [300, 0], "flip": "R"}),        # drawn the other way round
                       ("back", {"a": [0, 500], "b": [1000, 500], "flip": "L"}),
                       ("front", {"a": [0, 300], "b": [1000, 300], "flip": "R"})):
        a = run(["board", dict(line, kind="line"), {"kind": "wrap", "axis": "x", "method": "fold"}], bend=1.0)
        b = run(["board", {"kind": "flap", "side": side, "depth": 300}, {"kind": "wrap", "axis": "x", "method": "fold"}],
                bend=1.0)
        assert a.ok and b.ok and a.packet.free is None, (side, a.error, b.error)
        assert a.bbox == b.bbox and np.array_equal(a.states[-1]["pos"], b.states[-1]["pos"]), side
        assert side in fp.describe(dict(line, kind="line")), side


def test_hand_drawn_lines_are_tidied():
    box, board = (0, 1000, 0, 800), (400, 600, 250, 550)

    def snap(a, b, **k):
        return fp.snap_line(a, b, box, board, 10, 20, **k)
    assert snap((702, 5), (697, 790)) == ([700, 5], [700, 790])              # almost upright: upright, on the grid
    assert snap((-30, 409), (1040, 415)) == ([-30, 400], [1040, 400])        # near the middle of the cloth
    assert snap((588, 5), (590, 790))[0][0] == 600                           # near the board's edge
    assert snap((985, 510), (690, 790)) == ([985, 510], [690, 790])          # a real angle stays as drawn
    assert snap((8, 790), (990, 12)) == ([0, 800], [1000, 0])                # ends catch the corners
    a, b = snap((900, 800), (1005, 690), step15=True)
    assert abs((a[1] - b[1]) - (b[0] - a[0])) < 0.05                         # 45 degrees
    assert snap((5, 5), (5, 5)) is None
    assert fp.straight({"a": [0, 5], "b": [9, 6], "flip": "L"}) is None
    for r in (run(["board"]), run(["board", {"kind": "line", "a": [900, 800], "b": [1000, 700], "flip": "L"}])):
        cloth, b = fp.flat_box(r.states[1], 10.0)
        near(cloth, box)
        near(b, board)


def test_a_whole_run_of_drawn_folds_is_saved():
    """Blank run, three drawn lines (one angled) and the board: the file gives the same packet."""
    p = fp.blank_plan(plan(["board"]))
    assert p["steps"] == [] and fp.PlanRun(p).finish().ok
    p["steps"] = [{"kind": "line", "a": [500, 0], "b": [500, 800], "flip": "R"}, {"kind": "board"},
                  {"kind": "line", "a": [0, 600], "b": [500, 600], "flip": "L"},
                  {"kind": "line", "a": [400, 0], "b": [500, 100], "flip": "R"}]
    with tempfile.TemporaryDirectory() as d:
        fp.save_plan(p, os.path.join(d, "x.json"))
        q = fp.load_plan(os.path.join(d, "x.json"))
    a, b = fp.PlanRun(p).finish(), fp.PlanRun(q).finish()
    assert a.ok and a.bbox == b.bbox, (a.error, a.bbox, b.bbox)


def test_messages_name_the_step_and_keep_earlier_states():
    r = run([{"kind": "edge", "side": "left"}, "board"])
    fails(r, 0, "after 'Place the board'")
    assert len(r.states) == 1
    fails(run(["board", "board"]), -1, "only be placed once")
    fails(run(["board"], board=(1200, 300, 2)), 0, "only 1000 mm")
    fails(run(["board"], dx=500), 0, "over the right edge")
    fails(run(["board", {"kind": "half", "side": "right"}], foldable=False), 1, "rigid")
    fails(run(["board", {"kind": "flap", "side": "left", "depth": 1000}]), 1, "deeper")
    fails(run(["board", {"kind": "line", "a": [0, 900], "b": [900, 900], "flip": "L"}]), 1, "does not cross")
    fails(run(["board", {"kind": "line", "a": [5, 5], "b": [5, 5], "flip": "L"}]), 1, "same")
    fails(run([], sheet=(0, 800, 1)), -1, "Sheet width")
    r = run(["board", {"kind": "wrap", "axis": "x", "method": "fold"}, {"kind": "wrap", "axis": "x", "method": "fold"}])
    fails(r, 2, "nothing to wrap")
    assert len(r.states) >= 3


def test_board_is_turned_and_rounding_is_reported():
    near(run(["board"], board=(200, 300, 2), turned=True).states[-1]["board_shape"], (30, 20))
    n = fp.rounding_notes(plan([], board=(203, 300, 2)))
    assert n == [("board width", 203.0, 200.0)], n
    assert fp.auto_res(2280, 2540) == 5.0 and fp.auto_res(450, 450) == 1.0


def test_files_round_trip_and_bad_files_are_refused():
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, "p.json")
        p = plan(["board", {"kind": "line", "a": [1, 2], "b": [3, 4], "flip": "R"}, {"kind": "roll", "side": "left"}])
        fp.save_plan(p, f)
        assert fp.load_plan(f) == p
        for bad in ("[]", "{", '{"steps":[{"kind":"spin"}]}', '{"steps":[{"kind":"half","side":"up"}]}',
                    '{"steps":[{"kind":"line","a":["x",1],"b":[0,0]}]}', '{"steps":[],"sheet":{"w":"wide"}}',
                    '{"steps":[],"sheet":[1]}'):
            open(f, "w").write(bad)
            try:
                fp.load_plan(f)
            except fp.PlanError:
                continue
            raise AssertionError(f"accepted {bad}")
    old = copy.deepcopy(fp.default_plan())
    del old["cloth"], old["board"]["foldable"]
    assert fp.normalise(old) == fp.normalise(fp.default_plan())


def test_clean_fold_leaves_no_part_layers():
    for name in ("reference-video", "single-sheet-no-prefold"):
        pl = fp.load_plan(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "plans", name + ".json"))
        before = fp.PlanRun(pl).finish()
        c = fp.CleanFold(pl).finish()
        assert c.plan, c.message
        r = fp.PlanRun(c.plan).finish()
        print("   ", name, fp.uneven(before), "->", fp.uneven(r), c.message, [round(v, 1) for v in r.bbox], c.tried)
        assert r.ok and max(fp.uneven(r)) <= 2 * r.params.res < max(fp.uneven(before))
    c = fp.CleanFold(plan(["board", "line"])).finish()
    assert c.plan is None and "angled" in c.message


def test_start_plan_is_clean_and_survives_other_sizes():
    st = fp.normalise(fp.start_plan())
    r = fp.PlanRun(st).finish()
    print('   ', [round(v, 1) for v in r.bbox], fp.uneven(r))
    assert abs(r.bbox[2] - 46.0) < 0.1 and max(fp.uneven(r)) == 0 and fp.normalise(st) == st
    for sheet in ((1520, 2280), (2290, 2670), (2740, 2740)):
        for board in ((225, 400), (300, 420), (180, 300)):
            q = copy.deepcopy(st)
            q["sheet"].update(w=float(sheet[0]), l=float(sheet[1]))
            q["board"].update(w=float(board[0]), l=float(board[1]))
            r = fp.PlanRun(q, light=True).finish()
            assert r.ok, (sheet, board, r.error)
    r = run(["board"], left=100, front=50)
    near(r.states[-1]["board_pos"].min(0)[:2], (105, 55))       # first cell centre, 10 mm cells


def test_thicker_board_never_gives_a_lower_packet():
    """A thinner board uses less cloth in the bends. The spare strip must be eased in, not folded as a lump."""
    high = []
    for t in (0.4, 1.0, 2.0, 3.0, 4.0):
        q = fp.start_plan()
        q["board"]["t"] = t
        r = fp.PlanRun(q, light=True).finish()
        assert r.ok and max(fp.uneven(r)) == 0, (t, fp.uneven(r))
        assert all(abs(e) <= fp.EASE_MM for e in r.packet.eased)
        high.append(float(r.packet.grid.H.numpy().max()))
    near(high, [42.0 + 2 * t for t in (0.4, 1.0, 2.0, 3.0, 4.0)], 0.05)


def test_newton_comes_to_rest_near_the_exact_height():
    """Layers that start too close on the coarse physics mesh used to push the packet up for ever."""
    q = fp.start_plan()
    q["sheet"].update(w=1140.0, l=850.0)
    q["cloth"]["res"] = 5.0
    with tempfile.TemporaryDirectory() as d:
        rows = fp.compare(q, d, models=("cad", "settle"))["rows"]
    print("   ", rows)
    assert rows["settle"]["note"] == "", rows      # empty = it came to rest
    assert abs(rows["settle"]["bbox"][2] - rows["cad"]["bbox"][2]) < 0.6, rows


def test_ready_made_runs():
    size = {}
    for i, (name, make, _) in enumerate(fp.RUNS):
        r = fp.PlanRun(fp.normalise(make())).finish()
        assert r.ok and fp.run_of(make()) == i, (name, r.error)
        size[name] = [round(v, 1) for v in r.bbox]
        print("   ", name, size[name], fp.uneven(r))
        if name != "Real run":
            assert max(fp.uneven(r)) == 0, name
        else:       # the ranges measured in the video, and its three end folds
            assert all(a <= v <= b for v, (a, b) in zip(r.bbox, ((210, 270), (240, 320), (35, 55)))), r.bbox
            assert sum(s["rec"] is not None and s["step"] > 3 for s in r.states) == 3
    q = fp.start_plan()
    q["name"] = "renamed"
    assert fp.run_of(q) == 0
    q["board"]["t"] = 3.0
    assert fp.run_of(q) is None


def test_every_template_folds():
    for name, steps in fp.TEMPLATES.items():
        r = fp.PlanRun(dict(fp.default_plan(), steps=copy.deepcopy(steps))).finish()
        assert r.ok, (name, r.error)
        json.dumps(r.summary())
        print("   ", name, [round(v, 1) for v in r.bbox])


def test_packet_has_no_step_or_slope():
    """Pressing must not drop the outer flat cells through a rounded edge under them."""
    r = fp.PlanRun(fp.start_plan()).finish()
    nx, ny = map(int, r.shape)
    st = r.states[-1]
    z = np.asarray(st["pos"])[:, 2].reshape(nx, ny)
    f = np.asarray(st["flat"])[:nx * ny].reshape(nx, ny) == 1
    drop = max(float(np.abs(np.diff(z, axis=0))[f[1:] & f[:-1]].max()),
               float(np.abs(np.diff(z, axis=1))[f[:, 1:] & f[:, :-1]].max()))
    assert drop < 1.0, drop


def _settle(r, k=-1):
    import cloth_sim
    st, p = r.states[k], r.params
    s = cloth_sim.ClothSim(st, r.shape, float(st["th"][0]), p.board_t, p.res)
    before = s.extents()[4]
    while not s.settled:
        s.step()
        s.check()
    e = s.extents()
    assert np.isfinite(s.x.numpy()).all() and s.time < 6, s.time
    return before, (e[1] - e[0], e[3] - e[2], e[4])


def test_live_cloth_settles_to_the_fold():
    """The button "Turn into cloth": starts loose, comes to rest a little above the exact size, never below it."""
    for name, make, *_ in fp.RUNS:
        r = fp.PlanRun(fp.normalise(make())).finish()
        before, size = _settle(r)
        print("   ", name, round(before, 1), "->", [round(v, 1) for v in size], "exact", [round(v, 1) for v in r.bbox])
        assert before > 1.3 * r.bbox[2], before
        assert all(-0.2 < a - b < 3.5 for a, b in zip(size, r.bbox)), (name, size, r.bbox)


def test_live_cloth_bridges_a_hollow():
    """In the real run the end flaps leave a gap. Cloth on top spans it and the board stays straight."""
    import cloth_sim
    r = fp.PlanRun(fp.normalise(fp.video_plan())).finish()
    st, p = r.states[-1], r.params
    s = cloth_sim.ClothSim(st, r.shape, float(st["th"][0]), p.board_t, p.res)
    while not s.settled:
        s.step()
        s.check()
    X, f = s.x.numpy()[:s.nc].reshape(*s.shape, 3), s.flat
    ok = f[:, 1:] & f[:, :-1]
    step = [float(np.percentile(np.abs(np.diff(q.reshape(X.shape)[..., 2], axis=1))[ok], 99.9))
            for q in (s.exact[:s.nc], X)]
    print("    steepest step", step, "stretch", s.stretch(s.exact), s.stretch())
    assert step[1] < 0.5 * step[0] and s.stretch() < 0.5 * s.stretch(s.exact), step
    Z, part = s.x.numpy()[s.nc:], s.p_id.numpy()
    for q in range(s.np_):
        P = Z[s.p_ids.numpy()[part == q] - s.nc]
        A = np.c_[np.ones(len(P)), P[:, :2] - P[:, :2].mean(0)]
        assert np.abs(A @ np.linalg.lstsq(A, P[:, 2], rcond=None)[0] - P[:, 2]).max() < 1.0, q


def test_exact_view_bridges_without_changing_the_size():
    from cloth_sim import bridge
    for name, make, *_ in fp.RUNS:
        r = fp.PlanRun(fp.normalise(make())).finish()
        p, n = r.params, int(np.prod(r.shape))
        for k, st in enumerate(r.states):
            t = float(st["th"][0])
            b = bridge(st, r.shape, t, p.board_t, p.res)
            if b is st:
                continue
            P, Q = np.asarray(st["pos"]), np.asarray(b["pos"])
            f = np.asarray(st["flat"])[:n].reshape(r.shape) == 1
            ok = f[:, 1:] & f[:, :-1]
            steep = [float(np.abs(np.diff(q[:, 2].reshape(r.shape), axis=1))[ok].max()) for q in (P, Q)]
            top = Q[:, 2].max() + t / 2
            print("   ", name, k, "steepest step", np.round(steep, 1), "top", round(float(top), 2), "size", st["bbox_extents_mm"][4])
            assert np.allclose(P[:, :2], Q[:, :2]) and np.isfinite(Q).all()
            assert abs(top - st["bbox_extents_mm"][4]) < 0.5 and b["bbox_extents_mm"] is st["bbox_extents_mm"]
            assert steep[1] <= steep[0] + 0.1
            if name == "Real run" and k == len(r.states) - 1:
                assert steep[1] < 0.5 * steep[0]


def crossings(Q, res, deep, lines=12):
    """How often two pieces of the drawn cloth Q (nx, ny, 3) cross by more than `deep` mm, in cuts along both axes."""
    def off(a, b, c):       # distance of c from the line a-b
        d = b - a
        return (d[..., 0] * (c[..., 1] - a[..., 1]) - d[..., 1] * (c[..., 0] - a[..., 0])) / \
            np.maximum(np.hypot(d[..., 0], d[..., 1]), 1e-9)
    total = 0
    for ax in (0, 1):
        P = np.moveaxis(Q, ax, 0)
        o = P[..., 1 - ax]
        level, same = np.median(o, axis=0), np.ptp(o, axis=0) < 0.6 * res
        c = np.flatnonzero(same)
        for Y in np.linspace(level.min(), level.max(), lines + 2)[1:-1]:
            Y = level[c[np.argmin(np.abs(level[c] - Y))]]
            js = np.flatnonzero((np.abs(level - Y) < 0.12 * res) & same)
            A, B = (np.concatenate([q[:, j][:, [ax, 2]] for j in js]) for q in (P[:-1], P[1:]))
            who = np.concatenate([np.arange(len(P) - 1) + 10 ** 6 * k for k in range(len(js))])
            s = np.argsort(np.minimum(A, B)[:, 0])
            A, B, who = A[s], B[s], who[s]
            lo, hi = np.minimum(A, B), np.maximum(A, B)
            end = np.searchsorted(lo[:, 0], hi[:, 0], "right")
            for i in range(len(A)):
                k = np.arange(i + 1, end[i])
                k = k[(lo[k, 1] < hi[i, 1]) & (hi[k, 1] > lo[i, 1]) & (np.abs(who[k] - who[i]) > 2)]
                a, b = off(A[i], B[i], A[k]), off(A[i], B[i], B[k])
                c_, d = off(A[k], B[k], A[i]), off(A[k], B[k], B[i])
                total += int(((a * b < 0) & (c_ * d < 0) & (np.minimum(abs(a), abs(b)) > deep)
                              & (np.minimum(abs(c_), abs(d)) > deep)).sum())
    return total


def _no_crossings(cases):
    import cloth_sim
    import fold_planner as app
    for name, plan_, model in cases:
        plan_["cloth"]["model"] = model
        r = fp.PlanRun(fp.normalise(plan_)).finish()
        st, p = r.states[-1], r.params
        t = float(st["th"][0])
        st = cloth_sim.bridge(st, r.shape, t, p.board_t, p.res)
        size = st["bbox_extents_mm"]
        still = app.Geo(st, r.shape, p.board_t, t, p.res)
        live = app.LiveGeo(st, r.shape, p.board_t, t, p.res)
        n = live.sheet.n
        V = still.cloth.numpy()
        exact = 500.0 * (V[:n] + V[n:2 * n]).reshape(*live.sheet.dim, 3)
        while not live.sim.settled:
            live.advance()
        found = [crossings(q, p.res, 0.25 * t) for q in (exact, 1000.0 * live.sheet.mid.numpy())]
        ends = [exact[..., 0].min(), exact[..., 0].max(), exact[..., 1].min(), exact[..., 1].max()]
        print("   ", name, model, "crossings exact, live", found, "edge to size", np.round(np.subtract(ends, size[:4]), 1))
        assert max(found) <= 5 and np.abs(np.subtract(ends, size[:4])).max() < 1.0, name


def test_layers_do_not_cross_single_sheet():
    """The single sheet and rigid board that once showed it, both methods."""
    q = fp.video_plan()
    q["sheet"].update(w=1520.0, l=2280.0)
    q["board"].update(dx=267.5, dy=0.0, foldable=False)
    _no_crossings([("single", q, "cloth"), ("single", q, "cad")])


def test_layers_do_not_cross_video():
    _no_crossings([("video", fp.video_plan(), "cloth"), ("video", fp.video_plan(), "cad")])


def test_layers_do_not_cross_best_and_centred():
    _no_crossings([("best", fp.start_plan(), "cad"), ("centred", fp.centred_plan(), "cad")])


def test_elastic_cloth_hangs_down_sooner():
    """Cloth over the edge of a 20 mm block."""
    import cloth_sim
    h, ny = 5.0, 40
    X, Y = np.meshgrid((np.arange(120) + 0.5) * h, (np.arange(ny) + 0.5) * h, indexing="ij")
    P = np.stack([X, Y, np.where(X < 200, 20.2, 0.2)], -1).reshape(-1, 3)
    B = np.stack([X[:40], Y[:40], np.full((40, ny), 10.0)], -1).reshape(-1, 3)
    st = dict(pos=P, board_pos=B, board_shape=(40, ny), flat=np.ones(len(P) + len(B), int))
    out = []
    for e in (0.0, 5.0, 30.0):
        s = cloth_sim.ClothSim(st, (120, ny), 0.4, 20.0, h, elasticity=e, crease=0.0, drift=0.0, loose=0.0)
        _rest(s)
        z = s.x.numpy()[:s.nc, 2].reshape(120, ny)[:, 20]
        out.append(float(X[np.flatnonzero(z < 1.0)[0], 0] - 200))
    print("    reaches the table after", out, "mm at 0, 5, 30 %")
    assert out[0] > out[1] + 5 > out[2] + 20


def _live(r, **kw):
    import cloth_sim
    st, p = r.states[-1], r.params
    t = float(st["th"][0])
    return cloth_sim.ClothSim(cloth_sim.bridge(st, r.shape, t, p.board_t, p.res), r.shape, t, p.board_t, p.res, **kw)


def _rest(s):
    while not s.settled:
        s.step()
        s.check()
    return s.extents()[4]


def test_wrinkle_height_shows_in_the_packet():
    r = fp.PlanRun(fp.normalise(fp.video_plan())).finish()
    h = [_rest(_live(r, crease=q)) for q in (0.0, 1.6, 8.0)]
    print("    height at wrinkles of 0, 1.6, 8 mm:", np.round(h, 1))
    assert h[0] + 0.5 < h[1] < h[2] - 4


def test_elastic_cloth_shrinks_back():
    """Free ends go back by the elastic share, wrapped cloth stays stretched and thin, the board keeps its size."""
    r = fp.PlanRun(fp.normalise(fp.start_plan())).finish()
    ends, high = [], []
    for e in (0.0, 5.0, 20.0):
        s = _live(r, elasticity=e, crease=0.0, drift=0.0)
        high.append(_rest(s))
        X = s.x.numpy()[:s.nc].reshape(*s.shape, 3)
        size = s.extents()
        cut = np.r_[X[0, :, 0], X[-1, :, 0]]
        edge = min(abs(np.median(cut) - size[0]), abs(np.median(cut) - size[1]))
        ends.append(float(edge))
        print("   ", e, "% height", round(high[-1], 1), "sheet end to packet edge", round(edge, 1),
              "size", round(size[1] - size[0], 1), round(size[3] - size[2], 1))
        assert np.isfinite(X).all() and abs(size[1] - size[0] - 227.8) < 3 and abs(size[3] - size[2] - 220.2) < 3
    assert high[0] > high[1] + 0.3 > high[2] + 1.0
    assert ends[0] + 4 < ends[1] < ends[2] - 10


def test_press_thins_the_cloth_and_it_springs_back():
    r = fp.PlanRun(fp.normalise(fp.video_plan())).finish()
    s = _live(r, soft=0.3)
    h = [_rest(s)]
    for kpa in (5.0, 20.0, 1.0, 0.0):
        s.set_press(kpa)
        h.append(_rest(s))
    print("    height at 1, 5, 20, back to 1, 0 kPa:", np.round(h, 1))
    assert h[0] > h[1] + 2 > h[2] + 3 and h[2] + 2 < h[3] < h[0] - 0.5 and h[4] > h[3] + 5
    assert h[2] > r.states[-1]["bbox_extents_mm"][4] * 0.7          # the fibre itself does not go away
    hard = _live(r, soft=0.0)
    a = _rest(hard)
    hard.set_press(20.0)
    assert a - 3 < _rest(hard) <= a


def test_live_cloth_at_any_step():
    """Flat sheet, half-folded sheet and angled folds."""
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    angled = fp.PlanRun(fp.load_plan(os.path.join(here, "plans", "angled-corners.json"))).finish()
    start = fp.PlanRun(fp.start_plan()).finish()
    for r, ks in ((start, (0, 1, 2, 5)), (angled, range(len(angled.states)))):
        for k in ks:
            _, size = _settle(r, k)
            exact = r.states[k]["bbox"]
            print("   ", k, [round(v, 1) for v in size], "exact", [round(v, 1) for v in exact])
            assert all(abs(a - b) < 5 for a, b in zip(size, exact)) and size[2] > exact[2] - 0.2, (k, size, exact)


def test_messages_in_other_units():
    """A message is put into words when it is read, so it follows the unit shown without folding again."""
    unit = [25.4, "in"]
    r = fp.PlanRun(plan(["board"], board=(1200, 300, 2)), fmt=lambda v: f"{v / unit[0]:.2f} {unit[1]}").finish()
    assert "47.24 in" in r.error[1] and "39.37 in" in r.error[1], r.error
    unit[:] = 10.0, "cm"
    assert "120.00 cm" in r.error[1] and "120.00 cm" in r.summary()["error"]["message"]
    assert "1200 mm" in str(r.failed[1])


def test_shown_height_is_the_average_of_flat_and_tallest():
    def run(loft, line=False):
        p = fp.default_plan()
        p["cloth"]["loft"] = loft
        if line:
            p["steps"] = [{"kind": "half", "side": "right"}, dict(fp.new_step("line"), a=[700.0, 2540.0], b=[1140.0, 2100.0], flip="L")]
        r = fp.PlanRun(fp.normalise(p)).finish()
        assert r.ok, r.error
        return r
    for line, tol in ((False, 0.05), (True, 0.1)):
        flat, loose = run(1.0, line), run(1.5, line)
        for a, b in zip(flat.states, loose.states):
            assert abs(b["flat_h"] - a["bbox"][2]) < tol, (line, b["flat_h"], a["bbox"])    # looseness takes no part in it
            assert b["shown"][:2] == b["bbox"][:2]
            assert abs(b["shown"][2] - 0.5 * (b["flat_h"] + b["bbox"][2])) < 1e-9
        assert loose.bbox[2] > loose.shown[2] > loose.states[-1]["flat_h"]
    q = loose.summary()
    assert q["bbox_mm"]["h"] == round(loose.bbox[2], 1) == q["height_mm"]["max"]
    assert q["height_mm"]["shown"] == round(loose.shown[2], 1) == q["stages"][-1]["height_mm"]["shown"]


if __name__ == "__main__":
    want, bad = sys.argv[1:], 0
    for n, f in list(globals().items()):
        if n.startswith("test_") and (not want or any(w in n for w in want)):
            try:
                f()
                print("ok", n)
            except Exception as ex:
                bad += 1
                print("FAIL", n, type(ex).__name__, ex)
    sys.exit(bad)
