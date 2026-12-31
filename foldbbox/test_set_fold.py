"""Tests for pillowcases and sets: fitted_fold.Cases, set_fold.py, fold_plan.py. Run: python foldbbox/test_set_fold.py"""
import copy
import functools
import os
import sys

import numpy as np
import warp as wp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
wp.config.quiet = True
import fitted_fold as ff  # noqa: E402
import fold_plan as fp  # noqa: E402
import set_fold as sf  # noqa: E402
from test_fitted_fold import crossing  # noqa: E402


@functools.lru_cache
def saved(name):
    r = fp.PlanRun(fp.load_plan(os.path.join(fp.MY_RUNS, name + ".json"))).finish()
    assert r.ok, r.error
    return r


def set_of(steps):
    return fp.PlanRun(fp.normalise({"set": True, "steps": steps})).finish()


def place(run, **k):
    return dict(fp.new_step("place"), run=f"152tc-{run}.json", **k)


def test_a_pillowcase_is_a_bag_open_at_one_end():
    c = ff.Cases(480.0, 730.0, 2, 0.5)
    a = c.x[c.faces]
    area = 0.5 * np.linalg.norm(np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0]), axis=1).sum()
    assert abs(area / (4 * 480 * 730) - 1) < 0.001
    e = np.sort(np.concatenate([c.faces[:, [0, 1]], c.faces[:, [1, 2]], c.faces[:, [2, 0]]]), 1)
    e, n = np.unique(e, axis=0, return_counts=True)
    rim = c.x[e[n == 1]]                                # edges with cloth on one side only: the four hems
    assert n.max() == 2 and np.allclose(rim[..., 1], 730.0) and len(rim) == 4 * 96
    assert crossing(c.x, c.faces) == 0.0


def test_pillowcase_sizes():
    """The block has to fit on the flat sheet's strip and under the fitted sheet."""
    b = [s["bbox"] for s in saved("152tc-pillowcases").states]
    for got, want in zip(b, ((480, 730), (355, 730), (230, 730), (230, 487), (230, 243))):
        print("   ", [round(v, 1) for v in got], "want", want)
        assert all(abs(g - w) < 6 for g, w in zip(got, want))
    assert 12.6 - 0.5 < b[-1][2] < 18                   # 24 layers, 36 where the two sides overlap


def test_cases_are_checked():
    p = fp.load_plan(os.path.join(fp.MY_RUNS, "152tc-pillowcases.json"))
    for change, word in (({"cases": 9.0}, "At most 6"), ({"w": 20.0}, "between 100")):
        q = copy.deepcopy(p)
        q["sheet"].update(change)
        r = fp.PlanRun(q).finish()
        assert r.error and word in r.error[1], r.error
    q = copy.deepcopy(p)
    q["steps"] = [{"kind": "board"}]
    assert "no board" in fp.PlanRun(q).finish().error[1]


def test_the_set_is_the_three_blocks_in_the_strip():
    r = saved("152tc-set")
    pk, b = r.packet, [s["bbox"] for s in r.states]
    flat = saved("152tc-flat-sheet").bbox
    high = [saved(f"152tc-{n}").bbox[2] for n in ("flat-sheet", "pillowcases", "fitted-sheet")]
    assert pk.names == ["152TC flat sheet", "152TC pillowcases", "152TC fitted sheet"]
    assert abs(b[0][0] - flat[0]) < 0.5 and abs(b[0][2] - flat[2]) < 0.5
    assert abs(b[2][2] - sum(high)) < 3
    assert abs(b[3][2] - sum(high) - flat[2]) < 4
    end = pk.x[pk.item == 0]                            # the strip lies below, behind and above the others
    for k in (1, 2):
        q = pk.x[pk.item == k]
        assert end[:, 1].min() - 3 < q[:, 1].min() and q[:, 1].max() < end[:, 1].max() - 15
        assert end[:, 2].min() < q[:, 2].min() and q[:, 2].max() < end[:, 2].max()
    top = end[end[:, 2] > 0.5 * end[:, 2].max()]
    print("    set", [round(v, 1) for v in b[3]], "ends level within %.1f mm" % (top[:, 1].min() - end[:, 1].min()))
    assert abs(top[:, 1].min() - end[:, 1].min()) < 8


def test_a_fold_does_not_stretch_the_strip():
    r = saved("152tc-set")
    f = r.states[-1]["faces"][r.states[-1]["part"] == 0]
    e = np.unique(np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]]]), 1), axis=0)

    def length(s):
        return np.linalg.norm(s["pos"][e[:, 0]] - s["pos"][e[:, 1]], axis=1)
    a, b = length(r.states[-2]), length(r.states[-1])
    ratio = b.sum() / a.sum()
    print("    length after the fold / before: %.3f" % ratio)
    assert 0.95 < ratio < 1.05


def test_items_go_where_they_are_told():
    a, b, c = (set_of([place("flat-sheet"), place("pillowcases", at=at, turned=t)]).packet
               for at, t in (("front", False), ("middle", False), ("back", True)))
    for pk, want in ((a, 0.0), (b, 0.5), (c, 1.0)):
        y0, y1 = pk.ext(1)
        q = pk.x[pk.item == 1, 1]
        got = (q.min() - y0) / ((y1 - y0) - np.ptp(q))
        assert abs(got - want) < 0.02, (got, want)
    q = c.x[c.item == 1]
    assert np.ptp(q[:, 0]) > np.ptp(q[:, 1])            # turned: the long side lies across


def test_messages():
    for steps, word in (([], "Add the first run"), ([fp.new_step("half")], "Place a run before"),
                        ([fp.new_step("place")], "Choose the run"), ([dict(fp.new_step("place"), run="gone.json")], "not in My runs"),
                        ([place("set")], "is a set itself"),
                        ([place("flat-sheet"), place("pillowcases", at="middle"), fp.new_step("half")], "runs through"),
                        ([place("pillowcases"), dict(fp.new_step("flap"), depth=500.0)], "deeper"),
                        ([place("pillowcases"), {"kind": "board"}], "no board")):
        r = set_of(steps)
        assert r.error and word in r.error[1], (steps, r.error)
    r = fp.PlanRun(fp.normalise({"steps": [place("flat-sheet")]})).finish()
    assert "only be placed in a set" in r.error[1]


def test_older_files_still_mean_a_sheet():
    p = fp.normalise({"steps": [], "sheet": {"w": 1000, "l": 1000}})
    assert fp.kind_of(p) == "flat" and p["set"] is False
    assert fp.kind_of(fp.blank_plan(fp.load_plan(os.path.join(fp.MY_RUNS, "152tc-set.json")))) == "flat"


def test_soft_cloth():
    for name, most in (("152tc-pillowcases", 6.0), ("152tc-set", 4.0)):
        st = saved(name).states[-1]
        s = ff.MeshCloth(st, float(st["th"][0]))
        while not s.settled:
            s.step(10)
            s.check()
        e, x, exact = s.extents(), s.x.numpy(), st["bbox"]
        c = crossing(st["pos"], st["faces"]), crossing(x, st["faces"])
        print("    %s: %.0f x %.0f x %.1f (exact %.1f), %.1f s, crossing %.2f -> %.2f %%"
              % (name, e[1] - e[0], e[3] - e[2], e[4], exact[2], s.time, *c))
        assert np.isfinite(x).all() and x[:, 2].min() > 0 and s.speed < 1.0
        assert 0.55 * exact[2] < e[4] < exact[2] + 2.5         # creases stand up on a thin block
        assert abs(e[1] - e[0] - exact[0]) < 8 and abs(e[3] - e[2] - exact[1]) < 8
        assert c[0] < 3.0 and c[1] < most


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
