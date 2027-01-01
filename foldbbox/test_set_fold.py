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


@functools.lru_cache
def bare_set():
    """The set of the video, without a sleeve."""
    p = fp.load_plan(os.path.join(fp.MY_RUNS, "152tc-set.json"))
    assert all(s["kind"] != "sleeve" for s in p["steps"])
    r = fp.PlanRun(p).finish()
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
    r = bare_set()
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
    r = bare_set()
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
        st = (bare_set() if name == "152tc-set" else saved(name)).states[-1]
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


def sleeved(**k):
    p = copy.deepcopy(bare_set().plan)
    p["steps"].append(dict(fp.new_step("sleeve"), **k))
    return fp.PlanRun(p).finish()


def test_the_sleeve_presses_the_pack():
    a, b = bare_set().bbox, sleeved(height=80.0)
    q = b.states[-1]["sleeve"]
    print("    %.1f -> %.1f mm, layers alone %.1f mm, %.1f kPa" % (a[2], b.bbox[2], q["solid"], q["kpa"]))
    assert abs(b.bbox[2] - 80.6) < 0.01 and abs(b.bbox[0] - a[0] - 0.6) < 0.01 and abs(b.bbox[1] - a[1]) < 0.01
    z0, z1 = bare_set().packet.x[:, 2], b.packet.x[:, 2]
    k = np.argsort(z0, kind="stable")
    assert (np.diff(z1[k]) >= 0).all() and z1.max() < 80.3      # nothing changes places, all of it is inside
    assert 65 < q["solid"] < 85                                 # 96 + 24 + 82 layers of 0.35 mm, two 2 mm boards
    s = b.summary()
    assert s["complete"] and s["sleeve"]["height"] == 80.0 and s["folds"] == 1


def test_a_loose_sleeve_presses_nothing():
    a, r = bare_set().bbox, sleeved(height=200.0)
    assert r.ok and abs(r.bbox[2] - a[2] - 0.6) < 0.01 and r.states[-1]["sleeve"]["spare"] > 50
    assert "loose" in fp.sleeve_text(r.states[-1]["sleeve"])


def test_pressure_is_the_inverse_of_the_cloth_model():
    import cloth_sim as cs
    for kpa in (2.0, 5.0, 20.0):
        thin = 0.7 + 0.3 * ((cs.REF_KPA + 0.02) / (kpa + 0.02)) ** (1.0 / 3.0)     # cloth_sim.thin
        assert abs(sf.press_needed(4.0 + 70.0 * thin, 70.0, 4.0, 0.3) - kpa) < 1e-6
    assert sf.press_needed(75.0, 70.0, 4.0, 0.3) == 0.0
    assert sf.press_needed(52.0, 70.0, 4.0, 0.3) is None and sf.press_needed(60.0, 70.0, 4.0, 0.0) is None
    need = [sleeved(height=h).states[-1]["sleeve"]["kpa"] for h in (90.0, 72.0, 66.0)]
    print("    kPa at 90, 72, 66 mm:", [round(v, 1) for v in need])
    assert need[0] <= need[1] < need[2]


def test_sleeve_messages():
    for change, word in (({"height": 40.0}, "too low"), ({"height": 0.0}, "at least"), ({"band": -5.0}, "at least"),
                         ({"paper": 9.0}, "between 0 and 5")):
        r = sleeved(**change)
        assert r.error and word in r.error[1] and r.error[0] == 4, (change, r.error)
        assert abs(r.bbox[2] - bare_set().bbox[2]) < 0.01       # the pack before it stays on screen
    r = set_of([place("pillowcases"), fp.new_step("sleeve"), fp.new_step("half")])
    assert "goes on last" in r.error[1] and r.error[0] == 2
    assert "Place a run before" in set_of([fp.new_step("sleeve")]).error[1]
    r = fp.PlanRun(fp.normalise({"steps": [fp.new_step("sleeve")]})).finish()
    assert "only go on a set" in r.error[1]


def test_soft_cloth_stays_in_the_sleeve():
    st = sleeved(height=80.0).states[-1]
    s = ff.MeshCloth(st, float(st["th"][0]), soft=0.3)
    while not s.settled:
        s.step(10)
        s.check()
    x, e = s.x.numpy(), s.extents()
    c = crossing(x, st["faces"])
    print("    %.1f x %.1f x %.1f, %.0f %% of the layer height left, %.1f s, crossing %.2f %%"
          % (e[1] - e[0], e[3] - e[2], e[4], 100 * s.air, s.time, c))
    assert np.isfinite(x).all() and x[:, 2].min() > -0.01
    assert 76.0 < e[4] < 81.5 and c < 4.0 and s.speed < 1.0
    assert abs(e[1] - e[0] - st["bbox"][0]) < 8 and abs(e[3] - e[2] - st["bbox"][1]) < 8


def test_the_end_is_opened_and_closed_around_the_pile():
    """300TC: one end of the strip is opened, the pile goes on it, that end goes over it, then the folded end."""
    r = saved("300tc-set")
    pk, st, flat = r.packet, r.states, saved("300tc-flat-sheet")
    pile = pk.x[pk.item > 0]
    print("    set", [round(v, 1) for v in r.bbox], "pile %.1f long" % np.ptp(pile[:, 1]))
    assert np.allclose(st[1]["bbox"], flat.states[-2]["bbox"], atol=2.6)        # the sheet before that fold; raw edges end half a 5 mm cell earlier
    k = pk.item > 0                                                # the items keep their shape: moved, not pressed
    assert np.allclose(st[-1]["pos"][k], st[3]["pos"][k])
    thin, thick = (float(np.ptp(q[:, 2])) for q in (st[1]["pos"][st[1]["pos"][:, 1] < 300], st[1]["pos"]))
    assert 0 < r.bbox[1] - np.ptp(pile[:, 1]) - thin - thick < 15  # no loop of air at the ends
    assert crossing(st[-1]["pos"], st[-1]["faces"]) < 3.0
    f = st[-1]["faces"][st[-1]["part"] == 0]
    e = np.unique(np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]]]), 1), axis=0)
    a, b = (np.linalg.norm(s["pos"][e[:, 0]] - s["pos"][e[:, 1]], axis=1).sum() for s in (st[3], st[-1]))
    assert abs(b / a - 1) < 0.01                                   # the strip is not stretched


def test_natural_drape_lets_the_air_out():
    st = saved("300tc-set").states[-1]
    high = []
    for drape in (False, True):
        s = ff.MeshCloth(st, float(st["th"][0]), soft=0.3, drape=drape)
        while not s.settled:
            s.step(10)
            s.check()
        e, x = s.extents(), s.x.numpy()
        c = crossing(x, st["faces"])
        print("    drape %s: %.1f x %.1f x %.1f, crossing %.2f %%" % (drape, e[1] - e[0], e[3] - e[2], e[4], c))
        assert np.isfinite(x).all() and x[:, 2].min() > -0.01 and c < 4.5
        assert abs(e[1] - e[0] - st["bbox"][0]) < 8 and abs(e[3] - e[2] - st["bbox"][1]) < 8
        high.append(e[4])
    assert 60 < high[1] < high[0] - 5                              # lower, but not below the layers themselves
    assert fp.load_plan(os.path.join(fp.MY_RUNS, "152tc-set.json"))["cloth"]["drape"] is False


def test_press_takes_the_air_out():
    r = set_of([place("flat-sheet"), place("pillowcases"), place("fitted-sheet"), fp.new_step("press")])
    a, b = r.states[-2:]
    print("    pressed %.1f -> %.1f" % (a["bbox"][2], b["bbox"][2]))
    assert r.ok and 60 < b["bbox"][2] < 0.75 * a["bbox"][2]
    assert crossing(b["pos"], b["faces"]) < 4.0


def test_open_messages():
    first, end = place("flat-sheet"), fp.new_step("open")
    for steps, word in (([end], "Place a run before"), ([first, place("pillowcases"), end], "right after"),
                        ([dict(first, turned=True), end], "turned")):
        r = set_of(steps)
        assert r.error and word in r.error[1], (steps, r.error)
    r = set_of([first, dict(place("pillowcases", at="distance"), dist=120.0)])
    y = r.packet.x[r.packet.item == 1, 1]
    assert r.ok and abs(y.min() - r.packet.ext(1)[0] - 120.0) < 0.1


def test_press_and_close_messages():
    press, close = fp.new_step("press"), fp.new_step("close")
    for steps, word in (([place("flat-sheet"), close], "before closing"), ([press], "Place a run before"),
                        ([place("flat-sheet"), dict(press, loose=0.5)], "between 1"),
                        ([place("flat-sheet"), place("pillowcases", at="front"), close], "does not stick out")):
        r = set_of(steps)
        assert r.error and word in r.error[1], (steps, r.error)
    r = fp.PlanRun(fp.normalise({"steps": [press]})).finish()
    assert "only be used in a set" in r.error[1]


def test_shown_height_of_bags_and_sets():
    r = saved("152tc-pillowcases")
    layers = ff.layer_map(r.packet.x, r.packet.sheet.faces).m.max()
    assert abs(r.states[-1]["flat_h"] - 0.35 * layers) < 0.02 * r.bbox[2]
    r = bare_set()
    flat = r.states[-1]["flat_h"]
    assert sum(r.packet.stack(-1e9, 1e9)) <= flat < r.bbox[2]
    assert abs(r.shown[2] - 0.5 * (flat + r.bbox[2])) < 1e-9
    held, loose = sleeved(height=80.0), sleeved(height=200.0)
    assert held.shown == held.bbox                          # the sleeve sets the height
    paper = 2.0 * loose.states[-1]["sleeve"]["paper"]
    assert abs(loose.shown[2] - r.shown[2] - paper) < 0.1


def test_a_kind_of_cloth_has_one_colour_in_every_run():
    import cloth_labels as cl
    plan = fp.load_plan(os.path.join(fp.MY_RUNS, "300tc-set.json"))
    r = fp.PlanRun(plan).finish()
    assert r.ok and r.packet.kinds == ["flat", "cases", "fitted"]       # also after the end was opened again
    both = cl.looks("set", r.packet.kinds)
    assert [both[k][0] for k in range(3)] == ["Flat sheet", "Pillowcases", "Fitted sheet"]
    alone = [cl.looks("flat"), cl.looks("cases", cases=2), cl.looks("fitted")]
    assert [both[k][1] for k in range(3)] == [q[0][1] for q in alone]
    # the colour goes with the cloth, not with its place in the pile
    turned = cl.looks("set", ["fitted", "flat", "flat"])
    assert turned[0] == both[2] and turned[1] == ("Flat sheet 1", both[0][1]) and turned[2][1] != turned[1][1]
    six = [v for k, v in cl.looks("cases", cases=6).items() if k >= 0]
    assert len(set(six)) == 6 == len({c for _, c in six})


def test_what_is_covered_is_called_hidden():
    """Two squares over each other, seen from above: the lower one only shows where it sticks out."""
    import warp as wp
    import cloth_labels as cl

    def square(x0, x1, z, k):
        V = np.array([[x0, -1, z], [x1, -1, z], [x1, 1, z], [x0, 1, z]], np.float32)
        return (wp.array(V, dtype=wp.vec3), wp.array([0, 1, 2, 0, 2, 3], dtype=wp.int32), wp.array([k, k], dtype=int))
    eye = np.array([0.0, 0.0, 10.0])
    X, Y = np.meshgrid(np.linspace(-3, 3, 64), np.linspace(-3, 3, 64))
    ray = np.stack([X, Y, 0 * X], -1) - eye
    ray /= np.linalg.norm(ray, axis=2, keepdims=True)
    f = cl.Finder([square(-1, 1, 1.0, 0), square(-1, 2, 0.5, 1), square(-0.5, 0.5, 0.2, -1)])
    assert f.seen(eye, ray) == {0, 1}               # the last one is covered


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
