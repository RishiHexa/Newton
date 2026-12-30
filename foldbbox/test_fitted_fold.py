"""Tests for the fitted sheet in the app: fitted_fold.py and fold_plan.py. Run: python foldbbox/test_fitted_fold.py"""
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

RUN = os.path.join(os.path.dirname(HERE), "plans", "my-runs", "152tc-fitted-sheet.json")


@functools.lru_cache
def video_run():
    r = fp.PlanRun(fp.load_plan(RUN)).finish()
    assert r.ok, r.error
    return r


def plan(steps, **sheet):
    p = copy.deepcopy(fp.load_plan(RUN))
    p["steps"] = steps
    p["sheet"].update(sheet)
    return fp.normalise(p)


def two_sheets(n=61, size=600.0, gap=4.0):
    """Two flat sheets, one over the other."""
    a, b = np.meshgrid(np.linspace(0, size, n), np.linspace(0, size, n), indexing="ij")
    return np.concatenate([np.c_[a.ravel(), b.ravel(), np.full(a.size, z)] for z in (gap / 2, 3 * gap / 2)])


def test_a_fold_turns_the_order_of_the_layers_over():
    """At any angle: the lower sheet comes to lie on top, both lie on what stayed, and that did not move."""
    x, mid = two_sheets(), np.array([300.0, 300.0])
    m = len(x) // 2
    for deg in (0, 90, 180, 270, 45, 200):
        n = np.array([np.cos(np.radians(deg)), np.sin(np.radians(deg))])
        y, _ = ff.turn_over(x, mid, n, 4.0)
        d = (x[:m, :2] - mid) @ n
        flap = d > 60
        assert flap.sum() > 1000
        assert (y[:m][flap, 2] > y[m:][flap, 2] + 3.9).all(), deg
        q = y[m:][flap]
        over = ((q[:, :2] > 0) & (q[:, :2] < 600)).all(1)               # the rest lands beside the sheet, on the table
        assert over.sum() > 1000 and q[over, 2].min() > 6.0 + 3.9, deg
        assert (y[:m][d <= 0] == x[:m][d <= 0]).all() and y[:, 2].min() > 0


def test_flush_edges_meet():
    x = two_sheets()
    y, _ = ff.turn_over(x, np.array([300.0, 0.0]), np.array([1.0, 0.0]), 4.0, flush=True)
    moved = np.abs(y - x).max(1) > 1e-9
    assert abs(y[moved, 0].min()) < 3


def test_sizes_are_those_of_the_video():
    """Within 10 %: the video sizes themselves are only good to a few per cent. In the video the ends come over by
    550 and 425 mm; the saved run folds them in even thirds instead (next test)."""
    steps = copy.deepcopy(fp.load_plan(RUN)["steps"])
    steps[3:5] = [dict(fp.new_step("flap"), side="back", depth=550.0), dict(fp.new_step("flap"), side="front", depth=425.0)]
    b = [s["bbox"] for s in fp.PlanRun(plan(steps)).finish().states]
    for k, axis, want in ((0, 0, 1040), (1, 0, 820), (2, 0, 450), (3, 0, 235), (4, 1, 979), (5, 1, 580), (6, 1, 290)):
        print("   ", k, round(b[k][axis]), "video", want)
        assert abs(b[k][axis] / want - 1) < 0.10, (k, b[k], want)


def test_the_ends_fold_in_clean_thirds():
    """Before the last fold: the back end stops just short of the front fold, the front end lies level with the back."""
    s = video_run().states
    strip = s[3]["pos"][:, 1]
    back, front = strip > strip.max() - 6, strip < strip.min() + 6
    short = np.median(s[4]["pos"][back, 1]) - s[5]["rec"]["pos"]
    level = s[5]["pos"][:, 1].max() - np.median(s[5]["pos"][front, 1])
    print("    back end %.0f mm short of the fold, front end %.0f mm from the back edge" % (short, level))
    assert 0 < short < 25 and 0 <= level < 12


def test_the_cloth_stays_whole_and_on_the_table():
    r = video_run()
    f = r.states[0]["faces"]
    e = np.unique(np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]]]), 1), axis=0)

    def length(st):
        return np.linalg.norm(st["pos"][e[:, 0]] - st["pos"][e[:, 1]], axis=1)
    first = length(r.states[0])
    for st in r.states:
        assert st["pos"][:, 2].min() > 0
        q = np.percentile(length(st) / first, [50, 99])
        print("   ", st["step"], "edges against the start, median and 99 %:", q.round(3))
        assert 0.97 < q[0] < 1.03 and q[1] < 1.25


def test_height_follows_the_layers():
    r = video_run()
    p = copy.deepcopy(r.plan)
    p["cloth"]["loft"] *= 0.5
    low = fp.PlanRun(p).finish()
    assert 0.45 < low.bbox[2] / r.bbox[2] < 0.6
    p["cloth"]["press_flat"] = False
    assert fp.PlanRun(p).finish().bbox[2] > 1.2 * low.bbox[2]


def test_it_starts_the_same_every_time():
    a = video_run().states[0]["pos"]
    ff._sheets.clear()
    assert (fp.PlanRun(plan([])).finish().states[0]["pos"] == a).all()


def test_drawn_and_angled_lines():
    r = fp.PlanRun(plan([{"kind": "line", "a": [600, 0], "b": [600, 1500], "flip": "R"},
                         {"kind": "line", "a": [0, 1200], "b": [300, 1504], "flip": "L"}])).finish()
    assert r.ok and len(r.states) == 3, r.error
    assert abs(r.states[1]["bbox"][0] - 600) < 40


def test_messages():
    for steps, sheet, word in (([{"kind": "board"}], {}, "without a board"), ([fp.new_step("wrap")], {}, "without a board"),
                               ([dict(fp.new_step("flap"), depth=5000.0)], {}, "deeper"),
                               ([{"kind": "line", "a": [5000, 0], "b": [5000, 9], "flip": "R"}], {}, "does not cross"),
                               ([], {"drop": 900.0}, "wall")):
        r = fp.PlanRun(plan(steps, **sheet)).finish()
        assert r.error and word in r.error[1], (steps, r.error)


def test_flat_sheets_know_nothing_of_it():
    p = fp.normalise({"steps": [], "sheet": {"w": 1000, "l": 1000}})
    assert p["sheet"]["drop"] == 0 and not fp.is_fitted(p)
    assert fp.run_of(fp.start_plan()) == 0


def test_another_size_settles():
    r = fp.PlanRun(plan([fp.new_step("half")], w=900.0, l=2000.0, drop=300.0)).finish()
    b = r.states[0]["bbox"]
    print("   ", [round(v) for v in b])
    assert r.ok and 900 < b[0] < 1030 and 820 < b[1] < 930


def test_soft_cloth_settles_onto_the_fold():
    r = video_run()
    for k in (0, 3, 6):
        st = r.states[k]
        s = ff.MeshCloth(st, float(st["th"][0]))
        loose = s.extents()[4]
        while not s.settled:
            s.step(4)
            s.check()
        e, x = s.extents(), s.x.numpy()
        exact = st["bbox"]
        print("   ", k, "loose %.0f settled %.1f exact %.1f, %.1f s" % (loose, e[4], exact[2], s.time))
        assert np.isfinite(x).all() and x[:, 2].min() > 0
        assert s.speed < 1.0 and s.time < 12
        assert 0.6 * exact[2] < e[4] < 1.05 * exact[2] < loose
        assert abs(e[1] - e[0] - exact[0]) < 8 and abs(e[3] - e[2] - exact[1]) < 8


@wp.kernel
def k_cross(mesh: wp.uint64, x: wp.array(dtype=wp.vec3), e: wp.array2d(dtype=int), tri: wp.array(dtype=int),
            hit: wp.array(dtype=int)):
    """1 for every edge that goes through a triangle it is not part of."""
    t = wp.tid()
    i, j = e[t, 0], e[t, 1]
    a, d = x[i], x[j] - x[i]
    q, f = wp.mesh_query_aabb(mesh, wp.min(a, x[j]), wp.max(a, x[j])), int(0)
    while wp.mesh_query_aabb_next(q, f):
        p, r, s = tri[3 * f], tri[3 * f + 1], tri[3 * f + 2]
        if p == i or p == j or r == i or r == j or s == i or s == j:
            continue
        u, v = x[r] - x[p], x[s] - x[p]
        n = wp.cross(u, v)
        across = wp.dot(n, d)
        if wp.abs(across) < 1e-12:
            continue
        h = wp.dot(n, x[p] - a) / across
        c = a + d * h - x[p]
        b1, b2 = wp.dot(wp.cross(c, v), n) / wp.dot(n, n), wp.dot(wp.cross(u, c), n) / wp.dot(n, n)
        if h > 0.0 and h < 1.0 and b1 > 0.0 and b2 > 0.0 and b1 + b2 < 1.0:
            hit[t] = 1


def crossing(x, faces) -> float:
    """Share of the mesh edges that go through another layer, %."""
    e = np.unique(np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), 1), axis=0)
    p, tri = wp.array(np.asarray(x, np.float32), dtype=wp.vec3), wp.array(faces.astype(np.int32).ravel(), dtype=int)
    mesh, hit = wp.Mesh(p, tri), wp.zeros(len(e), dtype=int)
    wp.launch(k_cross, len(e), [mesh.id, p, wp.array(e.astype(np.int32), dtype=int), tri, hit])
    return 100.0 * float(hit.numpy().mean())


def test_layers_do_not_go_through_each_other():
    """The settled sheet has 0.7 % at its gathered rim. Folding and settling must add next to nothing to that.
    With the coarse mesh and contact straight up and down only, it was 20 % and 52 % for the finished block."""
    r = video_run()
    for k in (0, 3, 6):
        st = r.states[k]
        s = ff.MeshCloth(st, float(st["th"][0]))
        loose = crossing(s.x.numpy(), st["faces"])
        while not s.settled:
            s.step(4)
            s.check()
        exact, soft = crossing(st["pos"], st["faces"]), crossing(s.x.numpy(), st["faces"])
        print("    step %d: exact %.2f %%, loose %.2f %%, settled %.2f %%" % (k, exact, loose, soft))
        assert exact < 1.5 and loose < 1.5 and soft < 3.0


def test_press_thins_the_soft_cloth():
    st = video_run().states[-1]

    def high(kpa):
        s = ff.MeshCloth(st, float(st["th"][0]), soft=0.3, press=kpa)
        while not s.settled:
            s.step(4)
            s.check()
        return s.extents()[4]
    a, b = high(1.0), high(15.0)
    print("    1 kPa %.1f, 15 kPa %.1f" % (a, b))
    assert b < 0.95 * a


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
