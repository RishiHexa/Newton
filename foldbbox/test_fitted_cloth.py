"""Tests for fitted_cloth.py. Run: python foldbbox/test_fitted_cloth.py   (one settling, about 10 s on the GPU)"""
import functools
import os
import sys

import numpy as np
import warp as wp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
wp.config.quiet = True
from fitted_cloth import FittedCloth  # noqa: E402


@functools.lru_cache
def settled():
    f = FittedCloth()
    while not f.settled:
        f.step()
    return f


@wp.kernel
def k_layers(mesh: wp.uint64, at: wp.array(dtype=wp.vec3), out: wp.array2d(dtype=int)):
    i = wp.tid()
    o = at[i]
    for j in range(out.shape[1]):
        q = wp.mesh_query_ray(mesh, o, wp.vec3(0.0, 0.0, 1.0), 1.0e4)
        if not q.result:
            break
        out[i, j] = q.face
        o = o + wp.vec3(0.0, 0.0, q.t + 0.01)


@functools.lru_cache
def layers():
    """Which part lies above which, table up, at spots 12 mm apart. -1: nothing more."""
    f = settled()
    gx, gy = np.meshgrid(np.arange(20, 1000, 12.0), np.arange(20, 1500, 12.0))
    at = wp.array(np.c_[gx.ravel(), gy.ravel(), np.full(gx.size, -50.0)], dtype=wp.vec3)
    out = wp.full((gx.size, 24), -1, dtype=int)
    mesh = wp.Mesh(wp.array(f.x.numpy(), dtype=wp.vec3), wp.array(f.faces.ravel().astype(np.int32), dtype=int))
    wp.launch(k_layers, gx.size, [mesh.id, at, out])
    o = out.numpy()
    o = o[o[:, 0] >= 0]
    return np.where(o >= 0, f.parts()[np.maximum(o, 0)], -1)


def test_the_cut_cloth_has_the_right_area_and_sewn_corners():
    f = FittedCloth()
    q = f.uv_faces()
    a = q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]
    area = 0.5 * np.abs(a[0][:, 0] * a[1][:, 1] - a[0][:, 1] * a[1][:, 0]).sum()
    assert abs(area / (1520 * 2030 + 2 * 350 * (1520 + 2030)) - 1) < 1e-6
    e = np.sort(np.concatenate([f.faces[:, [0, 1]], f.faces[:, [1, 2]], f.faces[:, [2, 0]]]), 1)
    e, n = np.unique(e, axis=0, return_counts=True)
    assert n.max() == 2                                            # a proper surface
    assert {tuple(k) for k in e[n == 1]} == {tuple(k) for k in np.sort(f.hem_edges, 1)}    # its only edge is the hem


def test_it_settles_whole():
    f = settled()
    r = f.report()
    assert np.isfinite(f.x.numpy()).all() and f.x.numpy()[:, 2].min() > 0
    assert r["stretch_pct_99"] < 3, r
    assert r["hem_mm"][0] < 0.65 * r["hem_mm"][1], r                # gathered
    assert 950 < r["outline_mm"][0] < 1060 and 1400 < r["outline_mm"][1] < 1600, r


def test_layers_lie_in_the_right_order():
    q = layers()
    n = (q >= 0).sum(1)
    assert n.min() >= 2
    assert np.isin(q[:, 0], (0, 3)).mean() > 0.99                   # the outer half is at the bottom
    assert ((q[:, :-1] == 1) & (q[:, 1:] == 0)).any(1).mean() < 0.02    # the inner panel never under the outer one
    top = q[np.arange(len(q)), n - 1][n >= 4]
    assert (top == 2).mean() > 0.85                                 # inner walls are on top, as they were tucked in


def test_reset_starts_over():
    f = FittedCloth()
    a = f.x.numpy().copy()
    f.step()
    assert np.abs(f.x.numpy() - a).max() > 0
    f.reset()
    assert (f.x.numpy() == a).all() and f.time == 0 and not f.settled


if __name__ == "__main__":
    for name, t in list(globals().items()):
        if name.startswith("test_"):
            t()
            print("ok", name)
