"""
cloth_labels.py - the colour and name of every cloth on screen, and which of them can be seen.

One kind of cloth has one colour in every run: flat sheet green, pillowcases yellow, fitted sheet red. Several of one
kind (two pillowcases, the layers of a fitted sheet) are shades of that colour. Display only: nothing here is used
for folding or for a size.
"""
from __future__ import annotations

import numpy as np
import warp as wp

from fitted_fold import PARTS

BOARD, SLEEVE = -1, -2          # part numbers that are not cloth
BOARD_RGB = (0.10, 0.45, 0.95)
KIND_RGB = {"flat": (0.30, 0.62, 0.45), "cases": (0.93, 0.62, 0.22), "fitted": (0.86, 0.33, 0.28)}
KIND_NAME = {"flat": "Flat sheet", "cases": "Pillowcases", "fitted": "Fitted sheet"}
SHADES = (0.0, -0.32, 0.30, -0.58, 0.48, -0.76)      # towards white, or black if below 0; lighter ones wash out


def shade(kind: str, i: int) -> tuple:
    """Colour of the i-th cloth of a kind; the first has the plain colour of its kind."""
    k = SHADES[i % len(SHADES)]
    return tuple(c + (1.0 - c) * k if k > 0 else c * (1.0 + k) for c in KIND_RGB[kind])


def swatch(color) -> tuple:
    """The colour as the lit cloth shows it on screen, for the square beside its name."""
    return tuple(min(1.27 * c, 0.93) for c in color)


def looks(kind: str, placed=(), cases: int = 0) -> dict:
    """Part number -> (name, colour). kind: what the plan folds. placed: kinds of a set's runs, in the order they were
    placed. cases: number of pillowcases."""
    out = {BOARD: ("Stiffener", BOARD_RGB)}
    if kind == "set":
        for k, q in enumerate(placed):
            i = list(placed[:k]).count(q)
            out[k] = KIND_NAME[q] + (f" {i + 1}" if list(placed).count(q) > 1 else ""), shade(q, i)
    elif kind == "cases":
        out.update({k: (f"Pillowcase {k + 1}", shade(kind, k)) for k in range(cases)})
    elif kind == "fitted":
        out.update({k: (name, shade(kind, k)) for k, name in enumerate(PARTS)})
    else:
        out[0] = KIND_NAME["flat"], shade("flat", 0)
    return out


@wp.kernel
def k_look(mesh: wp.uint64, parts: wp.array(dtype=int), eye: wp.vec3, ray: wp.array(dtype=wp.vec3),
           far: wp.array(dtype=float), seen: wp.array(dtype=int)):
    i = wp.tid()
    q = wp.mesh_query_ray(mesh, eye, ray[i], far[i])
    if q.result:
        far[i] = q.t
        seen[i] = parts[q.face]


class Finder:
    """Finds which parts of a picture can be seen. pieces: (points, triangles, part number of every triangle)."""

    def __init__(self, pieces):
        self.pieces = [(wp.Mesh(points=x, indices=f), p) for x, f, p in pieces]

    def seen(self, eye, rays: np.ndarray, least: int = 6) -> set:
        """Numbers of the parts that at least `least` of the rays meet first. rays: n x m x 3 unit vectors, a grid over
        the picture."""
        ray = rays.reshape(-1, 3)
        n, dev = len(ray), self.pieces[0][0].device
        ray = wp.array(ray.astype(np.float32), dtype=wp.vec3, device=dev)
        far, seen = wp.full(n, 1e6, dtype=float, device=dev), wp.full(n, -9, dtype=int, device=dev)
        for mesh, parts in self.pieces:
            wp.launch(k_look, n, [mesh.id, parts, wp.vec3(*map(float, eye)), ray, far, seen], device=dev)
        part, count = np.unique(seen.numpy(), return_counts=True)
        return {int(k) for k, c in zip(part, count) if k != -9 and c >= least}
