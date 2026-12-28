"""Optional cloth "settle/press" post-process for a folded packet (Newton 1.7 VBD cloth, headless).

Takes an already-folded state from fold_warp (kinematic CAD-style fold) and lets the cloth settle as real
cloth: gravity, a fixed table sheet at z=0, the board as a fixed closed shell, a press of `press_kpa` on the
packet top, and cloth-cloth self-contact. The physics runs on a downsampled grid (every `stride`-th vertex);
the settled displacement is mapped back to the full grid by bilinear interpolation over (i, j).

    from cloth_settle import settle_state
    st = settle_state(res["end"], res["shape"], res["board_shape"], params)

CLI:  python foldbbox/cloth_settle.py --params-json ../video_estimates.json [--stride 2] [--press-kpa 3]
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import warp as wp

AREAL_DENSITY = 0.14        # kg/m^2, cotton bed sheet (~140 g/m^2)
TRI_KE, TRI_KA, TRI_KD = 5.0e3, 5.0e3, 1.0e-1   # membrane (N/m): cloth barely stretches
EDGE_KE, EDGE_KD = 1.0e-3, 1.0e-5               # low bending stiffness
CONTACT_KE, CONTACT_KD, MU = 1.0e5, 1.0, 0.5
REST_CLAMP = (0.05, 20.0)   # rest edge length = flat * clip(folded/flat): folded rest = stress-free start
ITERS = 5
GRAVITY = 9.81
SETTLE_V99 = 1.0e-3        # m/s: stop when 99 % of vertices move slower than this
MASS_SCALE = 1.0e4         # quasi-static mass scaling: mass*S, gravity/S (same weight, better conditioned)
EXCL_FRAC = 0.3           # initial pairs closer than EXCL_FRAC*margin are excluded from self-contact
DT = 2.0e-3                 # s per substep (quasi-static relaxation, velocities damped)
VEL_DAMP = 0.7              # velocity kept per substep
PRESS_RAMP = 0.3            # fraction of steps over which the press ramps up


@wp.kernel
def _k_damp(qd: wp.array(dtype=wp.vec3), n: int, k: float):
    t = wp.tid()
    if t < n:
        qd[t] = qd[t] * k


def _grid_tris(nx: int, ny: int) -> np.ndarray:
    i, j = np.meshgrid(np.arange(nx - 1), np.arange(ny - 1), indexing="ij")
    a = (i * ny + j).ravel()
    b, c, d = a + ny, a + 1, a + ny + 1
    return np.stack([a, b, d, a, d, c], axis=1).astype(np.int32).reshape(-1, 3)


def _normals(P: np.ndarray, tris: np.ndarray) -> np.ndarray:
    fn = np.cross(P[tris[:, 1]] - P[tris[:, 0]], P[tris[:, 2]] - P[tris[:, 0]])
    N = np.zeros_like(P, dtype=np.float64)
    for k in range(3):
        np.add.at(N, tris[:, k], fn)
    n = np.linalg.norm(N, axis=1, keepdims=True)
    return N / np.where(n > 0, n, 1)


def _sub_idx(n: int, s: int) -> np.ndarray:
    idx = np.arange(0, n, s)
    return idx if idx[-1] == n - 1 else np.append(idx, n - 1)


def _board_shell(B: np.ndarray, bshape, off: float):
    """Closed thin shell (top, bottom, side strips) around board mid-surface B (bx*by, 3), offset +-off."""
    bx, by = bshape
    tris = _grid_tris(bx, by)
    N = _normals(B, tris)
    if np.median(N[:, 2]) < 0:
        N = -N
    V = np.concatenate([B + N * off, B - N * off])
    n = bx * by
    ring = ([i * by for i in range(bx)] + [(bx - 1) * by + j for j in range(1, by)]
            + [i * by + by - 1 for i in range(bx - 2, -1, -1)] + [j for j in range(by - 2, 0, -1)])
    side = []
    for a, b in zip(ring, ring[1:] + ring[:1]):
        side += [[a, b, b + n], [a, b + n, a + n]]
    T = np.concatenate([tris, tris[:, ::-1] + n, np.array(side, np.int32)])
    return V, T


def _tri_rest(Pf: np.ndarray, Pflat: np.ndarray, T: np.ndarray):
    """Per-triangle rest (inv 2x2 pose, area) from folded edge lengths clamped around the flat lengths."""
    def lens(P):
        a, b, c = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]
        return np.linalg.norm(b - a, axis=1), np.linalg.norm(c - a, axis=1), np.linalg.norm(c - b, axis=1)
    L0 = lens(Pflat)
    Lf = lens(Pf)
    ab, ac, bc = (l0 * np.clip(lf / l0, *REST_CLAMP) for l0, lf in zip(L0, Lf))
    x = (ab**2 + ac**2 - bc**2) / (2 * ab)
    y2 = ac**2 - x**2
    bad = y2 < (0.05 * ab * ac) ** 2                       # (near) degenerate -> flat rest
    ab = np.where(bad, L0[0], ab)
    ac = np.where(bad, L0[1], ac)
    bc = np.where(bad, L0[2], bc)
    x = (ab**2 + ac**2 - bc**2) / (2 * ab)
    y = np.sqrt(np.maximum(ac**2 - x**2, 1e-16))
    D = np.zeros((len(T), 2, 2))
    D[:, 0, 0], D[:, 0, 1], D[:, 1, 1] = ab, x, y
    return np.linalg.inv(D).astype(np.float32), (0.5 * ab * y).astype(np.float32), int(bad.sum())


def _extents(P_mm: np.ndarray, B_mm, ct: float, bt: float):
    xs, ys, zt = [P_mm[:, 0]], [P_mm[:, 1]], [P_mm[:, 2] + ct / 2]
    if B_mm is not None:
        xs.append(B_mm[:, 0]); ys.append(B_mm[:, 1]); zt.append(B_mm[:, 2] + bt / 2)
    x, y, z = np.concatenate(xs), np.concatenate(ys), np.concatenate(zt)
    return [float(x.min()), float(x.max()), float(y.min()), float(y.max()), float(z.max())]


def _bilerp(D: np.ndarray, ci: np.ndarray, cj: np.ndarray, nx: int, ny: int) -> np.ndarray:
    """Coarse field D (len(ci), len(cj), 3) on grid indices ci x cj -> full (nx*ny, 3)."""
    def w(idx, n):
        f = np.arange(n)
        k = np.clip(np.searchsorted(idx, f, side="right") - 1, 0, len(idx) - 2)
        return k, ((f - idx[k]) / (idx[k + 1] - idx[k]))[:, None]
    ki, ti = w(ci, nx)
    kj, tj = w(cj, ny)
    ti, tj = ti[:, :, None], tj.T[:, :, None]
    D00, D10 = D[ki][:, kj], D[ki + 1][:, kj]
    D01, D11 = D[ki][:, kj + 1], D[ki + 1][:, kj + 1]
    out = (1 - ti) * ((1 - tj) * D00 + tj * D01) + ti * ((1 - tj) * D10 + tj * D11)
    return out.reshape(nx * ny, 3)


def settle_state(state: dict, shape, board_shape, p, *, press_kpa: float = 3.0, steps: int | None = None,
                 stride: int = 2, device: str | None = None, verbose: bool = False,
                 contact_frac: float = 1.0, max_seconds: float = 50.0,
                 excl_frac: float = EXCL_FRAC, steady_mm: float | None = None) -> dict:
    """Returns a NEW state dict: same keys as input ("pos", "board_pos", "board_shape", "bbox_extents_mm",
    "label" copied) with settled positions, bbox_extents_mm recomputed from the settled 3D geometry
    (cloth vertices +- cloth_t/2, board +- board_t/2; x/y from min/max, h = max top, bottom = table 0),
    plus "settle_info": {"solver": "newton VBD", "steps": n, "seconds": t, "stride": stride,
    "max_disp_mm": float, "contact_radius_mm": float, "notes": str}.

    Extra info keys: "h_p999_mm" (99.9th-percentile cloth top, robust to single bulging vertices),
    "excluded_pairs" (initially intersecting coarse-mesh pairs removed from self-contact).

    contact_frac: self-contact interaction distance between layer mid-surfaces as a fraction of cloth_t.
    Layers are stacked cloth_t apart, so 1.0 keeps the calibrated (pressed) layer thickness; smaller values
    let the stack compact to ~contact_frac of its height (0.4 would collapse it to ~40 %).
    excl_frac: pairs that start closer than excl_frac * contact distance never push on each other. They come from
    cutting bends with a coarse mesh; left in, they push the packet apart for ever and it does not come to rest.
    steady_mm: also stop, as settled, once the top moves less than this over 40 steps under the full press.
    max_seconds: wall-clock cap for the whole call (the loop stops early when 99 % of vertices are still).
    """
    import newton

    t0 = time.perf_counter()
    nx, ny = int(shape[0]), int(shape[1])
    ct, bt, res = float(p.cloth_t), float(p.board_t), float(p.res)
    P_in = np.asarray(state["pos"], np.float32)
    B_in = state.get("board_pos")
    B_in = None if B_in is None else np.asarray(B_in, np.float32)
    margin_mm = contact_frac * ct
    info = {"solver": "newton VBD", "steps": 0, "seconds": 0.0, "stride": stride, "max_disp_mm": 0.0,
            "contact_radius_mm": margin_mm, "notes": ""}

    def unchanged(note):
        out = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in state.items()}
        info["notes"] = note
        info["seconds"] = round(time.perf_counter() - t0, 2)
        out["settle_info"] = info
        return out

    wp.init()
    dev = wp.get_device(device)
    s = 1e-3                                                   # mm -> m
    ci, cj = _sub_idx(nx, stride), _sub_idx(ny, stride)
    cnx, cny = len(ci), len(cj)
    G = P_in.reshape(nx, ny, 3)
    Pc = G[ci][:, cj].reshape(-1, 3).astype(np.float64) * s
    I, J = np.meshgrid(ci, cj, indexing="ij")
    Pflat = np.stack([I.ravel() * res, J.ravel() * res, np.zeros(I.size)], 1) * s
    T = _grid_tris(cnx, cny)
    nc = cnx * cny

    margin = margin_mm * s
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -GRAVITY / MASS_SCALE))
    builder.add_cloth_mesh(pos=wp.vec3(0.0, 0.0, 0.0), rot=wp.quat_identity(), scale=1.0, vel=wp.vec3(0.0, 0.0, 0.0),
                           vertices=[wp.vec3(*v) for v in Pflat], indices=T.ravel().tolist(),
                           density=AREAL_DENSITY * MASS_SCALE, tri_ke=TRI_KE, tri_ka=TRI_KA, tri_kd=TRI_KD,
                           edge_ke=EDGE_KE, edge_kd=EDGE_KD, particle_radius=0.5 * ct * s)
    n_tri_c = len(builder.tri_indices)
    if n_tri_c != len(T):
        return unchanged(f"cloth mesh build dropped triangles ({n_tri_c}/{len(T)}); input returned unchanged")
    if B_in is not None:
        off = max(0.5 * bt + 0.5 * ct - margin_mm - 0.02, 0.25 * bt) * s
        BV, BT = _board_shell(B_in.astype(np.float64) * s, board_shape, off)
        builder.add_cloth_mesh(pos=wp.vec3(0.0, 0.0, 0.0), rot=wp.quat_identity(), scale=1.0,
                               vel=wp.vec3(0.0, 0.0, 0.0), vertices=[wp.vec3(*v) for v in BV],
                               indices=BT.ravel().tolist(), density=0.0, tri_ke=TRI_KE, tri_ka=TRI_KA,
                               tri_kd=0.0, edge_ke=0.0, edge_kd=0.0, particle_radius=0.5 * ct * s)
    # table: a fixed sheet just below the cloth (self-contact barrier; VBD particle-shape contact is far
    # too soft for 10-30 mg particles carrying a 120-layer stack)
    lo, hi = Pc[:, :2].min(0) - 0.03, Pc[:, :2].max(0) + 0.03
    gn = np.maximum(np.ceil((hi - lo) / (2 * stride * res * s)).astype(int) + 1, 2)
    gx, gy = np.meshgrid(np.linspace(lo[0], hi[0], gn[0]), np.linspace(lo[1], hi[1], gn[1]), indexing="ij")
    gz = (0.5 * ct - margin_mm - 0.02) * s
    GV = np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, gz)], 1)
    builder.add_cloth_mesh(pos=wp.vec3(0.0, 0.0, 0.0), rot=wp.quat_identity(), scale=1.0, vel=wp.vec3(0.0, 0.0, 0.0),
                           vertices=[wp.vec3(*v) for v in GV], indices=_grid_tris(*gn).ravel().tolist(),
                           density=0.0, tri_ke=TRI_KE, tri_ka=TRI_KA, tri_kd=0.0, edge_ke=0.0, edge_kd=0.0,
                           particle_radius=0.5 * ct * s)
    builder.color(include_bending=True)
    model = builder.finalize(device=dev)
    if verbose:
        print(f"  model built: {model.particle_count} particles, {model.tri_count} tris, {time.perf_counter() - t0:.1f}s")
    model.soft_contact_ke, model.soft_contact_kd, model.soft_contact_mu = CONTACT_KE, CONTACT_KD, MU  # self-contact

    # in-plane rest from the folded geometry (clamped), so the start is near stress-free at the bends
    poses, areas, n_bad = _tri_rest(Pc, Pflat, T)
    tp, ta = model.tri_poses.numpy(), model.tri_areas.numpy()
    tp[:n_tri_c], ta[:n_tri_c] = poses, areas
    model.tri_poses.assign(tp)
    model.tri_areas.assign(ta)

    q = model.particle_q.numpy()
    q[:nc] = Pc                                                # start = folded geometry, zero velocity
    model.particle_q.assign(q)
    s0, s1 = model.state(), model.state()
    s0.particle_qd.zero_()
    q_init = q[:nc].copy()

    def make_solver(vmap=None, emap=None, buf=(32, 64)):
        return newton.solvers.SolverVBD(
            model, iterations=ITERS, rigid_compliant_alm=True,
            particle_enable_self_contact=True,
            particle_self_contact_margin=margin, particle_self_contact_gap=0.5 * margin,
            particle_vertex_contact_buffer_size=buf[0], particle_edge_contact_buffer_size=buf[1],
            particle_topological_contact_filter_threshold=1,
            particle_external_vertex_contact_filtering_map=vmap,
            particle_external_edge_contact_filtering_map=emap,
        )

    # The coarse folded mesh starts with intersecting/too-close pairs at bends and ramps (chords of tight
    # bends cut through neighbouring layers). Those would explode under the log-barrier, so every
    # vertex-triangle / edge-edge pair closer than the contact distance at the start is excluded.
    det = make_solver(buf=(64, 128)).trimesh_collision_detector
    det.refit(s0.particle_q)
    det.vertex_triangle_collision_detection(excl_frac * margin)
    det.edge_edge_collision_detection(excl_frac * margin)

    def pairs(buf):
        a = buf.numpy().reshape(-1, 2)
        a = a[(a[:, 0] >= 0) & (a[:, 1] >= 0)]
        m = {}
        for x, y in a.tolist():
            m.setdefault(x, set()).add(y)
        return m, len(a)
    vmap, n_vt = pairs(det.vertex_colliding_triangles)
    emap, n_ee = pairs(det.edge_colliding_edges)
    del det
    solver = make_solver(vmap or None, emap or None)
    if verbose:
        print(f"  excluded initial contacts: {n_vt} vertex-tri, {n_ee} edge-edge; {time.perf_counter() - t0:.1f}s")

    # press: downward force on the top cloth vertex of every footprint cell (sum = press * footprint)
    cell = stride * res * s
    Fext = np.zeros((model.particle_count, 3), np.float32)

    def press_forces(Q, scale):
        Fext[:] = 0.0
        if press_kpa <= 0:
            return
        xy = np.floor(Q[:, :2] / cell).astype(np.int64)
        key = (xy[:, 0] - xy[:, 0].min()) * (xy[:, 1].max() - xy[:, 1].min() + 1) + (xy[:, 1] - xy[:, 1].min())
        o = np.lexsort((-Q[:, 2], key))
        first = o[np.r_[True, key[o][1:] != key[o][:-1]]]
        Fext[first, 2] = -press_kpa * 1e3 * cell * cell * scale

    n_steps = int(steps) if steps is not None else 200
    ramp = max(1, int(PRESS_RAMP * n_steps))
    f_dev = wp.zeros(model.particle_count, dtype=wp.vec3, device=dev)
    done, vmax, v99, note = 0, float("nan"), float("nan"), ""
    tops: list[float] = []
    t_sim = time.perf_counter()
    if verbose:
        print(f"  solver ready: {t_sim - t0:.1f}s")
    for k in range(n_steps):
        if k % 10 == 0 or k == ramp:
            Q = s0.particle_q.numpy()[:nc]
            if not np.isfinite(Q).all():
                return unchanged(f"NaN after {k} steps; input returned unchanged")
            press_forces(Q, min(1.0, (k + 1) / ramp))
            f_dev.assign(Fext)
        wp.copy(s0.particle_f, f_dev)
        solver.step(s0, s1, None, None, DT)
        s0, s1 = s1, s0
        wp.launch(_k_damp, model.particle_count, [s0.particle_qd, nc, VEL_DAMP], device=dev)
        done = k + 1
        if time.perf_counter() - t0 > max_seconds:
            note = f"time cap {max_seconds:.0f}s hit"
            break
        if k % 20 == 19:
            sp = np.linalg.norm(s0.particle_qd.numpy()[:nc], axis=1)
            vmax, v99 = float(sp.max()), float(np.percentile(sp, 99))
            if verbose:
                Qn = s0.particle_q.numpy()[:nc]
                print(f"  step {done}: vmax {vmax * 1e3:.2f} p99 {v99 * 1e3:.2f} mm/s, top {Qn[:, 2].max() * 1e3:.2f} mm, "
                      f"min z {Qn[:, 2].min() * 1e3:.3f} mm, {time.perf_counter() - t_sim:.1f}s")
            if k > ramp and v99 < SETTLE_V99:
                note = f"settled (p99 speed {v99 * 1e3:.2f} mm/s)"
                break
            if steady_mm is not None and done >= ramp:
                tops.append(float(s0.particle_q.numpy()[:nc, 2].max()) / s)
                if len(tops) >= 3 and max(tops[-3:]) - min(tops[-3:]) < steady_mm:
                    note = f"settled (top steady within {steady_mm:g} mm)"
                    break
    wp.synchronize_device(dev)
    Q = s0.particle_q.numpy()[:nc].astype(np.float64)
    if not np.isfinite(Q).all():
        return unchanged(f"NaN after {done} steps; input returned unchanged")
    Dc = (Q - q_init) / s                                       # mm
    max_disp = float(np.linalg.norm(Dc, axis=1).max())
    if max_disp > 0.5 * max(state["bbox_extents_mm"][4], 20.0) or (Q[:, 2] / s).min() < -ct:
        info["max_disp_mm"] = round(max_disp, 3)
        return unchanged(f"unstable (max disp {max_disp:.1f} mm, min z {(Q[:, 2] / s).min():.2f} mm); "
                         "input returned unchanged")
    P_out = (P_in.astype(np.float64) + _bilerp(Dc.reshape(cnx, cny, 3), ci, cj, nx, ny)).astype(np.float32)
    out = {k: v for k, v in state.items()}
    out["pos"] = P_out
    out["board_pos"] = None if B_in is None else B_in.copy()
    out["board_shape"] = state.get("board_shape", board_shape)
    out["bbox_extents_mm"] = _extents(P_out, B_in, ct, bt)
    info["h_p999_mm"] = round(float(np.percentile(P_out[:, 2], 99.9) + ct / 2), 3)
    info["settled"] = note.startswith("settled")
    info["excluded_pairs"] = {"vertex_tri": n_vt, "edge_edge": n_ee}
    info.update(steps=done, seconds=round(time.perf_counter() - t0, 2), max_disp_mm=round(max_disp, 3),
                notes=(f"{note or 'step cap reached'}; coarse grid {cnx}x{cny} ({nc} verts), "
                       f"{n_bad} degenerate tris given flat rest; press {press_kpa} kPa on top vertices; "
                       f"board fixed shell; final speed max {vmax * 1e3:.1f} / p99 {v99 * 1e3:.2f} mm/s"))
    out["settle_info"] = info
    return out


def main(argv=None):
    import argparse
    import json
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import fold_warp
    from fold_bbox import Params

    ap = argparse.ArgumentParser(description="Fold (Warp kinematic) then settle/press the packet (Newton VBD).")
    ap.add_argument("--params-json", default=os.path.join(os.path.dirname(__file__), "..", "..",
                                                          "video_estimates.json"))
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--press-kpa", type=float, default=3.0)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args(argv)
    p = Params(**fold_warp.load_params_json(a.params_json))
    r = fold_warp.simulate_states(p, a.device)
    end = r["end"]
    st = settle_state(end, r["shape"], r["board_shape"], p, press_kpa=a.press_kpa, steps=a.steps,
                      stride=a.stride, device=a.device, verbose=a.verbose)

    def fmt(e):
        return f"{e[1] - e[0]:.1f} x {e[3] - e[2]:.1f} x {e[4]:.1f} mm"
    print("CAD bbox    :", fmt(end["bbox_extents_mm"]))
    print("settled bbox:", fmt(st["bbox_extents_mm"]))
    print("seconds     :", st["settle_info"]["seconds"])
    if dev_mem := getattr(wp.get_device(a.device), "total_memory", None):
        free = wp.get_device(a.device).free_memory
        print(f"gpu mem used: {(dev_mem - free) / 2**20:.0f} MiB of {dev_mem / 2**20:.0f} MiB (at exit)")
    print("settle_info :", json.dumps(st["settle_info"], indent=1))


if __name__ == "__main__":
    main()
