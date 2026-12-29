"""Planar shock with explicit steps and Monte Carlo collisions: AMR in vx,
starting from the vx = 0 cut only, times fixed 3 x 3 boxes in vy and vz.

    python -m src.drivers.shock_boxes --mach 3 --out simulation_data_1d_conv/M3

Everything else is SHOCK_BOXES in config_1d, or a run(cfg) argument. Shock
slopes are within 0.31% of SPARTA at Ma 2-10 (126-351 groups). Units are those of
boltzmann_shock: lengths in lam_ref, velocities in sqrt(2 R 273 K).

Output, n_dumps times: U{step}.npy, the group moments (inner cells, groups, 5)
averaged since the last dump, and bounds{step}.npy, the group boxes. Also
state.npy (last state, with the two ghost cells) and config.json.
"""
import argparse
import json
import math
import os
import time

import numba
import numpy as np

from .. import config_1d as C
from ..amr import VelocityGroup, fit_maxent_weights
from ..amr.shock_amr import slab_boxes, split_slabs, update_slab_signals
from ..physics.box_mc import fit_flux, half_rates, mirror_average, upwind_divergence
from ..shock_helper import ic_analytic


def shock_states(mach):
    """(n, u, T) upstream and downstream, nondimensional."""
    g = 5 / 3
    T1 = C.FREESTREAM_PARAMS['T1'] / 273
    ratio = (g + 1) * mach * mach / ((g - 1) * mach * mach + 2)
    T2 = T1 * ((g - 1) * mach * mach + 2) * (2 * g * mach * mach - (g - 1)) / ((g + 1)**2 * mach * mach)
    u1 = mach * np.sqrt(g * T1 / 2)
    return (1., u1, T1), (ratio, u1 / ratio, T2)


def transverse_edges(cuts, half_width, mach):
    """vy (and vz) group edges: the Ma 3 cuts scaled with sqrt(T2/T1)."""
    cuts = np.asarray(cuts, float)
    if not np.allclose(cuts, -cuts[::-1]):
        raise ValueError(f'transverse_cuts must be symmetric about 0: {cuts}')
    T_ratio = lambda M: (5 * M * M - 1) * (M * M + 3) / (16 * M * M)
    edges = np.array([-half_width, *cuts * (T_ratio(mach) / T_ratio(3.))**.5, half_width])
    if not (np.diff(edges) > 0).all():
        raise ValueError(f'transverse_cuts do not fit in the velocity box: {edges}')
    return edges


def _seed_leaves(leaves, mu):
    for leaf, m in zip(leaves, mu):
        leaf.mu = m
        fit = fit_maxent_weights(m, leaf.xbounds, leaf.ybounds, leaf.zbounds, leaf.lam)
        if fit is None:
            leaf.is_empty = True
            print('no fit for slab', leaf.xbounds)
            continue
        leaf.is_empty = False
        leaf.w, leaf.lam, leaf.x_s, leaf.y_s, leaf.z_s = fit
        leaf.update_shadows()


def run(cfg=None, outdir='simulation_data_shock_boxes', max_steps=0):
    """Run one shock. cfg overrides entries of config_1d.SHOCK_BOXES. Returns
    the last state (cells with ghosts, groups, 5) and the group boxes."""
    unknown = set(cfg or {}) - set(C.SHOCK_BOXES)
    if unknown:
        raise ValueError(f'unknown options: {sorted(unknown)}')
    cfg = {**C.SHOCK_BOXES, **(cfg or {})}
    mach = float(cfg['mach'])
    if cfg['velocity_box'] is None and mach not in C.VELOCITY_BOXES:
        raise ValueError(f'no VELOCITY_BOXES entry for Mach {mach:g}: set velocity_box')
    vx_lo, vx_hi, half = cfg['velocity_box'] or C.VELOCITY_BOXES[mach]
    cx, cy = (vx_lo, vx_hi), (-half, half)
    ey = ez = transverse_edges(cfg['transverse_cuts'], half, mach)
    n_t = (len(ey) - 1) * (len(ez) - 1)
    omega = C.FREESTREAM_PARAMS['omega']
    sigma = .5**(.5 - omega) / math.gamma(2.5 - omega)
    numba.set_num_threads(min(cfg['threads'], numba.config.NUMBA_NUM_THREADS))

    # Cosine ramp between the two states.
    NX = cfg['num_xj']
    x = np.linspace(*C.PHYS_SPACE['xj_range'], NX)
    dx = x[1] - x[0]
    (_, u1, T1), (n2, _, T2) = shock_states(mach)
    ramp = .5 * (1 - np.cos(np.pi * np.clip((x + 10) / 20, 0, 1)))
    ic = 1 + ramp * (n2 - 1), u1 * (1 + ramp * (1 / n2 - 1)), T1 + ramp * (T2 - T1)
    ends = [q[[0, -1]] for q in ic]
    dt = cfg['cfl'] * dx / max(-cx[0], cx[1])

    # The tree: whole vx slabs, starting from the vx = 0 cut. The upwind flux and
    # the boundary conditions need that cut.
    z = dx / cfg['dx_ref']
    amr = dict(C.AMR, split_mode='binary', split_axes=[0], initial_splits=0,
               rate_split_threshold=cfg['rate_split_threshold'] * z,
               KL_accum_threshold=cfg['KL_accum_threshold'] / z,
               rate_ema_gamma=cfg['rate_ema_gamma']**z)
    VelocityGroup.set_amr_config(amr)
    VelocityGroup.set_master_grid(dict(C.MASTER_GRID, bounds=(cx, cy, cy), spacing=(
        .01 * (cx[1] - cx[0]) / 12.5, (cy[1] - cy[0]) / 13, (cy[1] - cy[0]) / 13)))
    root = VelocityGroup(bounds=np.array([cx, cy, cy]), depth=0, max_depth=amr['max_depth'],
                         split_axes=[0], split_mode='binary')
    _seed_leaves([root], ic_analytic(*ic, NX, np.array([[*cx, *cy, *cy]])).sum(0))
    if not root.split_at(0., dim=0):
        raise RuntimeError('could not cut the velocity domain at vx = 0')
    leaves = root.get_leaves()
    ex, boxes = slab_boxes(leaves, ey, ez)
    U = ic_analytic(*ic, NX, boxes)
    U_end = U[[0, -1]].copy()                          # what flows in at the two ends
    _seed_leaves(leaves, U.reshape(NX, len(leaves), n_t, 5).sum(2).sum(0))

    n_steps = int(np.ceil(cfg['t_end'] / dt))
    every = max(n_steps // cfg['n_dumps'], 1)
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, 'config.json'), 'w') as f:
        json.dump(dict(cfg, dx=dx, dt=dt, cx=cx, cy=cy, vy_edges=ey.tolist(), AMR=amr), f, default=str)
    print(f'Ma {mach:g}: {NX} cells, dx {dx:.3f}, dt {dt:.5f}, {n_steps} steps, '
          f'{n_t} boxes per slab, vy and vz edges {ey.round(3).tolist()}', flush=True)

    lam = np.zeros_like(U)
    acc, n_acc = np.zeros_like(U), 0
    slab_rates = None
    t0 = time.time()
    for s in range(1, n_steps + 1):
        if max_steps and s > max_steps:
            break
        # Boundary conditions: incoming groups get the end state, outgoing
        # groups copy their neighbour.
        positive = boxes[:, 0] >= 0
        U[0] = np.where(positive[:, None], U_end[0], U[1])
        U[-1] = np.where(positive[:, None], U[-2], U_end[1])

        # AMR, on the last step's collision rates.
        if slab_rates is not None:
            mu = U.reshape(NX, len(leaves), n_t, 5).sum(2)
            todo = update_slab_signals(leaves, mu, slab_rates, dt, amr, s)
            if todo:
                lam, ok, _ = fit_flux(U, lam, boxes, cfg['rho_floor'])
                U, lam = split_slabs(leaves, todo, U, lam, ok, s)
                leaves = root.get_leaves()
                ex, boxes = slab_boxes(leaves, ey, ez)
                U_end = ic_analytic(*ends, 2, boxes)
                positive = boxes[:, 0] >= 0
                acc, n_acc = np.zeros_like(U), 0

        lam, ok, F = fit_flux(U, lam, boxes, cfg['rho_floor'])
        R = half_rates(U, lam, ok, boxes, ex, ey, ez, cfg['n_coll'], sigma, omega)
        R = mirror_average(R, (2 * len(leaves), len(ey) - 1, len(ez) - 1))
        R[[0, -1]] = 0
        R = R.reshape(NX, len(leaves), 2, n_t, 5)
        slab_rates = R.sum(3)
        U = U + dt * (upwind_divergence(F, positive, dx) + R.sum(2).reshape(U.shape))
        acc += U
        n_acc += 1

        if s % every == 0 or s == max_steps:
            acc /= n_acc
            np.save(os.path.join(outdir, f'U{s}.npy'), acc[1:-1])
            np.save(os.path.join(outdir, f'bounds{s}.npy'), boxes)
            np.save(os.path.join(outdir, 'state.npy'), U)
            rho = acc[..., 0].sum(1)
            y = (rho - rho[0]) / (rho[-1] - rho[0])
            lost = (np.where(ok, 0, U[..., 0]).sum(1) / U[..., 0].sum(1)).max()
            print(f't {s*dt:.2f} step {s} slabs {len(leaves)} groups {len(boxes)} '
                  f'slope {np.gradient(y, dx).max():.4f} '
                  f'x0 {np.interp(.5, np.maximum.accumulate(y), x):+.3f} '
                  f'unfitted mass, worst cell {lost:.1e} {time.time()-t0:.0f} s', flush=True)
            acc[:] = 0
            n_acc = 0
    return U, boxes


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('--mach', type=float, default=C.SHOCK_BOXES['mach'])
    p.add_argument('--t-end', type=float, default=C.SHOCK_BOXES['t_end'])
    p.add_argument('--out', default='simulation_data_shock_boxes')
    a = p.parse_args(argv)
    run({'mach': a.mach, 't_end': a.t_end}, a.out)


if __name__ == '__main__':
    main()
