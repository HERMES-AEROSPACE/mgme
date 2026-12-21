"""1-D normal shock with the slab gain network as the collision operator.

Test driver for the universal slab surrogate (slab_gain_nn); kept apart from
drivers/boltzmann_shock.py on purpose. Everything except the collision step
is the production shock solver on a FIXED vx partition: same nondimensional
setup and cosine-ramp IC (config_1d), kinetic group-upwinding BC, batched
analytic maxent fit, analytic flux, KT_central2 transport, the same dump
files (U/Tx/tau/q/bounds) and the same convergence auto-stop, so
compare_dsmc.py and the thickness scripts read the output unchanged.

Collision step. A shock group with uy = uz = 0 on a box [a, b] x (wide y/z)
is the slab group SlabGroup(a, b, m, T): its maxent fit exp(lam . phi) gives
T = -1 / (2 lam4) (per-axis variance) and m = -lam1 / (2 lam4) exactly (the
transverse truncation at +-6.5 is negligible). Per cell,

    k1_c = sigma_hat * ( sum_{b<c} n_b n_c C^{bc} + 1/2 sum_b n_b^2 C^{bb} ),
    C^{bc} = gain^{bc} - loss^{bc}  on unit-density groups,

the convention of collide() (check_slab_labels part C). loss: exact
(slab_labels.batch_loss). gain: the network's node values (model) or the
exact density labels (exact), integrated into every box of the partition,
outermost receivers open (collide() clamps out-of-domain velocities into the
outer groups). Colliders are the groups whose fit is ok with lam4 < 0; a
group that is not (no samples in collide() either) still receives gain.
Pairs below 1e-14 of the cell's total pair weight are skipped.

    python -m src.collision_table.slab_shock --model s192 --outdir simulation_data_slab/Ma3_7g_s192

Fastest configuration (measured 2026-12-15, Ma3 7g, one pinned core): the
plain call above takes the original joblib path; for speed add

    --fast --dtype float32 --series --quiet-thr 3e-3 --quiet-skip-fit --tail-cut 40 --loss-n 6

Ma3 7g s192: 185 s CPU against 418 s for DSMC, thickness +4.34% vs DSMC
(within 0.1 pt of the all-active run). Ma3 12g (--cuts=-2.375,-1.1875,0,0.375,
0.75,1.53125,2.3125,3.09375,3.875,4.65625,5.4375): 519 s, +0.37%.
  --fast         batched numba step (slab_fast), single process
  --dtype        float32 network weights (rates move by ~3e-6 of scale)
  --series       power-series tilt, ~3 Newton iterations
  --quiet-thr    M1 quiet cells (slab_quiet); 3e-3 costs ~+0.1 pt thickness,
                 3e-4 is exact but saves little, 1e-2 is wrong (shock moves)
  --quiet-skip-fit  quiet cells reuse the one-group multipliers (~1%)
  --tail-cut 40  skip gain sub-panels below e^-40 of the pair peak (exact to 1e-13)
  --loss-n 6     6-point Gauss loss panels (7e-8 of own loss; 4 is too coarse)
"""
import argparse
import json
import os
import time

import numpy as np
from joblib import Parallel, delayed
from scipy import special

from ..config_1d import (CONSTANTS, CONVERGENCE, FREESTREAM_PARAMS, PHYS_SPACE,
                         SIMULATION_PARAMS, THRESHOLDS, VELOCITY_SPACE)
from ..physics.maxent_batch import cell_diagnostics, fit_cells_analytic
from ..shock_helper import KT_central2, calc_flux_analytical, ic_analytic
from . import slab_gain_nn as G
from .slab_labels import SlabGroup, batch_loss
from .slab_pair_tt import coords_from_groups

CUTS_7G = [-2.375, 0.0, 0.75, 2.3125, 3.875, 5.4375]
PAIR_THR = 1e-14
OUTPUT_EVERY = 50


# ------------------------------------------------------------------ setup

def shock_setup(ic='cos', ic_width=1.6):
    """Nondimensional shock problem, exactly as drivers/boltzmann_shock."""
    gamma, R, d = CONSTANTS['gamma'], CONSTANTS['R'], CONSTANTS['d']
    m, k = CONSTANTS['m'], CONSTANTS['k']
    T1, P1, Ma1 = FREESTREAM_PARAMS['T1'], FREESTREAM_PARAMS['P1'], FREESTREAM_PARAMS['Ma1']
    omega = FREESTREAM_PARAMS['omega']
    u1 = Ma1 * np.sqrt(gamma * R * T1)
    rho1 = P1 / (R * T1)
    n1 = rho1 / m
    T2 = T1 * (((gamma - 1) * Ma1 ** 2 + 2) * (2 * gamma * Ma1 ** 2 - (gamma - 1))) / ((gamma + 1) ** 2 * Ma1 ** 2)
    P2 = P1 * (2 * gamma * Ma1 ** 2 - (gamma - 1)) / (gamma + 1)
    rho2 = P2 / (R * T2)
    u2 = u1 * rho1 / rho2
    n2 = rho2 / m
    n_ref, T_ref, d_ref = n1, 273, d
    c_ref = np.sqrt(2 * k * T_ref / m)
    m_r = 0.5
    sigma_hat = m_r ** (0.5 - omega) / special.gamma(2.5 - omega)
    xj = np.linspace(*PHYS_SPACE['xj_range'], PHYS_SPACE['num_xj'])
    dx = abs(xj[1] - xj[0])
    v_max = max(abs(VELOCITY_SPACE['cx_range'][0]), abs(VELOCITY_SPACE['cx_range'][1]))
    T_d = 273 / T_ref
    tc_vhs = 1 / (2 * (d / d_ref) ** 2 * (n2 / n_ref) * np.sqrt(2 * T_d / np.pi) * (T2 / T_ref / T_d) ** (1 - omega))
    dt = np.round(SIMULATION_PARAMS['cfl'] * min(tc_vhs, dx / v_max), 3)
    if ic == 'erf':                      # 0.5 (1 + erf(x / w)): max-slope thickness w sqrt(pi)
        cf = 0.5 * (1 + special.erf(xj / ic_width))
    else:                                # cosine ramp over [-10, 10]
        ramp = np.clip((xj + 10) / 20, 0, 1)
        cf = 0.5 * (1 - np.cos(np.pi * ramp))
    return dict(omega=omega, sigma_hat=sigma_hat, xj=xj, dx=dx, dt=dt,
                n_val=(n1 + cf * (n2 - n1)) / n_ref, u_val=(u1 + cf * (u2 - u1)) / c_ref,
                T_val=(T1 + cf * (T2 - T1)) / T_ref)


def bounds_from_cuts(cuts):
    cx, cy, cz = VELOCITY_SPACE['cx_range'], VELOCITY_SPACE['cy_range'], VELOCITY_SPACE['cz_range']
    e = [cx[0], *sorted(cuts), cx[1]]
    return np.array([[e[g], e[g + 1], *cy, *cz] for g in range(len(e) - 1)], float)


# ------------------------------------------------------------------ collisions

_NET = {}


def _net(tag):
    if tag not in _NET:
        _NET[tag] = G.GainNet(os.path.join(G.RES, f'gain_nn_{tag}.npz'))
    return _NET[tag]


def slab_rates_chunk(U, lam, ok, bounds, omega, sigma_hat, tag, mode, rho_floor):
    """k1_c (nc, G, 5) for a chunk of cells, plus counters."""
    nc, Gn = U.shape[0], U.shape[1]
    cuts = bounds[:-1, 1]
    out = np.zeros((nc, Gn, 5))
    stats = dict(pairs=0, ood=0, colliders=0, groups=0)
    jobs = []                                        # (cell, b, c, w, z, X0, s, Lb, Lc)
    for i in range(nc):
        col = [g for g in range(Gn) if ok[i, g] and lam[i, g, 4] < -1e-12 and U[i, g, 0] > rho_floor]
        stats['groups'] += Gn; stats['colliders'] += len(col)
        if not col:
            continue
        T = -1.0 / (2.0 * lam[i, col, 4])
        m = -lam[i, col, 1] / (2.0 * lam[i, col, 4])
        a = bounds[col, 0]; b = bounds[col, 1]
        groups = [SlabGroup(a[k], b[k], m[k], T[k]) for k in range(len(col))]
        n = U[i, col, 0]
        pb, pc = np.triu_indices(len(col))
        w = n[pb] * n[pc] * np.where(pb == pc, 0.5, 1.0)
        keep = np.where(w > PAIR_THR * w.sum())[0]
        Lb, Lc = batch_loss(a, b, m, T, pb[keep], pc[keep], omega)
        for j, k in enumerate(keep):
            z, X0, s, _ = coords_from_groups(groups[pb[k]], groups[pc[k]])
            jobs.append((i, col[pb[k]], col[pc[k]], w[k], z, X0, s, Lb[j], Lc[j]))
    if not jobs:
        return out, stats
    Z = np.array([j[4] for j in jobs])
    OM = np.full(len(Z), omega)
    if mode == 'exact':
        nodes = G.exact_nodes(Z, OM)
    else:
        G.OOD_COUNT['pairs'] = G.OOD_COUNT['ood'] = 0
        nodes = G.model_nodes(_net(mode), Z, OM)
        stats['ood'] = G.OOD_COUNT['ood']
    stats['pairs'] = len(jobs)
    keep_cols = [0, 1, 4]
    for (i, gb, gc, w, z, X0, s, Lb, Lc), nd in zip(jobs, nodes):
        gain = G.pair_gains(nd[:G.NN_], nd[G.NN_:], z, omega, X0, s, cuts)      # (G, 3)
        out[i][:, keep_cols] += sigma_hat * w * gain
        out[i, gb, keep_cols] -= sigma_hat * w * Lb
        out[i, gc, keep_cols] -= sigma_hat * w * Lc
    return out, stats


# ------------------------------------------------------------------ driver

def run(model='s192', cuts=CUTS_7G, outdir='simulation_data_slab/Ma3_7g', t_end=None, max_steps=0,
        n_jobs=64, chunk=4, fast=False, dtype='float64', series=False, quiet_thr=0.0, quiet_buffer=0, quiet_skip_fit=False,
        ic='cos', ic_width=1.6, tail_cut=0.0, loss_n=8, flux='kt', limiter='minmod', theta=None, mtable=False,
        condense_thr=0.0, condense_lw=1.2):
    P = shock_setup(ic, ic_width)
    omega, sigma_hat, dt, dx, xj = P['omega'], P['sigma_hat'], P['dt'], P['dx'], P['xj']
    numXj = xj.size
    bounds = bounds_from_cuts(cuts)
    Gn = len(bounds)
    rho_floor, n_sigma, n_fine = THRESHOLDS['cell_rho_floor'], SIMULATION_PARAMS['n_sigma'], SIMULATION_PARAMS['n_fine']
    theta = float(SIMULATION_PARAMS['theta'] if theta is None else theta)
    mode = 'exact' if model == 'exact' else model
    t_end = float(t_end if t_end is not None else SIMULATION_PARAMS['t_end'])
    n_iters = int(np.ceil(int(t_end / dt) / 100) * 100) + 1
    os.makedirs(outdir, exist_ok=True)
    meta = dict(model=model, cuts=list(cuts), omega=omega, sigma_hat=sigma_hat, dt=dt, dx=dx,
                Ma1=FREESTREAM_PARAMS['Ma1'], numXj=numXj, n_jobs=1 if fast else n_jobs, fast=fast, dtype=dtype, series=series,
                quiet_thr=quiet_thr, quiet_buffer=quiet_buffer,
                quiet_skip_fit=quiet_skip_fit, ic=ic, ic_width=ic_width,
                tail_cut=tail_cut, loss_n=loss_n, flux=flux, limiter=limiter, theta=theta, mtable=mtable,
                condense_thr=condense_thr, condense_lw=condense_lw)
    with open(os.path.join(outdir, 'slab_shock_meta.json'), 'w') as f:
        json.dump(meta, f, indent=1)
    print(f'slab shock: model {model}, {Gn} groups, Ma {FREESTREAM_PARAMS["Ma1"]}, omega {omega}, '
          f'dt {dt}, dx {dx:.4f}, flux {flux}, limiter {limiter} theta {theta}, {n_iters - 1} steps max -> {outdir}', flush=True)

    U0 = ic_analytic(P['n_val'], P['u_val'], P['T_val'], numXj, bounds)
    U = U0.copy()
    np.save(os.path.join(outdir, 'U0.npy'), U)
    lam_cache = np.zeros((numXj, Gn, 5))
    inlet_in = bounds[:, 0] >= 0.0
    outlet_in = bounds[:, 1] <= 0.0
    if np.any((bounds[:, 0] < 0.0) & (bounds[:, 1] > 0.0)):
        raise ValueError('the kinetic BC needs a cut at vx = 0')
    Tdown_hist, th_hist = [], []
    tot = dict(pairs=0, ood=0, colliders=0, groups=0)
    fast_rates = None
    if fast:
        from .slab_fast import FastRates
        fast_rates = FastRates(None if mode == 'exact' else G.GainNet(os.path.join(G.RES, f'gain_nn_{model}.npz')),
                               omega, sigma_hat, bounds, rho_floor, PAIR_THR, dtype=np.dtype(dtype).type,
                               series=series, tail_cut=tail_cut, loss_n=loss_n, mtable=mtable)
        tot = fast_rates.stats
        n_jobs = 1
    quiet = None
    if quiet_thr > 0:
        if not fast:
            raise ValueError('--quiet-thr needs --fast')
        from .slab_quiet import QuietCells
        quiet = QuietCells(bounds, quiet_thr, dt, omega, rho_floor, n_sigma, quiet_buffer)
    cond = None
    if condense_thr > 0:
        if not fast:
            raise ValueError('--condense-thr needs --fast')
        from .slab_condense import Condenser
        cond = Condenser(bounds, condense_thr, rho_floor, n_sigma, condense_lw)
    t_cond = 0.0
    act = np.ones(numXj, bool)
    t_wall = time.perf_counter()
    t_coll = 0.0
    t_fit = 0.0
    with Parallel(n_jobs=n_jobs) as par:
        for t in range(1, n_iters):
            if max_steps and t > max_steps:
                break
            U[0, inlet_in] = U0[0, inlet_in]
            U[0, ~inlet_in] = U[1, ~inlet_in]
            U[-1, outlet_in] = U0[-1, outlet_in]
            U[-1, ~outlet_in] = U[-2, ~outlet_in]
            if quiet is not None:
                act = quiet(U)

            _f0 = time.perf_counter()
            if quiet is not None and quiet_skip_fit:
                lam_fit, fit_ok = quiet.fit(U, lam_cache, act)
            else:
                lam_fit, fit_ok = fit_cells_analytic(U, lam_cache, bounds, rho_floor, n_sigma)
            t_fit += time.perf_counter() - _f0
            F1 = np.array([calc_flux_analytical(lam_fit[i], bounds, Gn, U[i], False, flux == 'upwind')
                           for i in range(numXj)])
            _c0 = time.perf_counter()
            if fast_rates is not None:
                cmask = fit_ok & act[:, None]
                if cond is not None:
                    _d0 = time.perf_counter()
                    cargs = cond(U, lam_fit, cmask, act)
                    t_cond += time.perf_counter() - _d0
                    k1_c = fast_rates(U, lam_fit, cmask, cargs)
                else:
                    k1_c = fast_rates(U, lam_fit, cmask)
            else:
                res = par(delayed(slab_rates_chunk)(U[s:s + chunk], lam_fit[s:s + chunk], fit_ok[s:s + chunk], bounds,
                                                    omega, sigma_hat, model, mode, rho_floor)
                          for s in range(0, numXj, chunk))
                k1_c = np.concatenate([r[0] for r in res])
                for r in res:
                    for key in tot:
                        tot[key] += r[1][key]
            t_coll += time.perf_counter() - _c0
            lam_cache = lam_fit
            k1_f = KT_central2(U, F1, numXj, Gn, dt, dx, bounds, theta, flux=flux, limiter=limiter)
            U += (k1_f + k1_c) * dt
            if not np.isfinite(U).all():
                print(f'*** non-finite state at step {t}', flush=True)
                break

            if t % OUTPUT_EVERY == 0:
                Tx_h, tau_h, q_h = cell_diagnostics(U, lam_fit, fit_ok, bounds, n_sigma, n_fine)
                for name, arr in (('U', U), ('Tx', Tx_h), ('tau', tau_h), ('q', q_h), ('bounds', bounds)):
                    np.save(os.path.join(outdir, f'{name}{t}.npy'), arr)
                if quiet is not None:
                    np.save(os.path.join(outdir, f'active{t}.npy'), act)
                if cond is not None:
                    np.save(os.path.join(outdir, f'sup{t}.npy'), cond.sup[cond.choice])
                el = time.perf_counter() - t_wall
                print(f'{t * dt:.3f} {t} E={float(U[..., 4].sum()):.4f} | {el / t * 1e3:.0f} ms/step '
                      f'(collisions {t_coll / t * 1e3:.0f}) | colliders {tot["colliders"] / max(tot["groups"], 1):.1%} '
                      f'pairs/step {tot["pairs"] / t:.0f} OOD {tot["ood"] / max(tot["pairs"], 1):.2%}'
                      + (f' | active {int(act.sum())} (mean {quiet.active_steps / quiet.steps:.1f})' if quiet is not None else '')
                      + (f' | condensed pairs {cond.stats["cost"] / max(cond.stats["full"], 1):.2f}x '
                         f'(select {t_cond / t * 1e3:.1f} ms)' if cond is not None else ''),
                      flush=True)
                if CONVERGENCE.get('enable', False):
                    cc = U.sum(axis=1)
                    nn = cc[:, 0]
                    ux = cc[:, 1] / nn
                    TT = 2.0 / 3.0 * (cc[:, 4] / nn - ux ** 2)
                    T_down = float(np.median(TT[-25:-5]))
                    Tdown_hist.append(T_down)
                    n_scaled = (nn - nn[0]) / (nn[-1] - nn[0])
                    th_hist.append(float(np.max(np.abs(np.gradient(n_scaled, xj)))))
                    if t >= CONVERGENCE['min_steps']:
                        ok_T = ok_th = False
                        msg = []
                        wT = CONVERGENCE['window']
                        if len(Tdown_hist) >= wT:
                            r = Tdown_hist[-wT:]
                            rel = (max(r) - min(r)) / abs(T_down)
                            ok_T = rel < CONVERGENCE['rel_tol']
                            msg.append(f'T_down={T_down:.4f} p2p/T={rel:.2e}{"*" if ok_T else " "}')
                        wth = CONVERGENCE['th_window']
                        if len(th_hist) >= wth:
                            r = np.asarray(th_hist[-wth:])
                            rel_th = abs(r[wth // 2:].mean() - r[:wth // 2].mean()) / abs(r.mean())
                            ok_th = rel_th < CONVERGENCE['th_rel_tol']
                            msg.append(f'thick={r.mean():.4f} dhalf/mean={rel_th:.2e}{"*" if ok_th else " "}')
                        if msg:
                            print(f'  [conv] {"  ".join(msg)}', flush=True)
                        if ok_T and ok_th:
                            print(f'*** CONVERGED at step {t} (t={t * dt:.2f}) ***', flush=True)
                            break
    el = time.perf_counter() - t_wall
    if fast_rates is not None:
        print('collision split (ms/step): ' + ', '.join(f'{k} {v / t * 1e3:.1f}' for k, v in fast_rates.timers.items()),
              flush=True)
    print(f'fit {t_fit / t * 1e3:.2f} ms/step', flush=True)
    if fast_rates is not None:
        print(f'gamma/tilt guard: {fast_rates.stats["bad"]} pairs redone with exact labels '
              f'({fast_rates.stats["bad_exact"]} still bad)', flush=True)
    print(f'cpu: {time.process_time():.0f} s', flush=True)
    print(f'done: {t} steps, wall {el:.0f} s ({el / t * 1e3:.0f} ms/step, collisions {t_coll / t * 1e3:.0f})', flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='s192', help="network tag, or 'exact' (exact gain labels)")
    ap.add_argument('--cuts', default=None, help='comma-separated interior vx cuts (default: Ma3 7g)')
    ap.add_argument('--outdir', default='simulation_data_slab/Ma3_7g')
    ap.add_argument('--t-end', type=float, default=None)
    ap.add_argument('--max-steps', type=int, default=0)
    ap.add_argument('--n-jobs', type=int, default=64)
    ap.add_argument('--chunk', type=int, default=4)
    ap.add_argument('--fast', action='store_true', help='batched numba collision step, single process')
    ap.add_argument('--quiet-thr', type=float, default=0.0, help='--fast: project quiet cells to one group (threshold on the projection distance)')
    ap.add_argument('--condense-thr', type=float, default=0.0,
                    help='--fast: collision gain on a per-cell condensed partition (slab_condense; distance threshold)')
    ap.add_argument('--condense-lw', type=float, default=1.2,
                    help='largest super-group gain window, log of its width in its own sigma (network coverage)')
    ap.add_argument('--tail-cut', type=float, default=0.0, help='--fast: skip gain sub-panels below e^-tail_cut of the pair peak (40 is exact to 1e-13)')
    ap.add_argument('--loss-n', type=int, default=8, help='--fast: Gauss points per D panel in the exact loss')
    ap.add_argument('--mtable', action='store_true', help='--fast, Delta nets: M-pair losses from the slab_mtable 2-D table')
    ap.add_argument('--ic', default='cos', choices=['cos', 'erf'], help='initial profile: cosine ramp over [-10, 10] or erf')
    ap.add_argument('--ic-width', type=float, default=1.6, help='erf width w in 0.5 (1 + erf(x / w))')
    ap.add_argument('--quiet-skip-fit', action='store_true', help='quiet cells take the one-group multipliers instead of a 7-group fit')
    ap.add_argument('--quiet-buffer', type=int, default=0, help='cells added on each side of the active set')
    ap.add_argument('--series', action='store_true', help='--fast: power-series conservation tilt')
    ap.add_argument('--flux', default='kt', choices=['kt', 'upwind'],
                    help="transport: 'kt' or 'upwind' (upwind also turns on the fallback flux for unfitted groups)")
    ap.add_argument('--limiter', default='minmod', choices=['minmod', 'vanleer'], help='slope limiter for the flux reconstruction')
    ap.add_argument('--theta', type=float, default=None, help="minmod theta (default SIMULATION_PARAMS['theta'])")
    ap.add_argument('--dtype', default='float64', help='network precision for --fast (float32 or float64)')
    a = ap.parse_args(argv)
    cuts = [float(c) for c in a.cuts.split(',')] if a.cuts else CUTS_7G
    run(a.model, cuts, a.outdir, a.t_end, a.max_steps, a.n_jobs, a.chunk, a.fast, a.dtype, a.series, a.quiet_thr, a.quiet_buffer, a.quiet_skip_fit, a.ic, a.ic_width, a.tail_cut, a.loss_n, a.flux, a.limiter, a.theta, a.mtable,
        a.condense_thr, a.condense_lw)


if __name__ == '__main__':
    main()
