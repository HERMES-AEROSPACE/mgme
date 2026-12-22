"""1-D normal shock with the slab network as the collision operator (deterministic).

    python -m src.collision_table.slab_shock --outdir simulation_data_slab/Ma3_7g
    python -m src.collision_table.slab_shock --condense --cuts=-2.375,-1.1875,0,0.375,0.75,1.53125,2.3125,3.09375,3.875,4.65625,5.4375

Everything except the collision step is the production shock solver
(drivers/boltzmann_shock) on a FIXED vx partition: same nondimensional setup and
cosine-ramp IC (config_1d), kinetic group-upwinding BC, batched analytic maxent
fit, KT_central2 transport, dump files (U/Tx/tau/q/bounds) and auto-stop, so
compare_dsmc.py and the thickness scripts read the output unchanged. The Mach number
and the velocity box that goes with it are config_1d's.

Collisions: slab_fast.FastRates, in the convention of collide(). Cells in local
equilibrium skip them (slab_quiet, ~+0.1 pt of thickness). --condense also merges
groups for the gain, cell by cell (slab_condense): 0.59x the CPU at 12 groups for
~+0.16 pt of thickness.

One core, Ma3: 7 groups 350 s, 12 groups condensed 615 s; DSMC 418 s.
"""
import argparse
import json
import os
import time

import numpy as np
from scipy import special

from ..config_1d import (CONSTANTS, CONVERGENCE, FREESTREAM_PARAMS, PHYS_SPACE,
                         SIMULATION_PARAMS, THRESHOLDS, VELOCITY_SPACE)
from ..physics.maxent_batch import cell_diagnostics
from ..shock_helper import KT_central2, calc_flux_analytical, ic_analytic
from .slab_condense import Condenser
from .slab_fast import FastRates
from .slab_quiet import QuietCells

CUTS_7G = [-2.375, 0.0, 0.75, 2.3125, 3.875, 5.4375]
QUIET_THR = 3e-3          # 3e-4 is exact but saves little, 1e-2 is wrong (the shock moves)
CONDENSE_THR = 3e-3
OUTPUT_EVERY = 50


# ------------------------------------------------------------------ setup

def shock_setup():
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
    ramp = np.clip((xj + 10) / 20, 0, 1)                 # cosine ramp over [-10, 10]
    cf = 0.5 * (1 - np.cos(np.pi * ramp))
    return dict(omega=omega, sigma_hat=sigma_hat, xj=xj, dx=dx, dt=dt,
                n_val=(n1 + cf * (n2 - n1)) / n_ref, u_val=(u1 + cf * (u2 - u1)) / c_ref,
                T_val=(T1 + cf * (T2 - T1)) / T_ref)


def bounds_from_cuts(cuts):
    cx, cy, cz = VELOCITY_SPACE['cx_range'], VELOCITY_SPACE['cy_range'], VELOCITY_SPACE['cz_range']
    e = [cx[0], *sorted(cuts), cx[1]]
    return np.array([[e[g], e[g + 1], *cy, *cz] for g in range(len(e) - 1)], float)


# ------------------------------------------------------------------ driver

def run(cuts=CUTS_7G, outdir='simulation_data_slab/Ma3_7g', t_end=None, max_steps=0, condense=False,
        flux='kt', quiet=True):
    """flux ('kt' or 'upwind') and quiet=False (collide in every cell) are for comparison with other drivers."""
    P = shock_setup()
    omega, sigma_hat, dt, dx, xj = P['omega'], P['sigma_hat'], P['dt'], P['dx'], P['xj']
    numXj = xj.size
    bounds = bounds_from_cuts(cuts)
    Gn = len(bounds)
    rho_floor, n_sigma, n_fine = THRESHOLDS['cell_rho_floor'], SIMULATION_PARAMS['n_sigma'], SIMULATION_PARAMS['n_fine']
    theta = float(SIMULATION_PARAMS['theta'])
    t_end = float(t_end if t_end is not None else SIMULATION_PARAMS['t_end'])
    n_iters = int(np.ceil(int(t_end / dt) / 100) * 100) + 1
    os.makedirs(outdir, exist_ok=True)
    meta = dict(cuts=list(cuts), omega=omega, sigma_hat=sigma_hat, dt=dt, dx=dx, Ma1=FREESTREAM_PARAMS['Ma1'],
                numXj=numXj, theta=theta, condense=condense)
    with open(os.path.join(outdir, 'slab_shock_meta.json'), 'w') as f:
        json.dump(meta, f, indent=1)
    print(f'slab shock: {Gn} groups, Ma {FREESTREAM_PARAMS["Ma1"]}, omega {omega}, '
          f'dt {dt}, dx {dx:.4f}, {n_iters - 1} steps max -> {outdir}', flush=True)

    U0 = ic_analytic(P['n_val'], P['u_val'], P['T_val'], numXj, bounds)
    U = U0.copy()
    np.save(os.path.join(outdir, 'U0.npy'), U)
    lam_cache = np.zeros((numXj, Gn, 5))
    inlet_in = bounds[:, 0] >= 0.0
    outlet_in = bounds[:, 1] <= 0.0
    if np.any((bounds[:, 0] < 0.0) & (bounds[:, 1] > 0.0)):
        raise ValueError('the kinetic BC needs a cut at vx = 0')
    Tdown_hist, th_hist = [], []
    rates = FastRates(omega, sigma_hat, bounds, rho_floor)
    tot = rates.stats
    quiet = QuietCells(bounds, QUIET_THR if quiet else -1.0, dt, omega, rho_floor, n_sigma)
    cond = Condenser(bounds, CONDENSE_THR, rho_floor, n_sigma) if condense else None
    t_cond = 0.0
    t_wall = time.perf_counter()
    t_coll = 0.0
    t_fit = 0.0
    for t in range(1, n_iters):
        if max_steps and t > max_steps:
            break
        U[0, inlet_in] = U0[0, inlet_in]
        U[0, ~inlet_in] = U[1, ~inlet_in]
        U[-1, outlet_in] = U0[-1, outlet_in]
        U[-1, ~outlet_in] = U[-2, ~outlet_in]
        act = quiet(U)

        _f0 = time.perf_counter()
        lam_fit, fit_ok = quiet.fit(U, lam_cache, act)
        t_fit += time.perf_counter() - _f0
        F1 = np.array([calc_flux_analytical(lam_fit[i], bounds, Gn, U[i], False, flux == 'upwind')
                       for i in range(numXj)])
        _c0 = time.perf_counter()
        cmask = fit_ok & act[:, None]
        cargs = None
        if cond is not None:
            cargs = cond(U, lam_fit, cmask, act)
            t_cond += time.perf_counter() - _c0
        k1_c = rates(U, lam_fit, cmask, cargs)
        t_coll += time.perf_counter() - _c0
        lam_cache = lam_fit
        k1_f = KT_central2(U, F1, numXj, Gn, dt, dx, bounds, theta, flux=flux)
        U += (k1_f + k1_c) * dt
        if not np.isfinite(U).all():
            print(f'*** non-finite state at step {t}', flush=True)
            break

        if t % OUTPUT_EVERY == 0:
            Tx_h, tau_h, q_h = cell_diagnostics(U, lam_fit, fit_ok, bounds, n_sigma, n_fine)
            for name, arr in (('U', U), ('Tx', Tx_h), ('tau', tau_h), ('q', q_h), ('bounds', bounds)):
                np.save(os.path.join(outdir, f'{name}{t}.npy'), arr)
            np.save(os.path.join(outdir, f'active{t}.npy'), act)
            if cond is not None:
                np.save(os.path.join(outdir, f'sup{t}.npy'), cond.sup[cond.choice])
            el = time.perf_counter() - t_wall
            print(f'{t * dt:.3f} {t} E={float(U[..., 4].sum()):.4f} | {el / t * 1e3:.0f} ms/step '
                  f'(collisions {t_coll / t * 1e3:.0f}) | colliders {tot["colliders"] / max(tot["groups"], 1):.1%} '
                  f'pairs/step {tot["pairs"] / t:.0f} OOD {tot["ood"] / max(tot["pairs"], 1):.2%}'
                  + f' | active {int(act.sum())} (mean {quiet.active_steps / quiet.steps:.1f})'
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
    print('collision split (ms/step): ' + ', '.join(f'{k} {v / t * 1e3:.1f}' for k, v in rates.timers.items()), flush=True)
    print(f'fit {t_fit / t * 1e3:.2f} ms/step', flush=True)
    print(f'tilt guard: {tot["bad"]} pairs redone with exact labels ({tot["bad_exact"]} still bad)', flush=True)
    print(f'cpu: {time.process_time():.0f} s', flush=True)
    print(f'done: {t} steps, wall {el:.0f} s ({el / t * 1e3:.0f} ms/step, collisions {t_coll / t * 1e3:.0f})', flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--cuts', help='comma-separated interior vx cuts, 0 included (default: 7 groups for Ma3)')
    ap.add_argument('--condense', action='store_true', help='merge groups for the gain, cell by cell')
    ap.add_argument('--outdir', default='simulation_data_slab/Ma3_7g')
    ap.add_argument('--t-end', type=float)
    ap.add_argument('--max-steps', type=int, default=0)
    a = ap.parse_args(argv)
    run([float(c) for c in a.cuts.split(',')] if a.cuts else CUTS_7G, a.outdir, a.t_end, a.max_steps, a.condense)


if __name__ == '__main__':
    main()
