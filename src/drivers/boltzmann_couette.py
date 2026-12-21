"""1-D wall-bounded MGME: planar Couette and Fourier flow between parallel plates.

    python -m src.drivers.boltzmann_couette                       # config_couette.py
    python -m src.drivers.boltzmann_couette --collisions off --t-end 60

x is wall-normal, the walls move in y. Cells 0 and N+1 are ghosts; the walls
sit on the faces x = 0 and x = GAP. Each step:

  1. maxent fit of every (cell, group) (fit_cells_analytic),
  2. ghosts (slopes only; wall_bc.WallBC.ghost_state): mirror image for a
     specular wall, linear extrapolation through the wall's emitted state
     for a diffuse one; ghost rows refit,
  3. collide() per interior cell (unless collisions='off'),
  4. analytic group fluxes with the py component on (transverse=True),
  5. wall fluxes (wall_bc.WallBC) override the two boundary-face fluxes,
  6. KT transport, forward Euler.

The partition is fixed (vx cuts from config, mirror-symmetric, cut at 0) and
each group spans the whole y/z range, so no AMR tree is built. Units are the
shock driver's (see config_couette's docstring); the gap is in lambda_ref.

Free-molecular check: with collisions='off' and two diffuse walls the steady
state is two uniform half-Maxwellians, which the vx = 0 cut represents
exactly at any group count. run() returns the oracle shear and energy flux
next to the measured ones.
"""
import argparse
import copy
import json
import math
import os
import time

import numpy as np
from joblib import Parallel, delayed, parallel_backend
from numba import types
from scipy import special

from .. import config_couette as CFG
from ..physics.collide import collide
from ..physics.maxent_batch import cell_diagnostics, fit_cells_analytic
from ..shock_helper import KT_central2, calc_flux_analytical, generate_regular_samples
from ..wall_bc import WallBC, maxwellian_box

KEY_TYPE = types.UniTuple(types.int64, 2)


def default_config():
    return copy.deepcopy(dict(GAS=CFG.GAS, WALLS=CFG.WALLS, PHYS_SPACE=CFG.PHYS_SPACE,
                              VELOCITY_SPACE=CFG.VELOCITY_SPACE, PARTITION=CFG.PARTITION,
                              SIMULATION_PARAMS=CFG.SIMULATION_PARAMS))


def partition_bounds(cuts, vel):
    """(G, 6) group boxes: vx slabs at the given interior cuts, each spanning
    the full y/z range. Refuses partitions the wall BC cannot use."""
    cuts = sorted(float(c) for c in cuts)
    lo, hi = vel['cx_range']
    if 0.0 not in cuts:
        raise ValueError('vx_cuts must include 0 (every group sign-definite in vx)')
    if not np.allclose(sorted(-c for c in cuts), cuts, rtol=0, atol=1e-12) or lo != -hi:
        raise ValueError('vx_cuts and cx_range must be mirror-symmetric about vx = 0')
    edges = [lo, *cuts, hi]
    b = np.zeros((len(edges) - 1, 6))
    b[:, 0], b[:, 1] = edges[:-1], edges[1:]
    b[:, 2], b[:, 3] = vel['cy_range']
    b[:, 4], b[:, 5] = vel['cz_range']
    return b


def make_wall(bounds, side, spec):
    return WallBC(bounds, side, spec['kind'], T_w=spec.get('T_w'),
                  u_w=spec.get('u_w', 0.0), alpha=spec.get('alpha'))


def free_molecular_oracle(walls, n0):
    """Steady free-molecular state between two diffuse walls A (left), B (right):
    each half-space carries its emitting wall's half-Maxwellian. Mean density
    n0 = (n_A + n_B)/2 and zero net mass flux n_A sqrt(T_A) = n_B sqrt(T_B) fix
    the two densities. Returns the x-flux of y-momentum P_xy and of energy
    (1/2)|v|^2, both uniform across the gap. Infinite velocity domain, so the
    truncated box differs by its tails. None unless both walls are diffuse."""
    A, B = walls['left'], walls['right']
    if A['kind'] != 'diffuse' or B['kind'] != 'diffuse':
        return None
    TA, TB, uA, uB = A['T_w'], B['T_w'], A.get('u_w', 0.0), B.get('u_w', 0.0)
    nA = 2.0 * n0 / (1.0 + math.sqrt(TA / TB))
    j = nA * math.sqrt(TA) / (2.0 * math.sqrt(math.pi))    # one-way particle flux
    return {'P_xy': j * (uA - uB),
            'Q': 0.5 * j * (2.0 * TA + uA * uA - 2.0 * TB - uB * uB)}


def _cell_collide(i, U_i, lam_i, ok_i, bounds, n_coll, dom, sigma_hat, omega, alpha, n_sigma, n_fine):
    """Collision rates (G, 5) of one cell from its maxent fit."""
    G = bounds.shape[0]
    w, nvs, _, xs, ys, zs, _ = generate_regular_samples(U_i, G, bounds, lam_i, ok_i, n_sigma, n_fine)
    coll = collide(xs, ys, zs, w, nvs, bounds, G, n_coll, *dom, KEY_TYPE, sigma_hat, omega, alpha)
    return i, np.array(coll).T


def _wall_report(H, u_w):
    """Totals over groups of a wall-face flux: y-momentum flux P_xy, lab-frame
    energy flux Q = (1/2) sum H_e, and the heat flux in the wall frame
    q_w = Q - u_w P_xy (the net mass flux is zero)."""
    P_xy = float(H[:, 2].sum())
    Q = 0.5 * float(H[:, 4].sum())
    return P_xy, Q, Q - u_w * P_xy


def run(cfg=None, outdir='simulation_data_couette', verbose=True, max_steps=0):
    """Run to t_end. cfg: dict shaped like default_config() (None = config
    file). outdir=None writes nothing. Returns a dict of the final state,
    history and, for two diffuse walls, the free-molecular oracle."""
    cfg = default_config() if cfg is None else cfg
    gas, walls, sp = cfg['GAS'], cfg['WALLS'], cfg['SIMULATION_PARAMS']
    vel, phys = cfg['VELOCITY_SPACE'], cfg['PHYS_SPACE']
    say = print if verbose else (lambda *a, **k: None)

    bounds = partition_bounds(cfg['PARTITION']['vx_cuts'], vel)
    G = bounds.shape[0]
    wall_L = make_wall(bounds, 'left', walls['left'])
    wall_R = make_wall(bounds, 'right', walls['right'])
    uw_L = walls['left'].get('u_w', 0.0) if wall_L.alpha > 0 else 0.0
    uw_R = walls['right'].get('u_w', 0.0) if wall_R.alpha > 0 else 0.0

    gap, N = float(phys['gap']), int(phys['num_cells'])
    dx = gap / N
    numXj = N + 2
    x = (np.arange(numXj) - 0.5) * dx            # cell centres; ghosts at -dx/2, gap+dx/2

    omega, alpha = float(gas['omega']), float(gas['alpha'])
    n0, T0 = float(gas['n0']), float(gas['T0'])
    sigma_hat = 0.5 ** (0.5 - omega) / special.gamma(2.5 - omega)
    collisions = sp['collisions']
    if collisions not in ('mc', 'off', 'slab'):
        raise ValueError(f"collisions must be 'mc', 'off' or 'slab', not {collisions!r}")
    fast_rates = None
    if collisions == 'slab':
        # Slab gain network (collision_table.slab_fast): exact loss + learned
        # gain, conservative per pair. Its groups have NO transverse drift
        # (vy, vz ~ N(0, T)), so py rates are zero: Fourier only for now.
        if any(abs(w.get('u_w', 0.0) or 0.0) > 0 for w in walls.values()):
            raise ValueError("collisions='slab' has no transverse drift (py rates are zero): "
                             'moving walls (Couette) need the extended model; use u_w = 0 (Fourier)')
        from ..collision_table import slab_gain_nn as SG
        from ..collision_table.slab_fast import FastRates
        model = sp.get('slab_model', 's192w')
        fast_rates = FastRates(SG.GainNet(os.path.join(SG.RES, f'gain_nn_{model}.npz')), omega, sigma_hat,
                               bounds, sp['rho_floor'], 1e-14, dtype=np.float32)

    # Time step. VHS collision rate in these units (sigma = sigma_ref at T = 1):
    # nu = 2 n sqrt(2/pi) T^(1-omega). Bound n and T over the run by the
    # coldest/hottest of gas and walls (a cold wall compresses the gas).
    Ts = [T0] + [w['T_w'] for w in walls.values() if w.get('T_w')]
    T_hi, T_lo = max(Ts), min(Ts)
    nu_max = 2.0 * n0 * (T_hi / T_lo) * math.sqrt(2.0 / math.pi) * max(T_hi, T_lo) ** (1.0 - omega)
    v_max = float(np.max(np.abs(bounds[:, :2])))
    dt_conv = dx / v_max
    dt = sp['cfl'] * (dt_conv if collisions == 'off' else min(dt_conv, 1.0 / nu_max))
    n_steps = int(math.ceil(float(sp['t_end']) / dt))
    if max_steps:
        n_steps = min(n_steps, max_steps)

    nu_0 = 2.0 * n0 * math.sqrt(2.0 / math.pi) * T0 ** (1.0 - omega)
    lam_mfp = 2.0 * math.sqrt(T0 / math.pi) / nu_0               # c_bar / nu at (n0, T0)
    say(f'gap {gap} lambda_ref, {N} cells, dx {dx:.4g}; Kn_ref {1/gap:.4g}, '
        f'VHS mfp {lam_mfp:.4f} lambda_ref -> Kn_mfp {lam_mfp/gap:.4g}')
    say(f'{G} groups, vx edges {[float(e) for e in (*bounds[:, 0], bounds[-1, 1])]}; omega {omega}, alpha {alpha}, '
        f"collisions {collisions}, flux {sp.get('flux', 'kt')}")
    say(f"walls: left {walls['left']}, right {walls['right']}")
    say(f'dt {dt:.4g} (dx/v_max {dt_conv:.4g}, 1/nu_max {1/nu_max:.4g}), {n_steps} steps to t {n_steps*dt:.4g}')

    # Initial condition: Maxwellian at (n0, T0), uy = 0 or linear between the
    # walls. 'linear' also sets the continuum Fourier profile when the wall
    # temperatures differ: kappa ~ T^omega makes T^(1+omega) linear in x, and
    # n ~ 1/T (uniform pressure) rescaled to mean n0. Equal wall temperatures
    # leave T = T0, n = n0, so a Couette 'linear' run is unchanged.
    U = np.zeros((numXj, G, 5))
    nI, TI = np.full(numXj, n0), np.full(numXj, T0)
    if sp['ic'] == 'rest':
        uy = np.zeros(numXj)
    elif sp['ic'] == 'linear':
        s = np.clip(x / gap, 0.0, 1.0)
        a, b = walls['left'].get('u_w', 0.0), walls['right'].get('u_w', 0.0)
        uy = a + (b - a) * s
        TL, TR = walls['left'].get('T_w'), walls['right'].get('T_w')
        if TL and TR and TL != TR:
            k = 1.0 + omega
            TI = (TL ** k + (TR ** k - TL ** k) * s) ** (1.0 / k)
            nI = 1.0 / TI
            nI *= n0 / nI[1:-1].mean()
    else:
        raise ValueError(f"ic must be 'rest' or 'linear', not {sp['ic']!r}")
    for i in range(1, numXj - 1):
        for g in range(G):
            U[i, g] = maxwellian_box(nI[i], (0.0, uy[i], 0.0), TI[i], bounds[g])[0]

    def totals(U):
        return U[1:-1].sum(axis=(0, 1)) * dx      # [mass, px, py, pz, e] per wall area

    tot0 = totals(U)
    lam_cache = np.zeros((numXj, G, 5))
    dom = (*vel['cx_range'], *vel['cy_range'], *vel['cz_range'])
    n_jobs = int(os.environ.get('MGME_NJOBS', sp['n_jobs']))
    every = int(sp['output_every'])

    if outdir:
        os.makedirs(outdir, exist_ok=True)
        np.save(os.path.join(outdir, 'x.npy'), x)
        np.save(os.path.join(outdir, 'bounds.npy'), bounds)
        with open(os.path.join(outdir, 'config.json'), 'w') as f:
            json.dump(dict(cfg, dt=dt, dx=dx), f, indent=2, default=float)
        np.save(os.path.join(outdir, 'U0.npy'), U)

    # Upwind needs a flux for unfitted groups (zero would trap their mass).
    upwind = sp.get('flux', 'kt') == 'upwind'
    hist = {k: [] for k in ('t', 'mass', 'py', 'e', 'Pxy_L', 'Pxy_R', 'Q_L', 'Q_R',
                            'qw_L', 'qw_R', 'n_fail')}
    wall_t0 = time.perf_counter()
    H_L = H_R = None
    for step in range(1, n_steps + 1):
        # 1. Fit every (cell, group); the ghost rows are redone in step 2.
        lam_fit, ok = fit_cells_analytic(U, lam_cache, bounds, sp['rho_floor'], sp['n_sigma'])

        # 2. Ghosts (they feed only the first interior slopes), from this
        #    step's wall-adjacent cells; a diffuse ghost needs cell 1's flux for
        #    n_w. Then refit just the two ghost rows.
        F1L = calc_flux_analytical(lam_fit[1], bounds, G, U[1], True, upwind)
        F1R = calc_flux_analytical(lam_fit[-2], bounds, G, U[-2], True, upwind)
        U[0] = wall_L.ghost_state(U[1], U[2], F1L)
        U[-1] = wall_R.ghost_state(U[-2], U[-3], F1R)
        gi = [0, numXj - 1]
        lam_g, ok_g = fit_cells_analytic(U[gi], lam_cache[gi], bounds, sp['rho_floor'], sp['n_sigma'])
        lam_fit[gi], ok[gi] = lam_g, ok_g
        lam_cache = lam_fit

        # 3. Collisions, interior cells only.
        k_c = np.zeros_like(U)
        if collisions == 'mc':
            args = (bounds, sp['n_coll'], dom, sigma_hat, omega, alpha, sp['n_sigma'], sp['n_fine'])
            cells = range(1, numXj - 1)
            if n_jobs == 1:
                res = [_cell_collide(i, U[i], lam_fit[i], ok[i], *args) for i in cells]
            else:
                with parallel_backend('loky', inner_max_num_threads=1):
                    res = Parallel(n_jobs=n_jobs)(
                        delayed(_cell_collide)(i, U[i], lam_fit[i], ok[i], *args) for i in cells)
            for i, c in res:
                k_c[i] = c
            k_c[:, :, 3] = 0.0           # no z-shear: pz rates are pure noise
        elif collisions == 'slab':
            k_c[1:-1] = fast_rates(U[1:-1], lam_fit[1:-1], ok[1:-1])

        # 4. Group fluxes (py on), ghosts included for the slopes.
        F = np.empty_like(U)
        for i in range(numXj):
            F[i] = calc_flux_analytical(lam_fit[i], bounds, G, U[i], True, upwind)

        # 5-6. Wall fluxes, transport, update.
        H_L = wall_L.flux(F[1])
        H_R = wall_R.flux(F[-2])
        k_f = KT_central2(U, F, numXj, G, dt, dx, bounds, sp['theta'], H_left=H_L, H_right=H_R,
                          flux=sp.get('flux', 'kt'))
        U += (k_f + k_c) * dt

        if step % every == 0 or step == n_steps:
            t = step * dt
            tot = totals(U)
            PL, QL, qL = _wall_report(H_L, uw_L)
            PR, QR, qR = _wall_report(H_R, uw_R)
            n_fail = int((~ok[1:-1] & (U[1:-1, :, 0] > sp['rho_floor'])).sum())
            for k, v in zip(hist, (t, tot[0], tot[2], tot[4], PL, PR, QL, QR, qL, qR, n_fail)):
                hist[k].append(v)
            say(f't {t:8.3f}  mass {tot[0]/tot0[0]-1:+.2e}  P_xy L/R {PL:+.5f} {PR:+.5f}  '
                f'q_wall L/R {qL:+.5f} {qR:+.5f}  fit fails {n_fail}  '
                f'({time.perf_counter()-wall_t0:.0f} s)', flush=True)
            if outdir:
                _, tau, q = cell_diagnostics(U, lam_fit, ok, bounds, sp['n_sigma'], sp['n_fine'])
                np.save(os.path.join(outdir, f'U{step}.npy'), U)
                np.save(os.path.join(outdir, f'tau{step}.npy'), tau)
                np.save(os.path.join(outdir, f'q{step}.npy'), q)
                np.savez(os.path.join(outdir, 'history.npz'), **{k: np.array(v) for k, v in hist.items()})

    # Summary.
    c = U[1:-1].sum(axis=1)
    n = c[:, 0]
    uy = c[:, 2] / n
    T = 2.0 / 3.0 * (c[:, 4] / n - (c[:, 1] ** 2 + c[:, 2] ** 2) / n ** 2)
    if fast_rates is not None:
        st = fast_rates.stats
        say(f"slab collisions: {st['pairs']} pairs, OOD {st['ood'] / max(st['pairs'], 1):.3%}, "
            f"guard redone {st['bad']}; ms/step " + ', '.join(f'{k} {v / n_steps * 1e3:.1f}'
                                                             for k, v in fast_rates.timers.items()))
    out = dict(x=x[1:-1], n=n, uy=uy, T=T, U=U, bounds=bounds, dt=dt, dx=dx,
               hist={k: np.array(v) for k, v in hist.items()},
               H_L=H_L, H_R=H_R, mass_drift=float(totals(U)[0] / tot0[0] - 1.0),
               oracle=free_molecular_oracle(walls, float(tot0[0] / gap)))
    say(f'slip: uy(cell 1) - u_w,L = {uy[0]-uw_L:+.5f}, u_w,R - uy(cell N) = {uw_R-uy[-1]:+.5f}')
    say(f'T jump: T(cell 1) = {T[0]:.5f}, T(cell N) = {T[-1]:.5f}')
    if out['oracle'] is not None and collisions == 'off':
        o = out['oracle']
        PL, QL, _ = _wall_report(H_L, uw_L)
        say(f"free-molecular oracle: P_xy {o['P_xy']:+.6f} (got {PL:+.6f}, "
            f"{PL/o['P_xy']-1 if o['P_xy'] else float('nan'):+.2e}), "
            f"Q {o['Q']:+.6f} (got {QL:+.6f})")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--outdir', default=os.environ.get('MGME_OUTDIR', 'simulation_data_couette'))
    ap.add_argument('--t-end', type=float, default=None)
    ap.add_argument('--max-steps', type=int, default=0)
    ap.add_argument('--collisions', choices=['mc', 'off', 'slab'], default=None)
    ap.add_argument('--slab-model', default=None, help="gain network tag for --collisions slab (default s192w)")
    ap.add_argument('--gap', type=float, default=None, help='gap in lambda_ref (Kn_ref = 1/gap)')
    ap.add_argument('--num-cells', type=int, default=None)
    ap.add_argument('--cuts', default=None, help='comma-separated interior vx cuts, e.g. -1,0,1')
    ap.add_argument('--n-coll', type=int, default=None)
    ap.add_argument('--ic', choices=['rest', 'linear'], default=None)
    ap.add_argument('--flux', choices=['kt', 'upwind'], default=None,
                    help="interior interface flux: KT/Rusanov or per-group upwind")
    ap.add_argument('--tw', default=None, help='wall temperatures LEFT,RIGHT (diffuse/maxwell walls)')
    ap.add_argument('--uw', default=None, help='wall y-velocities LEFT,RIGHT, e.g. 0,0 for Fourier')
    ap.add_argument('--vbox', default=None,
                    help='velocity-box half-widths CX,CY,CZ (symmetric), e.g. 6,6,6')
    a = ap.parse_args(argv)
    cfg = default_config()
    sp, phys = cfg['SIMULATION_PARAMS'], cfg['PHYS_SPACE']
    for key, val in [('t_end', a.t_end), ('collisions', a.collisions), ('n_coll', a.n_coll), ('ic', a.ic),
                     ('flux', a.flux), ('slab_model', a.slab_model)]:
        if val is not None:
            sp[key] = val
    if a.gap is not None:
        phys['gap'] = a.gap
    if a.num_cells is not None:
        phys['num_cells'] = a.num_cells
    if a.cuts:
        cfg['PARTITION']['vx_cuts'] = [float(c) for c in a.cuts.split(',')]
    for opt, key in [(a.tw, 'T_w'), (a.uw, 'u_w')]:
        if opt:
            lr = [float(v) for v in opt.split(',')]
            if len(lr) != 2:
                raise SystemExit(f'--{key.replace("_", "").lower()} needs LEFT,RIGHT')
            cfg['WALLS']['left'][key], cfg['WALLS']['right'][key] = lr
    if a.vbox:
        cx, cy, cz = (float(v) for v in a.vbox.split(','))
        cfg['VELOCITY_SPACE'].update(cx_range=(-cx, cx), cy_range=(-cy, cy), cz_range=(-cz, cz))
    run(cfg, outdir=a.outdir, max_steps=a.max_steps)


if __name__ == '__main__':
    main()
