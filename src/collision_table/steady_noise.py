"""Steady-state MC noise of group moments under the full 0-D loop.

QUESTION
--------
noise_scaling.py confirmed the PER-STEP noise of collide():

    eps_step = dt * W^2 * sqrt(p_a * E_a[phi^2]) / (sqrt(n_coll) * s_a)   (omega = 1)

What the closure, the coarsen veto and any diagnostic actually see is the noise
CARRIED in mu, which accumulates step to step but is pulled back by the
collisions themselves. If the pull-back on group a's moment is a linear
relaxation at rate lam_a, the moment is an AR(1) process

    x_{t+1} = rho x_t + eps_step xi_t,   rho = 1 - lam_a dt

with stationary spread  eps_ss = eps_step / sqrt(1 - rho^2) ~ eps_step / sqrt(2 lam_a dt).
The working guess was lam_a ~ nu (= W sigma), i.e. amplification ~2.2 at
nu*dt = 0.1. Here both the amplification and lam_a are MEASURED.

SETUP
-----
Equilibrium Maxwellian, force-split to a uniform octree (a Maxwellian has
KL = 0, so initial_refine alone would leave one group), relaxed with
validate_0d.relax -- the driver's collide -> Euler -> refit loop -- with an
ensemble of seeds. The exact answer is "nothing moves", so every deviation of
mu from its ensemble/time mean is noise (plus any closure drift, reported
separately as the mean offset from the initial moments).

USAGE
-----
    python3 -m src.collision_table.steady_noise
    python3 -m src.collision_table.steady_noise --levels 2 --n-coll 20000 --seeds 4 --steps 200
"""
import argparse
import csv
import os
import time

import numpy as np
from joblib import Parallel, delayed

from ..config_0d import COLLISION_PARAMS
from ..physics import initial_conditions as IC
from ..physics.maxent import residual_scale
from ..scripts.validate_0d import build_tree, relax

RESULTS_DIR = os.path.join(os.path.dirname(__file__), 'results')
DT = COLLISION_PARAMS['dt']
MOMENTS = {0: 'n', 1: 'px', 4: 'e'}


def one_run(level, n_coll, seed, n_steps):
    root = build_tree(IC.get_initial_condition('maxwellian'), refine=False,
                      force_levels=level)
    leaves = root.get_leaves()
    mu0 = np.array([l.mu for l in leaves])
    W = mu0[:, 0].sum()
    p = mu0[:, 0] / W

    # Predicted eps_step per (group, moment), omega = 1: E_a[phi^2] is the
    # leaf's own weighted sample mean, no pair draw needed.
    pred = np.full((len(leaves), 5), np.nan)
    scale = np.full((len(leaves), 5), np.nan)
    for a, l in enumerate(leaves):
        s = residual_scale(l.mu)
        if l.is_empty or s is None:
            continue
        scale[a] = s
        phi = {0: np.ones_like(l.w), 1: l.x_s, 4: l.x_s**2 + l.y_s**2 + l.z_s**2}
        for k in MOMENTS:
            Ea = np.sum(l.w * phi[k]**2) / l.w.sum()
            pred[a, k] = DT * W**2 * np.sqrt(p[a] * Ea) / (np.sqrt(n_coll) * s[k])

    hist = []
    relax(root, n_steps, n_coll=n_coll, seed=seed,
          record=lambda step, r, row: hist.append(np.array([l.mu for l in r.get_leaves()])))
    return dict(mu=np.array(hist), mu0=mu0, p=p, pred=pred, scale=scale, W=W)


def analyse(runs, burn):
    """Per-group stationary spread, AR(1) rho, and closure drift."""
    mu = np.stack([r['mu'][burn:] for r in runs])          # (S, T, G, 5)
    mu0, p, pred, scale = runs[0]['mu0'], runs[0]['p'], runs[0]['pred'], runs[0]['scale']
    out = {}
    for k in MOMENTS:
        x = mu[..., k] / scale[None, None, :, k]           # (S, T, G)
        mean = x.mean(axis=(0, 1))
        dev = x - mean
        ss = dev.std(axis=(0, 1), ddof=1)
        rho = (np.sum(dev[:, 1:] * dev[:, :-1], axis=(0, 1))
               / np.sum(dev[:, :-1]**2, axis=(0, 1)))
        innov = (dev[:, 1:] - rho * dev[:, :-1]).std(axis=(0, 1), ddof=1)
        drift = mean - mu0[:, k] / scale[:, k]
        out[k] = dict(ss=ss, rho=rho, innov=innov, drift=drift, pred=pred[:, k])
    return p, out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--levels', type=int, nargs='+', default=[2, 3])
    ap.add_argument('--n-coll', type=int, nargs='+', default=[20000, 200000])
    ap.add_argument('--seeds', type=int, default=6)
    ap.add_argument('--steps', type=int, default=400)
    ap.add_argument('--burn', type=int, default=100)
    ap.add_argument('--jobs', type=int, default=24)
    args = ap.parse_args(argv)

    configs = [(L, n, s) for L in args.levels for n in args.n_coll
               for s in range(args.seeds)]
    t0 = time.perf_counter()
    results = Parallel(n_jobs=args.jobs)(
        delayed(one_run)(L, n, 100 + s, args.steps) for L, n, s in configs)
    print(f'{len(configs)} runs in {time.perf_counter() - t0:.0f}s')

    nu_dt = None
    rows = []
    for L in args.levels:
        for n_coll in args.n_coll:
            runs = [r for (LL, nn, _), r in zip(configs, results)
                    if LL == L and nn == n_coll]
            nu_dt = runs[0]['W'] * DT                         # sigma = 1
            p, out = analyse(runs, args.burn)
            G = len(p)
            print(f'\nG={G} n_coll={n_coll}  nu*dt={nu_dt:.3f}  '
                  f'(lam=nu would give amplification {1/np.sqrt(1-(1-nu_dt)**2):.2f})')
            print('    log10(p)  groups | innov/pred  ss/pred  amp=ss/innov  '
                  'lam_dt/nu_dt  1/sqrt(1-rho^2) | |drift|/ss   [mass]')
            o = out[0]
            for lo in range(-8, 1):
                m = (p >= 10.0**(lo - 1)) & (p < 10.0**lo) & np.isfinite(o['pred'])
                if not m.any():
                    continue
                med = lambda v: np.nanmedian(v[m])
                print(f'    [{lo-1:3d},{lo:3d})  {m.sum():5d} | '
                      f'{med(o["innov"]/o["pred"]):9.3f}  {med(o["ss"]/o["pred"]):7.3f}  '
                      f'{med(o["ss"]/o["innov"]):11.3f}  {med((1-o["rho"])/nu_dt):11.3f}  '
                      f'{med(1/np.sqrt(1-o["rho"]**2)):14.3f} | '
                      f'{med(np.abs(o["drift"])/o["ss"]):9.3f}')
            for a in range(G):
                row = dict(G=G, level=L, n_coll=n_coll, group=a, p=p[a])
                for k, name in MOMENTS.items():
                    for q in ('ss', 'rho', 'innov', 'drift', 'pred'):
                        row[f'{q}_{name}'] = out[k][q][a]
                rows.append(row)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, 'steady_noise.csv')
    with open(path, 'w', newline='') as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    print(f'\nwrote {path}')


if __name__ == '__main__':
    main()
