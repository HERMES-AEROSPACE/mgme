"""Measure collide()'s per-group MC noise and test the predicted scaling.

PREDICTION (derived, under test here)
-------------------------------------
collide() estimates group a's collision term as a mean over n_coll iid pairs.
Each draw contributes X = 1/2 W^2 sigma g^e [phi(v1')1_a + phi(v2')1_a
- phi(v1)1_a - phi(v2)1_a], with e = 2 - 2*omega. Assume the gain side
contributes about as much variance as the loss side, and ignore cross terms
(within-group scattering cancels a little). Then

    Var X ~= (1/2 W^2 sigma)^2 * 4 p_a E[g^(2e) phi(v1)^2 | v1 in a]

and the per-step noise, relative to the group's own moment scale s_k, is

    eps_step = dt * W^2 sigma * sqrt(p_a * E_a[g^(2e) phi^2]) / (sqrt(n_coll) * s_k)

For mass with omega = 1 this reduces to  nu*dt / sqrt(n_coll * p_a),  nu = W sigma.
s_k is residual_scale(mu_a): [n, n c, n c, n c, e], c = sqrt(e/n).

WHAT IS MEASURED
----------------
Frozen trees (uniform BKW octrees at several levels), collide() with S seeds,
std over seeds of dt*coll[k, a] / s_k. The conditional expectations E_a[...]
come from a separate numpy draw of pairs from the same weight CDF.
The ratio measured/predicted is reported, binned by p_a. A ratio that is ~1
and flat in p_a, n_coll, G and omega confirms the formula.

USAGE
-----
    python3 -m src.collision_table.noise_scaling
    python3 -m src.collision_table.noise_scaling --levels 1 2 --seeds 20 --omega 1.0
"""
import argparse
import csv
import os
import time

import numpy as np

from ..config_0d import COLLISION_PARAMS
from ..physics import initial_conditions as IC
from ..physics.collide import collide, seed_collide
from ..physics.maxent import residual_scale
from ..scripts.validate_0d import DOMAIN, KEY_TYPE, build_tree
from .time_collide import flatten

RESULTS_DIR = os.path.join(os.path.dirname(__file__), 'results')
DT = COLLISION_PARAMS['dt']
ALPHA = COLLISION_PARAMS['alpha']
LO = DOMAIN[:, 0]
HI = DOMAIN[:, 1]
SIGMA = 1.0                      # 0-D driver's sigma_coeff_hat
MOMENTS = {0: 'n', 1: 'px', 4: 'e'}


def run(state, n_coll, omega):
    _, bounds_list, x, y, z, w = state
    return np.array(collide(x, y, z, w, len(w), bounds_list, len(bounds_list), n_coll,
                            LO[0], HI[0], LO[1], HI[1], LO[2], HI[2], KEY_TYPE, SIGMA,
                            omega, ALPHA))


def owner_array(leaves):
    """Leaf index (into the all-leaves list) of every active sample node."""
    out = []
    for i, l in enumerate(leaves):
        if not l.is_empty:
            out.append(np.full(len(l.w), i, dtype=np.int64))
    return np.concatenate(out)


def predict(state, owner, omega, n_coll, n_pairs, rng):
    """Predicted eps_step per (moment k, group a); also p_a and s_a."""
    leaves, _, x, y, z, w = state
    G = len(leaves)
    W = w.sum()
    cdf = np.cumsum(w) / W
    i1 = np.minimum(np.searchsorted(cdf, rng.random(n_pairs)), len(w) - 1)
    i2 = np.minimum(np.searchsorted(cdf, rng.random(n_pairs)), len(w) - 1)
    keep = i1 != i2
    i1, i2 = i1[keep], i2[keep]
    g = np.sqrt((x[i2] - x[i1])**2 + (y[i2] - y[i1])**2 + (z[i2] - z[i1])**2)
    e = 2.0 - 2.0 * omega
    g2e = g**(2 * e)
    phi = {0: np.ones_like(g), 1: x[i1], 4: x[i1]**2 + y[i1]**2 + z[i1]**2}

    a1 = owner[i1]
    cnt = np.bincount(a1, minlength=G)
    pred = {}
    mu = np.array([l.mu for l in leaves])
    p = mu[:, 0] / mu[:, 0].sum()
    scale = np.array([residual_scale(m) if residual_scale(m) is not None
                      else np.full(5, np.nan) for m in mu])
    for k in MOMENTS:
        Ea = np.bincount(a1, weights=g2e * phi[k]**2, minlength=G) / np.maximum(cnt, 1)
        pk = DT * W**2 * SIGMA * np.sqrt(p * Ea) / (np.sqrt(n_coll) * scale[:, k])
        pk[cnt == 0] = np.nan          # never drawn: no estimate of E_a
        pred[k] = pk
    return pred, p, scale, cnt


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--levels', type=int, nargs='+', default=[1, 2, 3, 4])
    ap.add_argument('--n-coll', type=int, nargs='+', default=[20000, 200000])
    ap.add_argument('--omega', type=float, nargs='+', default=[1.0, 0.7])
    ap.add_argument('--seeds', type=int, default=30)
    ap.add_argument('--pairs', type=int, default=4_000_000,
                    help='numpy pairs for the conditional expectations')
    args = ap.parse_args(argv)

    f0 = IC.get_initial_condition('bkw')
    rng = np.random.default_rng(12345)
    run(flatten(build_tree(f0, refine=False, force_levels=1)), 100, 1.0)  # JIT

    rows = []
    for level in args.levels:
        root = build_tree(f0, refine=False, force_levels=level)
        state = flatten(root)
        owner = owner_array(state[0])
        G = len(state[0])
        for omega in args.omega:
            for n_coll in args.n_coll:
                t0 = time.perf_counter()
                pred, p, scale, _ = predict(state, owner, omega, n_coll, args.pairs, rng)
                samples = np.empty((args.seeds, 5, G))
                for s in range(args.seeds):
                    seed_collide(1000 + s)
                    samples[s] = run(state, n_coll, omega)
                std = DT * samples.std(axis=0, ddof=1)          # (5, G)
                for a, leaf in enumerate(state[0]):
                    if leaf.is_empty:
                        continue
                    row = dict(G=G, level=level, omega=omega, n_coll=n_coll, group=a,
                               p=p[a], hits=n_coll * p[a])
                    for k, name in MOMENTS.items():
                        meas = std[k, a] / scale[a, k]
                        row[f'meas_{name}'] = meas
                        row[f'pred_{name}'] = pred[k][a]
                        row[f'ratio_{name}'] = meas / pred[k][a]
                    rows.append(row)
                print(f'G={G:5d} omega={omega} n_coll={n_coll:7d}  '
                      f'({time.perf_counter() - t0:.1f}s)')
                summarize([r for r in rows if r['G'] == G and r['omega'] == omega
                           and r['n_coll'] == n_coll])

    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, 'noise_scaling.csv')
    with open(path, 'w', newline='') as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    print(f'\nwrote {path}')


def summarize(rows):
    """Median measured/predicted ratio, binned by decade of p_a."""
    p = np.array([r['p'] for r in rows])
    hits = np.array([r['hits'] for r in rows])
    print('    log10(p)   groups  min hits | ratio n   ratio px  ratio e')
    for lo in range(-8, 1):
        m = (p >= 10.0**(lo - 1)) & (p < 10.0**lo)
        if not m.any():
            continue
        r = {k: np.nanmedian([rows[i][f'ratio_{k}'] for i in np.where(m)[0]])
             for k in MOMENTS.values()}
        print(f'    [{lo-1:3d},{lo:3d})  {m.sum():6d}  {hits[m].min():8.1f} | '
              f'{r["n"]:7.3f}  {r["px"]:8.3f}  {r["e"]:7.3f}')


if __name__ == '__main__':
    main()
