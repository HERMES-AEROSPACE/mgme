"""First TT-cross surrogate try: group moments -> collide() output, near equilibrium.

SETUP
-----
Maxwellian (n=1, u=0, T=1) on the 0-D domain, split once at vx = 0 -> G = 2
groups, 10 moment inputs. The input is a perturbation about the equilibrium
group moments, scaled per component by residual_scale:

    mu[a, k] = mu_eq[a, k] + delta * s[a, k] * x[a, k],   x in [-1, 1]^10

on a Chebyshev-Lobatto grid of n nodes per input. The output is collide()'s
rate for every (group, moment), also divided by s[a, k], so it reads as a
relative rate. Default (--mode per-output): one scalar TT per output, all
sharing one oracle cache keyed by input multi-index (each call serves all 10
outputs). --mode joint puts the output index as TT mode 0 instead -- one TT,
but an affine map then needs rank ~ 1 + (#inputs right of the cut), up to 11.
An affine-LSQ baseline on the same number of calls is reported alongside.

The oracle is the live MC kernel with fresh random numbers on every call, so
TT-cross sees noise. There is no deterministic reference, so "truth" at the
validation points is the mean of R independent calls.

WHAT TO READ IN THE OUTPUT (per delta)
--------------------------------------
  signal   rms of the reference over validation points (what there is to learn)
  noise    rms(single call - reference): one oracle call's own error
  TT err   rms(TT - reference), at the raw cross ranks and after truncation
TT err ~ signal  -> learned nothing.   TT err < noise -> it is denoising.
The signal should scale ~ delta (linear response around equilibrium) while the
noise does not, so the sweep is a signal-to-noise sweep.

USAGE
-----
    python3 -m src.collision_table.tt_equilibrium
    python3 -m src.collision_table.tt_equilibrium --deltas 0.01 0.1 --budget 1500
"""
import argparse
import json
import os
import time

import numpy as np
import teneva

from ..amr import fit_maxent_weights
from ..physics import initial_conditions as IC
from ..physics.collide import collide, seed_collide
from ..physics.maxent import residual_scale
from ..scripts.validate_0d import DOMAIN, KEY_TYPE, build_tree

RESULTS_DIR = os.path.join(os.path.dirname(__file__), 'results')
LO = DOMAIN[:, 0]
HI = DOMAIN[:, 1]
OMEGA = 1.0
ALPHA = 1.0
NAMES = ['n', 'px', 'py', 'pz', 'e']


def equilibrium_split(spacing):
    root = build_tree(IC.get_initial_condition('maxwellian'), refine=False,
                      spacing=spacing)
    root.split_at(0.0, 0)
    leaves = root.get_leaves()
    # split_at fits children from the parent's samples; refit each from its own mu
    for l in leaves:
        w, lam, x, y, z = fit_maxent_weights(l.mu, l.xbounds, l.ybounds, l.zbounds, l.lam)
        l.w, l.lam, l.x_s, l.y_s, l.z_s = w, lam, x, y, z
    return leaves


class Oracle:
    """x (G*5,) in [-1,1] -> relative collision rates (G*5,). Counts calls."""

    def __init__(self, leaves, delta, n_coll):
        self.leaves = leaves
        self.mu_eq = np.array([l.mu for l in leaves])               # (G, 5)
        self.scale = np.array([residual_scale(m) for m in self.mu_eq])
        self.lam_eq = [l.lam.copy() for l in leaves]
        self.bounds = np.array([[*l.xbounds, *l.ybounds, *l.zbounds] for l in leaves])
        self.delta = delta
        self.n_coll = n_coll
        self.calls = 0
        self.fails = 0

    def __call__(self, x):
        self.calls += 1
        G = len(self.leaves)
        mu = self.mu_eq + self.delta * self.scale * np.asarray(x).reshape(G, 5)
        parts = []
        for a, l in enumerate(self.leaves):
            r = fit_maxent_weights(mu[a], l.xbounds, l.ybounds, l.zbounds, self.lam_eq[a])
            if r is None:
                self.fails += 1
                return np.full(G * 5, np.nan)
            parts.append(r)
        w = np.concatenate([p[0] for p in parts])
        xs = np.concatenate([p[2] for p in parts])
        ys = np.concatenate([p[3] for p in parts])
        zs = np.concatenate([p[4] for p in parts])
        c = np.array(collide(xs, ys, zs, w, len(w), self.bounds, G, self.n_coll,
                             LO[0], HI[0], LO[1], HI[1], LO[2], HI[2], KEY_TYPE,
                             1.0, OMEGA, ALPHA))                    # (5, G)
        return (c.T / self.scale).ravel()                            # (G*5,) group-major


def cheb_nodes(n):
    return np.cos(np.pi * np.arange(n) / (n - 1))


def make_tensor_fn(oracle, nodes):
    """teneva f(I): I[:, 0] = output index, I[:, 1:] = input grid indices."""
    cache = {}

    def f(I):
        out = np.empty(len(I))
        for s, row in enumerate(I):
            key = tuple(row[1:])
            if key not in cache:
                cache[key] = oracle(nodes[np.array(key)])
            out[s] = cache[key][row[0]]
        return out

    return f, cache


def rms(a):
    return float(np.sqrt(np.mean(np.square(a))))


def run_delta(leaves, delta, args, rng):
    G = len(leaves)
    d_in = G * 5
    nodes = cheb_nodes(args.n)
    oracle = Oracle(leaves, delta, args.n_coll)
    f, cache = make_tensor_fn(oracle, nodes)

    t0 = time.perf_counter()
    if args.mode == 'joint':
        Y0 = teneva.rand([d_in] + [args.n] * d_in, r=args.r0)
        Ys = [teneva.cross(f, Y0, m=args.budget, dr_min=1, dr_max=args.dr_max, info={})]
    else:
        # One scalar TT per output; all share the oracle cache.
        Ys = []
        for k in range(d_in):
            fk = lambda I, k=k: f(np.hstack([np.full((len(I), 1), k), I]))
            Y0 = teneva.rand([args.n] * d_in, r=args.r0)
            Ys.append(teneva.cross(fk, Y0, m=args.budget, dr_min=1,
                                   dr_max=args.dr_max, info={}))
    t_cross = time.perf_counter() - t0
    n_train = len(cache)

    # Affine least-squares baseline on the SAME number of oracle calls, at
    # random grid points: near equilibrium the true map should be ~ L x + b.
    Jl = rng.integers(0, args.n, size=(n_train, d_in))
    Xl = nodes[Jl]
    Yl = np.array([oracle(x) for x in Xl])
    A = np.hstack([Xl, np.ones((n_train, 1))])
    coef, *_ = np.linalg.lstsq(A, Yl, rcond=None)

    # Validation: random input grid points, R independent calls each.
    J = rng.integers(0, args.n, size=(args.n_val, d_in))
    calls = np.array([[oracle(nodes[j]) for _ in range(args.R)] for j in J])  # (V, R, 10)
    ref = calls.mean(axis=1)                                                # (V, 10)
    single = calls[:, 0, :]

    def tt_predict(Yt):
        if args.mode == 'joint':
            I = np.array([[k, *j] for j in J for k in range(d_in)])
            return teneva.get_many(Yt[0], I).reshape(len(J), d_in)
        return np.stack([teneva.get_many(Y, J) for Y in Yt], axis=1)

    lin_err = np.hstack([nodes[J], np.ones((len(J), 1))]) @ coef - ref
    out = {
        'delta': delta, 'mode': args.mode, 'n_train_calls': n_train,
        'cross_seconds': t_cross, 'fit_failures': oracle.fails,
        'signal': rms(ref),
        'noise_single': rms(single - ref) * np.sqrt(args.R / (args.R - 1)),
        'ref_noise': rms(single - ref) / np.sqrt(args.R - 1),
        'per_output_signal': np.sqrt(np.mean(ref**2, axis=0)).tolist(),
        'affine_err': rms(lin_err),
        'per_output_affine_err': np.sqrt(np.mean(lin_err**2, axis=0)).tolist(),
        'tt': [],
    }
    for tol in [None] + args.trunc:
        Yt = Ys if tol is None else [teneva.truncate(Y, tol) for Y in Ys]
        err = tt_predict(Yt) - ref
        out['tt'].append({'trunc': tol,
                          'max_rank': int(max(max(teneva.ranks(Y)) for Y in Yt)),
                          'ranks': teneva.ranks(Yt[0]).tolist(),
                          'err': rms(err),
                          'per_output_err': np.sqrt(np.mean(err**2, axis=0)).tolist()})

    # Equilibrium point itself: the true rate is 0, so the mean is a bias check.
    c0 = np.array([oracle(np.zeros(d_in)) for _ in range(args.R)])
    out['eq_mean'] = c0.mean(axis=0).tolist()
    out['eq_std'] = c0.std(axis=0, ddof=1).tolist()
    return out


def report(o, G):
    print(f"\ndelta={o['delta']:g}  [{o['mode']}]  train calls={o['n_train_calls']}  "
          f"({o['cross_seconds']:.0f} s)  fit failures={o['fit_failures']}")
    print(f"  signal {o['signal']:.3e}   noise(1 call) {o['noise_single']:.3e}   "
          f"SNR {o['signal']/o['noise_single']:.2f}   (ref noise {o['ref_noise']:.1e})")
    for t in o['tt']:
        lab = 'raw' if t['trunc'] is None else f"trunc {t['trunc']:g}"
        print(f"  TT {lab:12s} err {t['err']:.3e}  err/signal {t['err']/o['signal']:.2f}  "
              f"err/noise {t['err']/o['noise_single']:.2f}  max rank {t['max_rank']}  "
              f"ranks[0] {t['ranks']}")
    a = o['affine_err']
    print(f"  affine LSQ       err {a:.3e}  err/signal {a/o['signal']:.2f}  "
          f"err/noise {a/o['noise_single']:.2f}")
    lab = [f'{NAMES[k]}{a}' for a in range(G) for k in range(5)]
    sig = o['per_output_signal']
    raw = o['tt'][0]['per_output_err']
    print('  per output   ' + ' '.join(f'{s:>9s}' for s in lab))
    print('  signal       ' + ' '.join(f'{v:9.2e}' for v in sig))
    print('  TT raw err   ' + ' '.join(f'{v:9.2e}' for v in raw))
    print('  affine err   ' + ' '.join(f'{v:9.2e}' for v in o['per_output_affine_err']))
    print('  eq mean      ' + ' '.join(f'{v:9.2e}' for v in o['eq_mean']))
    print('  eq std       ' + ' '.join(f'{v:9.2e}' for v in o['eq_std']))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--deltas', type=float, nargs='+', default=[1e-3, 1e-2, 1e-1])
    ap.add_argument('--n', type=int, default=5, help='Chebyshev nodes per input')
    ap.add_argument('--n-coll', type=int, default=200000)
    ap.add_argument('--spacing', type=float, default=0.1)
    ap.add_argument('--budget', type=int, default=20000,
                    help='teneva cross request budget (tensor entries, not oracle calls)')
    ap.add_argument('--mode', choices=['joint', 'per-output'], default='per-output',
                    help='joint: output index is TT mode 0; per-output: one TT each')
    ap.add_argument('--r0', type=int, default=2)
    ap.add_argument('--dr-max', type=int, default=1)
    ap.add_argument('--trunc', type=float, nargs='*', default=[1e-1, 3e-1])
    ap.add_argument('--n-val', type=int, default=60)
    ap.add_argument('--R', type=int, default=8, help='oracle repeats per validation point')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args(argv)

    seed_collide(args.seed)
    rng = np.random.default_rng(args.seed)
    leaves = equilibrium_split(args.spacing)
    G = len(leaves)
    print(f'G={G}, inputs={G*5}, grid {args.n}^{G*5}, n_coll={args.n_coll}')

    results = []
    for delta in args.deltas:
        o = run_delta(leaves, delta, args, rng)
        report(o, G)
        results.append(o)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, 'tt_equilibrium.json')
    with open(path, 'w') as fh:
        json.dump({'args': vars(args), 'results': results}, fh, indent=1)
    print(f'\nwrote {path}')


if __name__ == '__main__':
    main()
