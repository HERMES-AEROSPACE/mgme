"""Pair-decomposed surrogate vs the monolithic one, bimodal 2-group box.

One surrogate per group pair (b, c) -- (0,0), (0,1), (1,1) -- fed only that
pair's inputs (5 for a self pair, 10 for the cross pair) and predicting the
rate the pair deposits into groups 0..G-2. Group G-1 is minus their sum in
RAW units, so every pair surrogate, and therefore the assembled rate, conserves
n, p, e exactly whatever the fit error. The assembled surrogate is

    rate(mu) = sum_{b <= c} P^{bc}(mu_b, mu_c).

EQUAL-COST COMPARISON with tt_bimodal.py's monolithic fit: the SAME box, the
same number of training points, and per point 3 pairs at n_coll/3 each, so the
collisions spent equal one collide() call per point. Scored against the SAME
validation references (tt_bimodal_fit.npz: R-call means of collide(), valid
targets because E[sum of pairs] = E[collide] -- checked in pair_oracle.py).

STAGES
    sample   MC-evaluate the pair oracle on the training points -> pair_fit.npz
    score    fit per-pair surrogates, assemble, score next to the monolithic
             models refit from tt_bimodal_fit.npz, then roll both out.

USAGE
-----
    python3 -m src.collision_table.tt_bimodal trajectory   # if not already
    python3 -m src.collision_table.tt_bimodal fit --tt     # monolithic + validation sets
    OMP_NUM_THREADS=1 python3 -m src.collision_table.pair_fit sample
    python3 -m src.collision_table.pair_fit score --tt
"""
import argparse
import os
import time

import numpy as np

from .pair_oracle import PairOracle, fit_one
from .tt_bimodal import (D, FIT, G, RESULTS_DIR, TRAJ, Box, PolySurrogate,
                         TTSurrogate, label, make_models, rms, score, split_leaves)
from ..physics.collide import seed_collide

PAIR_NPZ = os.path.join(RESULTS_DIR, 'pair_fit.npz')
PAIRS = [(b, c) for b in range(G) for c in range(b, G)]


def pair_inputs(b, c):
    """Flat indices of x that pair (b, c) sees: group b's 5, then group c's 5."""
    idx = list(range(5 * b, 5 * b + 5))
    if c != b:
        idx += list(range(5 * c, 5 * c + 5))
    return np.array(idx)


# --------------------------------------------------------------- sample

def stage_sample(args):
    seed_collide(args.seed)
    rng = np.random.default_rng(args.seed + 1)      # different points from the monolithic set
    box = Box(args)
    po = PairOracle(split_leaves('maxwellian', args.spacing), args.n_coll)
    n_pair = args.n_coll // len(PAIRS) if args.n_coll_pair is None else args.n_coll_pair
    print(f'{len(PAIRS)} pairs x n_coll {n_pair} per training point '
          f'(= {len(PAIRS) * n_pair} collisions; monolithic used {args.n_coll})')

    X = rng.uniform(-1.0, 1.0, size=(args.n_train, D))
    Y = np.full((args.n_train, len(PAIRS), G, 5), np.nan)
    t0 = time.perf_counter()
    for i, x in enumerate(X):
        mu = box.mu(x)
        lam = box.warm(mu)
        fits = [fit_one(mu[a], *po.kern.boxes[a], lam[a]) for a in range(G)]
        if any(f is None for f in fits):
            continue
        for p, (b, c) in enumerate(PAIRS):
            Y[i, p] = po.pair(b, c, fits[b], fits[c], n_pair) / box.s      # (G, 5), rate / s
        if (i + 1) % 500 == 0:
            print(f'  {i + 1}/{args.n_train}  {time.perf_counter() - t0:.0f} s', flush=True)
    ok = ~np.isnan(Y).any(axis=(1, 2, 3))
    print(f'{ok.sum()} points ({(~ok).sum()} fit failures dropped), {time.perf_counter() - t0:.0f} s')
    np.savez(PAIR_NPZ, X=X[ok], Y=Y[ok], n_pair=n_pair, s=box.s)
    print(f'wrote {PAIR_NPZ}')


# --------------------------------------------------------------- surrogates

class PairSurrogate:
    """Fit group 0..G-2 outputs of one pair; group G-1 = -sum, in raw units."""

    def __init__(self, b, c, make, s):
        self.b, self.c, self.make, self.s = b, c, make, s
        self.idx = pair_inputs(b, c)

    def fit(self, X, Y):
        """X (N, D) full scaled inputs; Y (N, G, 5) this pair's rate / s."""
        self.model = self.make().fit(X[:, self.idx], Y[:, :G - 1].reshape(len(Y), -1))
        return self

    def predict(self, X):
        """-> (N, G, 5) rate / s, conserving exactly."""
        X = np.atleast_2d(X)
        head = self.model(X[:, self.idx]).reshape(len(X), G - 1, 5)
        raw_last = -(head * self.s[:G - 1]).sum(axis=1)                 # (N, 5) raw
        return np.concatenate([head, (raw_last / self.s[G - 1])[:, None]], axis=1)


class Assembled:
    def __init__(self, parts):
        self.parts = parts

    def __call__(self, X):
        return sum(p.predict(X) for p in self.parts).reshape(len(np.atleast_2d(X)), -1)


class TTMaker:
    """TTSurrogate with the affine-LSQ warm start, as a plain fit(X, Y) model."""

    def __init__(self, n, r, nswp, seed):
        self.n, self.r, self.nswp, self.seed = n, r, nswp, seed

    def fit(self, X, Y):
        aff = PolySurrogate(1).fit(X, Y).coef
        self.tt = TTSurrogate(self.n, self.r, self.nswp).fit(X, Y, aff, seed=self.seed)
        return self

    def __call__(self, X):
        return self.tt(X)


def pair_models(X, Y, s, args):
    makers = {'affine': lambda: PolySurrogate(1), 'quadratic': lambda: PolySurrogate(2)}
    if args.tt:
        for r in args.tt_ranks:
            makers[f'TT n{args.tt_n} r{r}'] = (lambda r=r: TTMaker(args.tt_n, r, args.nswp, args.seed))
    models = {}
    for name, make in makers.items():
        t0 = time.perf_counter()
        models[f'pair {name}'] = Assembled(
            [PairSurrogate(b, c, make, s).fit(X, Y[:, p]) for p, (b, c) in enumerate(PAIRS)])
        if name.startswith('TT'):
            print(f'pair {name} fit {time.perf_counter() - t0:.0f} s')
    return models


# --------------------------------------------------------------- score

def stage_score(args):
    P = np.load(PAIR_NPZ)
    F = np.load(FIT)
    X, Y, s = P['X'], P['Y'], P['s']
    R = int(F['R'])
    print(f'pair training: {len(X)} points x {len(PAIRS)} pairs at n_coll {int(P["n_pair"])}; '
          f'monolithic: {len(F["X_trn"])} points at n_coll {args.n_coll}')

    # Per-pair signal and in-sample quadratic residual (~ that pair's noise).
    print('\nper pair, group-0 outputs (rate / s):')
    print('  pair      ' + ' '.join(f'{label(k):>17s}' for k in range(5)))
    for p, (b, c) in enumerate(PAIRS):
        y = Y[:, p, 0]
        q = PolySurrogate(2).fit(X[:, pair_inputs(b, c)], y)
        res = y - q(X[:, pair_inputs(b, c)])
        print(f'  ({b},{c})     ' + ' '.join(
            f'{rms(y[:, k]):.2e}/{rms(res[:, k]):.1e}' for k in range(5))
            + '   (signal rms / quadratic residual rms)')

    models = make_models(F['X_trn'], F['Y_trn'], args, verbose=False)
    models = {f'mono {k.replace(" LSQ", "")}': v for k, v in models.items()}
    models.update(pair_models(X, Y, s, args))

    for tag, k in [('box', 'a'), ('trajectory', 'b')]:
        Xv, ref, one = F['X' + k], F['ref_' + k], F['one_' + k]
        print(f'\nvalidation on {tag} points ({len(Xv)} x R={R}): signal {rms(ref):.3e}, '
              f'noise(1 collide call) {rms(one - ref) * np.sqrt(R / (R - 1)):.3e}')
        for name, m in models.items():
            score(name, m, Xv, ref, one, R)

    rollout(models, args)


def rollout(models, args):
    box = Box(args)
    T = np.load(TRAJ)
    dt, t, mc = float(T['dt']), T['t'], T['mu']
    step = len(t) // 5
    print(f'\nrollout, px0 at t = {", ".join(f"{v:g}" for v in t[::step])}')
    print(f'  {"MC (collide)":20s} ' + ' '.join(f'{v: .4f}' for v in mc[::step, 0, 1]))
    for name, m in models.items():
        mu = T['mu_bim'].copy()
        hist = [mu.copy()]
        for _ in range(len(t) - 1):
            mu = mu + dt * m(box.x(mu))[0].reshape(G, 5) * box.s
            hist.append(mu.copy())
        hist = np.array(hist)
        if not np.isfinite(hist).all():
            print(f'  {name:20s} diverged')
            continue
        err = rms((hist[:, 0, 1] - mc[:, 0, 1]) / box.s[0, 1])
        cons = np.abs(hist.sum(1) - hist[0].sum(0)).max(axis=0)
        print(f'  {name:20s} ' + ' '.join(f'{v: .4f}' for v in hist[::step, 0, 1])
              + f'   px0 err/s {err:.2e}   drift n,px,e {cons[0]:.0e},{cons[1]:.0e},{cons[4]:.0e}')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('stage', choices=['sample', 'score'])
    ap.add_argument('--spacing', type=float, default=0.1)
    ap.add_argument('--n-coll', type=int, default=200000, help='monolithic n_coll per point')
    ap.add_argument('--n-coll-pair', type=int, default=None,
                    help='per pair per point; default n_coll / #pairs (equal cost)')
    ap.add_argument('--n-train', type=int, default=4000)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--margin', type=float, default=0.1)
    ap.add_argument('--delta', type=float, default=0.1)
    ap.add_argument('--tt', action='store_true')
    ap.add_argument('--tt-n', type=int, default=4)
    ap.add_argument('--tt-ranks', type=int, nargs='+', default=[2, 4])
    ap.add_argument('--nswp', type=int, default=20)
    args = ap.parse_args(argv)
    {'sample': stage_sample, 'score': stage_score}[args.stage](args)


if __name__ == '__main__':
    main()
