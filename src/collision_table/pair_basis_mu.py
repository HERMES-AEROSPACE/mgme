"""Does a shared low-rank output basis for the pair GAIN survive when mu changes?

Uniform-width vx slabs. Relax IC with the monolithic collide(); at snapshots compute
the pair gain tensor gain[p, a, k] (pair_structure.pair_loss_gain). For each state
the pair rows (scaled by one common s) span a low-rank space; test

  own      rank of this state's rows for 1/3/10 % error
  transfer error of projecting this state's rows onto the top-r right singular
           vectors of the OTHER states (leave-one-out), r = 2..12
  noise    state 0 recomputed with another seed: the MC floor of the metric

Error = ||gain - projection|| / ||gain|| (Frobenius, scaled units).

    OMP_NUM_THREADS=1 python3 -m src.collision_table.pair_basis_mu --ic bimodal --G 8
"""
import argparse
import time

import numpy as np

from ..physics.collide import seed_collide
from ..physics.maxent import residual_scale
from .mg_surrogate import (HI, LO, bounds_of, build_partition, f0_of, fit_all, mono_rate,
                           pairs_of)
from .pair_structure import pair_loss_gain


def gain_tensor(fits, bounds, G, n_coll):
    P = pairs_of(G)
    out = np.zeros((len(P), G, 5))
    for p, (b, c) in enumerate(P):
        fb, fc = fits[b], fits[c]
        _, ga = pair_loss_gain(fb[2], fb[3], fb[4], fb[0], fc[2], fc[3], fc[4], fc[0], b, c,
                               bounds, G, n_coll, LO[0], HI[0], LO[1], HI[1], LO[2], HI[2])
        out[p] = ga.T
    return out


def proj_err(Y, V):
    return np.linalg.norm(Y - Y @ V @ V.T) / np.linalg.norm(Y)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--ic', default='bimodal')
    ap.add_argument('--ic-params', default='{}')
    ap.add_argument('--G', type=int, default=8)
    ap.add_argument('--spacing', type=float, default=0.05)
    ap.add_argument('--n-coll', type=int, default=200000)
    ap.add_argument('--n-coll-pair', type=int, default=400000)
    ap.add_argument('--dt', type=float, default=0.1)
    ap.add_argument('--steps', type=int, default=40)
    ap.add_argument('--snap', type=int, nargs='+', default=[0, 3, 6, 10, 15, 25, 40])
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args(argv)
    G = args.G
    f0 = f0_of(args)
    splits = list(np.linspace(LO[0], HI[0], G + 1)[1:-1])
    leaves = build_partition(f0, splits, min(args.spacing, (HI[0] - LO[0]) / G / 6))
    bounds = bounds_of(leaves)
    mu = np.array([l.mu for l in leaves])
    lam = [l.lam.copy() for l in leaves]
    seed_collide(args.seed)
    snaps, mus = {}, {}
    t0 = time.perf_counter()
    for step in range(max(args.snap) + 1):
        fits = fit_all(leaves, mu, lam)
        assert fits is not None, f'fit failed at step {step}'
        if step in args.snap:
            mus[step] = mu.copy()
            snaps[step] = gain_tensor(fits, bounds, G, args.n_coll_pair)
            if step == 0:
                seed_collide(args.seed + 100)
                again = gain_tensor(fits, bounds, G, args.n_coll_pair)
                seed_collide(args.seed + 1)
        mu = mu + args.dt * mono_rate(fits, bounds, args.n_coll)
        lam = [f[1] for f in fits]
    print(f'{args.ic} G={G}: {len(snaps)} states [{time.perf_counter() - t0:.0f} s]')
    s = np.array([residual_scale(m) for m in mu])                           # relaxed state's scale
    Y = {k: (v / s).reshape(len(v), -1) for k, v in snaps.items()}
    noise = np.linalg.norm(Y[0] - (again / s).reshape(len(again), -1)) / np.linalg.norm(Y[0])
    print(f'MC noise floor (state 0 vs reseeded): {noise:.1e} of ||gain||')
    n_by = {k: mus[k][:, 0] for k in snaps}
    print('\nown-state rank for 10/3/1 % error, and error of the leave-one-out shared basis')
    ranks = list(range(2, 13, 2))
    print(f'{"step":>5s} {"t":>5s} {"own rank":>12s}   ' + '  '.join(f'r={r:<2d}' + '   ' for r in ranks))
    for k in snaps:
        sv = np.linalg.svd(Y[k], compute_uv=False)
        e = np.cumsum(sv**2) / np.sum(sv**2)
        own = [int(np.searchsorted(e, 1 - t**2) + 1) for t in (0.1, 0.03, 0.01)]
        others = np.vstack([Y[j] for j in snaps if j != k])
        _, _, Vt = np.linalg.svd(others, full_matrices=False)
        errs = [proj_err(Y[k], Vt[:r].T) for r in ranks]
        print(f'{k:5d} {k * args.dt:5.2f} {str(own):>12s}   ' + '  '.join(f'{x:.3f}' for x in errs))
    # NORMALIZED rows: gain / (n_b n_c), the structure found at equilibrium
    P = pairs_of(G)
    Wn = {k: np.array([n_by[k][b] * n_by[k][c] for b, c in P]) for k in snaps}
    Yn = {k: Y[k] / Wn[k][:, None] for k in snaps}
    noise_n = np.linalg.norm(Yn[0] - (again / s).reshape(len(again), -1) / Wn[0][:, None]) / np.linalg.norm(Yn[0])
    print(f'\nNORMALIZED rows gain/(n_b n_c); noise floor {noise_n:.1e}.  err_w = same projection error weighted by n_b n_c (physical)')
    print(f'{"step":>5s} {"own rank":>12s}   ' + '  '.join(f'r={r:<2d}' + '   ' for r in ranks))
    for k in snaps:
        sv = np.linalg.svd(Yn[k], compute_uv=False)
        e = np.cumsum(sv**2) / np.sum(sv**2)
        own = [int(np.searchsorted(e, 1 - t**2) + 1) for t in (0.1, 0.03, 0.01)]
        others = np.vstack([Yn[j] for j in snaps if j != k])
        _, _, Vt = np.linalg.svd(others, full_matrices=False)
        errs, errw = [], []
        for r in ranks:
            V = Vt[:r].T
            R = Yn[k] - Yn[k] @ V @ V.T
            errs.append(np.linalg.norm(R) / np.linalg.norm(Yn[k]))
            errw.append(np.linalg.norm(R * Wn[k][:, None]) / np.linalg.norm(Yn[k] * Wn[k][:, None]))
        print(f'{k:5d} {str(own):>12s}   ' + '  '.join(f'{x:.3f}' for x in errs))
        print(f'{"err_w":>5s} {"":>12s}   ' + '  '.join(f'{x:.3f}' for x in errw))
    allY = np.vstack(list(Y.values()))
    sv = np.linalg.svd(allY, compute_uv=False)
    e = np.cumsum(sv**2) / np.sum(sv**2)
    print('pooled all-state rank for 10/3/1 %:', [int(np.searchsorted(e, 1 - t**2) + 1) for t in (0.1, 0.03, 0.01)],
          f'(of {allY.shape[1]} outputs)')
    np.savez(f'src/collision_table/results/pair_basis_{args.ic}_G{G}.npz',
             steps=list(snaps), **{f'Y{k}': v for k, v in Y.items()}, noise=noise)


if __name__ == '__main__':
    main()
