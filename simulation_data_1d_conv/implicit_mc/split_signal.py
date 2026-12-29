"""Split signal per slab on an explicit final state: explicit style (max of one-sample norms) against averaged rates.
Also for the parents of sibling slabs: would they be split? argv: MACH"""
import sys, os; sys.path[:0] = [os.getcwd(), os.path.dirname(os.path.abspath(__file__))]
import numpy as np, numba; numba.set_num_threads(24)
from implicit_mc import *
M = int(sys.argv[1]); S = Shock(f'simulation_data_1d_conv/amr_3x3/M{M}', float(M), 100000)
U = S.Uref[1:-1]; T, lam, ok = S.transport(U, np.zeros_like(U)); ex, ey, ez = S.edges; ns = len(ex) - 1
tot = np.linalg.norm(U.sum(1), axis=1)[:, None]; thr = 3.5e-4
H = [mirror_average(half_rates(U, lam, ok, S.B, ex, ey, ez, 100000, S.sigma, S.omega), (2*ns, 3, 3)).reshape(len(U), ns, 2, 9, 5).sum(3) for _ in range(30)]
sig = lambda h: np.linalg.norm(h * S.dt_exp, axis=3).sum(2) / tot
one = np.mean([sig(h).max(0) for h in H], 0); avg = sig(np.mean(H, 0)).max(0)
print(f'Ma {M}: {ns} slabs, threshold {thr:.1e}; above it: one-sample {(one>thr).sum()}, averaged {(avg>thr).sum()}')
print('slab signals / thr, one-sample', (one/thr).round(2).tolist()); print('averaged                      ', (avg/thr).round(2).tolist())
# parents: two neighbours of equal width that a dyadic cut of a side of vx = 0 would have made
h = np.mean(H, 0).sum(2); out = []
for i in range(ns - 1):
    a, b, c = ex[i:i+3]; w = c - a; L = -ex[0] if b < 0 or c <= 0 else ex[-1]; o = ex[0] if c <= 0 else 0.
    if a < 0 < c or abs((b-a) - (c-b)) > 1e-9 or abs((a-o)/w - round((a-o)/w)) > 1e-6: continue
    q = sig(np.stack([h[:, i], h[:, i+1]], 1)[:, None])[:, 0].max(); o1 = np.mean([sig(np.stack([z.sum(2)[:, i], z.sum(2)[:, i+1]], 1)[:, None])[:, 0].max() for z in H])
    out.append((round(a, 3), round(c, 3), round(q/thr, 2), round(o1/thr, 2)))
print('parents (lo, hi, averaged/thr, one-sample/thr):', out)
