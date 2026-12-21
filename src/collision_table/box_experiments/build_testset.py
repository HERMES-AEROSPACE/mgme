import sys, time, math, numpy as np
from pathlib import Path as _P; HERE = _P(__file__).resolve().parent; RES = str(HERE.parent / "results"); sys.path.insert(0, str(HERE.parents[2])); sys.path.insert(0, str(HERE))
from joblib import Parallel, delayed
from src.collision_table import box_net as BN, box_mle as M
from src.collision_table.box_labels import pair_labels
from named_cases import cases
R = RES
rng = np.random.default_rng(424242)
pairs = [('rand%d' % i,) + BN.random_pair(rng) for i in range(8)]
pairs += [(k,) + BN.normalize_pair(*cases[k])[:2] for k in ('disjoint', 'overlap', 'hotcold', 'self')]
out = {}
for name, gb, gc in pairs:
    t0 = time.perf_counter()
    lo_x = min(gb.ax, gc.ax) - 3.0; hi_x = max(gb.bx, gc.bx) + 3.0
    lo_y = min(gb.ay, gc.ay) - 3.0; hi_y = max(gb.by, gc.by) + 3.0
    xe, ye = np.linspace(lo_x, hi_x, 21), np.linspace(lo_y, hi_y, 21)
    G, Lb, Lc = pair_labels(gb, gc, 0.7, xe, ye)
    pex, pey = BN.layouts(gb, gc)
    fits = {}
    for N in (1_000_000, 100_000_000):
        res = Parallel(n_jobs=32)(delayed(M.suff_stats)(gb, gc, 0.7, pex, pey, N // 32, 77 + s, min(N // 32, 500_000)) for s in range(32))
        T = sum(r[0] for r in res); ws = sum(r[1] for r in res)
        fits[N] = M.fit_newton_cg(T, ws, pex, pey, Lb[0] + Lc[0]).Theta
    out[name] = dict(f=BN.features(gb, gc), xe=xe, ye=ye, G=G, Lb=Lb, Lc=Lc, fit1e6=fits[1_000_000], fit1e8=fits[100_000_000], pex=pex, pey=pey)
    print(name, f'{time.perf_counter() - t0:.0f} s', flush=True)
    np.save(f'{R}/box_net_testset_partial.npy', out, allow_pickle=True)
np.save(f'{R}/box_net_testset.npy', out, allow_pickle=True)
