import sys, time, numpy as np
from pathlib import Path as _P; HERE = _P(__file__).resolve().parent; RES = str(HERE.parent / "results"); sys.path.insert(0, str(HERE.parents[2])); sys.path.insert(0, str(HERE))
from joblib import Parallel, delayed
from src.collision_table import box_net as BN, box_mle as M
R = RES
tests = np.load(f'{R}/box_net_testset.npy', allow_pickle=True).item()
for name, d in tests.items():
    t0 = time.perf_counter()
    gb, gc = BN.pair_from_features(d['f'].astype(float)); pex, pey = d['pex'], d['pey']
    for N, key in ((1_000_000, 'fit1e6'), (100_000_000, 'fit1e8')):
        res = Parallel(n_jobs=32)(delayed(M.suff_stats)(gb, gc, 0.7, pex, pey, N // 32, 77 + s, min(N // 32, 500_000)) for s in range(32))
        T = sum(r[0] for r in res); ws = sum(r[1] for r in res)
        d[key] = M.fit_newton_cg(T, ws, pex, pey, 1.0).Theta
    print(name, f'{time.perf_counter() - t0:.0f} s', flush=True)
np.save(f'{R}/box_net_testset.npy', tests, allow_pickle=True)
