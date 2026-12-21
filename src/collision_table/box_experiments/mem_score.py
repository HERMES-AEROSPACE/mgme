import sys, math, numpy as np, warnings; warnings.filterwarnings('ignore')
from pathlib import Path as _P; HERE = _P(__file__).resolve().parent; RES = str(HERE.parent / "results"); sys.path.insert(0, str(HERE.parents[2])); sys.path.insert(0, str(HERE))
from joblib import Parallel, delayed
from src.collision_table import box_lowrank as LR, box_net as BN, box_mle as M
S = RES
R_ = RES
d = np.load(f'{R_}/box_lr_train_1e7.npz', mmap_mode='r')
runs = {f'{p}_{k}': v for p in sys.argv[1].split(',') for k, v in np.load(f'{S}/box_mem_{p}.npy', allow_pickle=True).item().items()}
agg = {}
for k in range(8):
    X, pex, pey = np.array(d['X'][k]), np.array(d['PX'][k]), np.array(d['PY'][k])
    gb, gc = BN.pair_from_features(X.astype(float))
    res = Parallel(n_jobs=64)(delayed(M.suff_stats)(gb, gc, 0.7, pex, pey, 1_562_500, 900 + s, 500_000) for s in range(64))
    rd = M.fit_newton_cg(sum(r[0] for r in res), sum(r[1] for r in res), pex, pey, 1.0)
    xe = np.linspace(min(gb.ax, gc.ax) - 3, max(gb.bx, gc.bx) + 3, 21); ye = np.linspace(min(gb.ay, gc.ay) - 3, max(gb.by, gc.by) + 3, 21)
    dr = rd.cell_integrals(xe, ye); m = dr > dr.max() * math.exp(-6)
    for t, sn in runs.items():
        Q = LR.LowRankDensity(pex, pey, *sn[k]).cell_integrals(xe, ye)
        agg.setdefault(t, []).append(np.abs(np.log(np.maximum(Q[m], 1e-300) / dr[m])))
print('20x20 boxes within e^-6 vs 1e8 ref, pairs 0..7, median/p99  (free per-pair fit was 2.9e-3/0.18):')
for t, es in agg.items():
    e = np.concatenate(es); print(f'  {t:10s} {np.median(e):.1e}/{np.quantile(e, .99):.1e}')
