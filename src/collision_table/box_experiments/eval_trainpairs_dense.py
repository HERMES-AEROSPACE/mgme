import sys, math, numpy as np
from pathlib import Path as _P; HERE = _P(__file__).resolve().parent; RES = str(HERE.parent / "results"); sys.path.insert(0, str(HERE.parents[2])); sys.path.insert(0, str(HERE))
from joblib import Parallel, delayed
from src.collision_table import box_net as BN, box_mle as M
R = RES
d = np.load(f'{R}/box_net_train_1e7.npz'); v = np.load(f'{R}/box_net_val_1e7.npz')
nets = {t: BN.load(f'{R}/box_net_{t}.pt') for t in sys.argv[1].split(',')}
agg = {}
for split, D, idx in (('train', d, range(0, 8)), ('val', v, range(0, 8))):
    for i in idx:
        f = D['X'][i].astype(float); gb, gc = BN.pair_from_features(f); pex, pey = D['PX'][i], D['PY'][i]
        res = Parallel(n_jobs=32)(delayed(M.suff_stats)(gb, gc, 0.7, pex, pey, 100_000_000 // 32, 900 + s, 500_000) for s in range(32))
        T = sum(r[0] for r in res); ws = sum(r[1] for r in res)
        ref = M.fit_newton_cg(T, ws, pex, pey, 1.0)
        import torch; mom = BN.moments_TH(torch.tensor(T / ws)[None], torch.tensor(pex)[None], torch.tensor(pey)[None])[0].numpy()

        xe = np.linspace(min(gb.ax, gc.ax) - 3, max(gb.bx, gc.bx) + 3, 21); ye = np.linspace(min(gb.ay, gc.ay) - 3, max(gb.by, gc.by) + 3, 21)
        dr = ref.cell_integrals(xe, ye); m = dr > dr.max() * math.exp(-6)
        out = {}
        for t, (net, mu, sd) in nets.items():
            out[t] = BN.pair_density(BN.net_theta(net, mu, sd, D['X'][i], pex, pey, mom), pex, pey).cell_integrals(xe, ye)
        s = []
        for k, c in out.items():
            e = np.abs(np.log(np.maximum(c[m], 1e-300) / dr[m])); agg.setdefault((split, k), []).append(e)
            s.append(f'{k} {np.median(e):.1e}/{np.quantile(e,.99):.1e}')
        print(f'{split} {i}: ' + ' | '.join(s), flush=True)
print('pooled (vs 1e8 fit, cells within e^-6), median/p99:')
for (split, k), es in agg.items():
    e = np.concatenate(es); print(f'  {split:5s} {k:7s} {np.median(e):.1e}/{np.quantile(e,.99):.1e}')
