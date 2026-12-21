"""Score on 160x160 layout sub-cells vs 1e8 MLE refs, train pairs 0..7 + val pairs 0..7:
teacher (distilled per-pair fit), low-rank nets (tags), direct grid net (gtags)."""
import sys, math, numpy as np, torch, warnings; warnings.filterwarnings('ignore')
from pathlib import Path as _P; HERE = _P(__file__).resolve().parent; RES = str(HERE.parent / "results"); sys.path.insert(0, str(HERE.parents[2])); sys.path.insert(0, str(HERE))
from joblib import Parallel, delayed
from src.collision_table import box_lowrank as LR, box_net as BN, box_mle as M
import grid_train as G
LR.NSUB = 8
R_ = RES
tags = [t for t in sys.argv[1].split(',') if t]; gtags = [t for t in (sys.argv[2] if len(sys.argv) > 2 else '').split(',') if t]
lr = {t: LR.load(f'{R_}/box_lr_{t}.pt') for t in tags}
gn = {}
for t in gtags:
    c = torch.load(f'{R_}/grid_{t}.pt', weights_only=False); n = G.make_net(); n.load_state_dict(c['state']); n.eval(); gn[t] = (n, c)
agg = {}
for split, seedoff in (('train', 900), ('val', 1900)):
    d = np.load(f'{R_}/box_lr_{split}_distill.npz', mmap_mode='r')
    for k in range(8):
        X, T, pex, pey = np.array(d['X'][k]), np.array(d['H'][k]).astype(float), np.array(d['PX'][k]), np.array(d['PY'][k])
        gb, gc = BN.pair_from_features(X.astype(float))
        res = Parallel(n_jobs=64)(delayed(M.suff_stats)(gb, gc, 0.7, pex, pey, 1_562_500, seedoff + s, 500_000) for s in range(64))
        rd = M.fit_newton_cg(sum(r[0] for r in res), sum(r[1] for r in res), pex, pey, 1.0)
        cx, cy = LR.subcell_edges(pex, 8), LR.subcell_edges(pey, 8)
        Pr = rd.cell_integrals(cx, cy); Pr = Pr / Pr.sum()
        mods = {'teacher': T / T.sum()}
        for t, (net, c) in lr.items():
            mods[t] = LR.net_density(net, c, X, pex, pey).cell_integrals(cx, cy)
        for t, (net, c) in gn.items():
            with torch.no_grad():
                mods['grid_' + t] = torch.exp(G.logq(net, torch.tensor(X)[None], torch.tensor(pex)[None], torch.tensor(pey)[None], c['xmu'], c['xsd']))[0].numpy()
        s = []
        for t, Q in mods.items():
            for lev in (6, 10):
                m = Pr > Pr.max() * math.exp(-lev)
                e = np.abs(np.log(np.maximum(Q[m], 1e-300) / Pr[m])); agg.setdefault((split, t, lev), []).append(e)
            s.append(f'{t} {np.median(agg[(split, t, 6)][-1]):.1e}')
        print(f'{split} {k}: ' + ' | '.join(s), flush=True)
print('pooled sub-cells vs 1e8 ref, median/p99  (e^-6 | e^-10):')
for split in ('train', 'val'):
    for t in ['teacher'] + tags + ['grid_' + g for g in gtags]:
        a, b = np.concatenate(agg[(split, t, 6)]), np.concatenate(agg[(split, t, 10)])
        print(f'  {split:5s} {t:14s} {np.median(a):.1e}/{np.quantile(a, .99):.1e} | {np.median(b):.1e}/{np.quantile(b, .99):.1e}')
