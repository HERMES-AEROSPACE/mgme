"""Memorization check on TRAINING pairs: (1) binned NLL gap net vs direct per-pair low-rank fit
on the same 1e6 histogram; (2) 20x20 box error vs 1e8 MLE reference for pairs 0..7."""
import sys, math, numpy as np, torch, warnings; warnings.filterwarnings('ignore')
from pathlib import Path as _P; HERE = _P(__file__).resolve().parent; RES = str(HERE.parent / "results"); sys.path.insert(0, str(HERE.parents[2])); sys.path.insert(0, str(HERE))
from joblib import Parallel, delayed
from src.collision_table import box_lowrank as LR, box_net as BN, box_mle as M
LR.NSUB = 8
R_ = RES
tags = sys.argv[1].split(','); npair = int(sys.argv[2]) if len(sys.argv) > 2 else 20
d = np.load(f'{R_}/box_lr_train_1e7.npz')
X, H, PX, PY = d['X'][:npair], d['H'][:npair].astype(float), d['PX'][:npair], d['PY'][:npair]
nets = {t: LR.load(f'{R_}/box_lr_{t}.pt') for t in tags}

def nll(Q, Hk):
    m = Hk > 0
    return -(Hk[m] * np.log(np.maximum(Q[m], 1e-300))).sum()

def direct(k):
    torch.set_num_threads(1); LR.NSUB = 8
    a, tx, ty, *_ = LR.project_nmf(H[k], PX[k], PY[k], 8)
    return a, tx, ty
fits = Parallel(n_jobs=min(npair, 64))(delayed(direct)(k) for k in range(npair))
gaps = {t: [] for t in tags}
for k in range(npair):
    cx, cy = LR.subcell_edges(PX[k]), LR.subcell_edges(PY[k])
    nd = nll(LR.LowRankDensity(PX[k], PY[k], *fits[k]).cell_integrals(cx, cy), H[k])
    for t, (net, c) in nets.items():
        gaps[t].append(nll(LR.net_density(net, c, X[k], PX[k], PY[k]).cell_integrals(cx, cy), H[k]) - nd)
print(f'binned NLL gap (net - direct low-rank fit on same 1e6 hist), {npair} train pairs, nats:')
for t in tags:
    g = np.array(gaps[t]); print(f'  {t:8s} median {np.median(g):.2e}  max {g.max():.2e}')

def ref(k):
    f = X[k].astype(float); gb, gc = BN.pair_from_features(f)
    res = [M.suff_stats(gb, gc, 0.7, PX[k], PY[k], 1_562_500, 900 + s, 500_000) for s in range(64)]
    return res
refs = {}
for k in range(8):
    f = X[k].astype(float); gb, gc = BN.pair_from_features(f)
    res = Parallel(n_jobs=64)(delayed(M.suff_stats)(gb, gc, 0.7, PX[k], PY[k], 1_562_500, 900 + s, 500_000) for s in range(64))
    refs[k] = (M.fit_newton_cg(sum(r[0] for r in res), sum(r[1] for r in res), PX[k], PY[k], 1.0), gb, gc)
agg = {}
for k in range(8):
    rd, gb, gc = refs[k]
    xe = np.linspace(min(gb.ax, gc.ax) - 3, max(gb.bx, gc.bx) + 3, 21); ye = np.linspace(min(gb.ay, gc.ay) - 3, max(gb.by, gc.by) + 3, 21)
    dr = rd.cell_integrals(xe, ye); m = dr > dr.max() * math.exp(-6)
    models = {'direct1e6': LR.LowRankDensity(PX[k], PY[k], *fits[k])}
    for t, (net, c) in nets.items():
        models[t] = LR.net_density(net, c, X[k], PX[k], PY[k])
    s = []
    for t, mod in models.items():
        e = np.abs(np.log(np.maximum(mod.cell_integrals(xe, ye)[m], 1e-300) / dr[m])); agg.setdefault(t, []).append(e)
        s.append(f'{t} {np.median(e):.1e}/{np.quantile(e, .99):.1e}')
    print(f'pair {k}: ' + ' | '.join(s), flush=True)
print('pooled vs 1e8 reference (boxes within e^-6), median/p99:')
for t, es in agg.items():
    e = np.concatenate(es); print(f'  {t:10s} {np.median(e):.1e}/{np.quantile(e, .99):.1e}')
