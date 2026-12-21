import sys, numpy as np, torch
from pathlib import Path as _P; HERE = _P(__file__).resolve().parent; RES = str(HERE.parent / "results"); sys.path.insert(0, str(HERE.parents[2])); sys.path.insert(0, str(HERE))
from joblib import Parallel, delayed
from src.collision_table import box_net as BN, box_lowrank as LR
d = np.load(RES + '/box_lr_val_distill.npz', mmap_mode='r')
K = 24
X = torch.tensor(np.array(d['X'][:K])); P = torch.tensor(np.array(d['H'][:K])).double(); PX = torch.tensor(np.array(d['PX'][:K])); PY = torch.tensor(np.array(d['PY'][:K]))
gen = torch.Generator().manual_seed(3)
Xa, Pa, PXa, PYa = BN._augment(X, P, PX, PY, gen)
def chk(k, aug):
    LR.NSUB = 8
    x, p, px, py = (Xa[k], Pa[k], PXa[k], PYa[k]) if aug else (X[k], P[k], PX[k], PY[k])
    gb, gc = BN.pair_from_features(x.double().numpy())
    h = LR.pair_hist(gb, gc, 0.7, px.numpy(), py.numpy(), 4_000_000, 77 + k, 8)
    h = h / h.sum(); q = p.numpy() / p.sum().item()
    m = q > 1e-5
    # chi2 per dof with multinomial variance q/N
    return ((h[m] - q[m]) ** 2 / (q[m] / 4e6)).mean()
r = Parallel(n_jobs=48)(delayed(chk)(k, a) for k in range(K) for a in (0, 1))
r = np.array(r).reshape(K, 2)
for k in range(K): print(k, 'orig %.2f  aug %.2f' % tuple(r[k]))
print('median chi2/dof orig %.2f aug %.2f' % tuple(np.median(r, 0)))
