"""Per-pair free-parameter low-rank fits (batched Adam, Gaussian start) on the 1e7 histograms;
writes a distillation npz with H = the fit's normalized 160x160 cell probabilities."""
import sys, math, time, numpy as np, torch, warnings; warnings.filterwarnings('ignore')
from pathlib import Path as _P; HERE = _P(__file__).resolve().parent; RES = str(HERE.parent / "results"); sys.path.insert(0, str(HERE.parents[2])); sys.path.insert(0, str(HERE))
from joblib import Parallel, delayed
from src.collision_table import box_lowrank as LR, box_net as BN
Rk = 8
R_ = RES

def fit_batch(src, i0, i1, steps=4000, lr=3e-2):
    torch.set_num_threads(1); LR.NSUB = 8
    d = np.load(src, mmap_mode='r')
    H = torch.tensor(np.array(d['H'][i0:i1])).double(); P = H / H.sum((1, 2), keepdim=True)
    pex, pey = torch.tensor(np.array(d['PX'][i0:i1])), torch.tensor(np.array(d['PY'][i0:i1]))
    B = P.shape[0]
    Ls, ws = LR.subcell_consts(8)
    s = torch.tensor(LR.base_widths(Rk), dtype=torch.float64)
    xn, yn = BN._nodes(pex), BN._nodes(pey)
    la = torch.zeros(B, Rk, dtype=torch.float64, requires_grad=True)
    tx = (-0.5 * xn[:, None, :] ** 2 / s[None, :, None] ** 2).clone().requires_grad_()
    ty = (-0.5 * yn[:, None, :] ** 2 / s[None, :, None] ** 2).clone().requires_grad_()
    def logq():
        lx = LR.log_cell_integrals(tx, pex, Ls, ws, 8); ly = LR.log_cell_integrals(ty, pey, Ls, ws, 8)
        lx = lx - torch.logsumexp(lx, 2, keepdim=True); ly = ly - torch.logsumexp(ly, 2, keepdim=True)
        return LR.mixture_logq(la - torch.logsumexp(la, 1, keepdim=True), lx, ly)
    opt = torch.optim.Adam([la, tx, ty], lr=lr)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for i in range(steps):
        opt.zero_grad(); L = LR.binned_nll(logq(), P).sum(); L.backward(); opt.step(); sch.step()
    with torch.no_grad():
        lq = logq(); nll = LR.binned_nll(lq, P)
    return torch.exp(lq).float().numpy(), nll.numpy()

if __name__ == '__main__':
    which = sys.argv[1]                       # train | val | time
    if which == 'time':
        t = time.time(); fit_batch(f'{R_}/box_lr_train_1e7.npz', 0, 32, steps=100); print('32 pairs x 100 steps', time.time() - t); sys.exit()
    src = f'{R_}/box_lr_{which}_1e7.npz'
    d = np.load(src, mmap_mode='r'); n = d['X'].shape[0]
    bs = int(sys.argv[2]) if len(sys.argv) > 2 else 32
    t = time.time()
    out = Parallel(n_jobs=int(sys.argv[3]) if len(sys.argv) > 3 else 128)(delayed(fit_batch)(src, i, min(i + bs, n)) for i in range(0, n, bs))
    Q = np.concatenate([o[0] for o in out]); nll = np.concatenate([o[1] for o in out])
    np.savez(f'{R_}/box_lr_{which}_distill.npz', X=np.array(d['X']), H=Q, PX=np.array(d['PX']), PY=np.array(d['PY']),
             N=0, nsub=8, fit_nll=nll)
    print(which, n, 'pairs', time.time() - t, 's', flush=True)
