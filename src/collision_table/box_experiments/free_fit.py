"""Single-pair gradient fit of the low-rank form with FREE parameters (no network), same
loss as training, on the 1e7 histogram. Inits: 'gauss' (what the net starts from) and
'nmf' (project_nmf). Scored as NLL gap vs project_nmf and error vs 1e8 ref, pairs 0..7."""
import sys, math, numpy as np, torch, warnings; warnings.filterwarnings('ignore')
from pathlib import Path as _P; HERE = _P(__file__).resolve().parent; RES = str(HERE.parent / "results"); sys.path.insert(0, str(HERE.parents[2])); sys.path.insert(0, str(HERE))
from joblib import Parallel, delayed
from src.collision_table import box_lowrank as LR, box_net as BN, box_mle as M
LR.NSUB = 8; Rk = 8
R_ = RES
d = np.load(f'{R_}/box_lr_train_1e7.npz', mmap_mode='r')
NP = 8
X, H, PX, PY = [np.array(d[k][:NP]) for k in ('X', 'H', 'PX', 'PY')]; H = H.astype(float)

def fit(k, init, steps=4000):
    torch.set_num_threads(1); LR.NSUB = 8
    P = torch.tensor(H[k] / H[k].sum())[None]
    pex, pey = torch.tensor(PX[k])[None], torch.tensor(PY[k])[None]
    Ls, ws = LR.subcell_consts(8)
    a0, tx0, ty0, *_ = LR.project_nmf(H[k], PX[k], PY[k], Rk)
    if init == 'nmf':
        la = torch.tensor(np.log(a0))[None]; tx = torch.tensor(tx0)[None]; ty = torch.tensor(ty0)[None]
    else:
        s = torch.tensor(LR.base_widths(Rk), dtype=torch.float64)
        xn, yn = BN._nodes(pex), BN._nodes(pey)
        la = torch.zeros(1, Rk, dtype=torch.float64)
        tx = -0.5 * xn[:, None, :] ** 2 / s[None, :, None] ** 2
        ty = -0.5 * yn[:, None, :] ** 2 / s[None, :, None] ** 2
    ps = [la.clone().requires_grad_(), tx.clone().requires_grad_(), ty.clone().requires_grad_()]
    def loss():
        la, tx, ty = ps
        lx = LR.log_cell_integrals(tx, pex, Ls, ws, 8); ly = LR.log_cell_integrals(ty, pey, Ls, ws, 8)
        lx = lx - torch.logsumexp(lx, 2, keepdim=True); ly = ly - torch.logsumexp(ly, 2, keepdim=True)
        return LR.binned_nll(LR.mixture_logq(la - torch.logsumexp(la, 1, keepdim=True), lx, ly), P).sum()
    opt = torch.optim.Adam(ps, lr=3e-2 if init == 'gauss' else 3e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    hist = []
    for i in range(steps):
        opt.zero_grad(); L = loss(); L.backward(); opt.step(); sch.step()
        if i % 1000 == 0: hist.append(L.item())
    lb = torch.optim.LBFGS(ps, max_iter=500, line_search_fn='strong_wolfe', tolerance_grad=1e-12, tolerance_change=1e-15)
    def cl():
        lb.zero_grad(); L = loss(); L.backward(); return L
    lb.step(cl)
    la, tx, ty = [p.detach()[0].numpy() for p in ps]
    a = np.exp(la - la.max()); a /= a.sum()
    return (a, tx, ty), (a0, tx0, ty0), hist + [loss().item()]

def nll(Q, Hk):
    m = Hk > 0; return -(Hk[m] / Hk.sum() * np.log(np.maximum(Q[m], 1e-300))).sum()

jobs = [(k, i) for k in range(NP) for i in ('gauss', 'nmf')]
out = dict(zip(jobs, Parallel(n_jobs=len(jobs))(delayed(fit)(k, i) for k, i in jobs)))
agg = {}
for k in range(NP):
    f = X[k].astype(float); gb, gc = BN.pair_from_features(f)
    res = Parallel(n_jobs=64)(delayed(M.suff_stats)(gb, gc, 0.7, PX[k], PY[k], 1_562_500, 900 + s, 500_000) for s in range(64))
    rd = M.fit_newton_cg(sum(r[0] for r in res), sum(r[1] for r in res), PX[k], PY[k], 1.0)
    xe = np.linspace(min(gb.ax, gc.ax) - 3, max(gb.bx, gc.bx) + 3, 21); ye = np.linspace(min(gb.ay, gc.ay) - 3, max(gb.by, gc.by) + 3, 21)
    dr = rd.cell_integrals(xe, ye); m = dr > dr.max() * math.exp(-6)
    cx, cy = LR.subcell_edges(PX[k]), LR.subcell_edges(PY[k])
    models = {'nmf_proj': LR.LowRankDensity(PX[k], PY[k], *out[(k, 'nmf')][1]),
              'free_gauss': LR.LowRankDensity(PX[k], PY[k], *out[(k, 'gauss')][0]),
              'free_nmf': LR.LowRankDensity(PX[k], PY[k], *out[(k, 'nmf')][0])}
    n0 = nll(models['nmf_proj'].cell_integrals(cx, cy), H[k]); s = []
    for t, mod in models.items():
        e = np.abs(np.log(np.maximum(mod.cell_integrals(xe, ye)[m], 1e-300) / dr[m])); agg.setdefault(t, []).append(e)
        s.append(f'{t} {np.median(e):.1e}/{np.quantile(e, .99):.1e} dNLL {nll(mod.cell_integrals(cx, cy), H[k]) - n0:+.1e}')
    print(f'pair {k}: ' + ' | '.join(s), '| gauss loss trace', ['%.5f' % v for v in out[(k, 'gauss')][2]], flush=True)
print('pooled vs 1e8 ref (e^-6) median/p99:')
for t, es in agg.items():
    e = np.concatenate(es); print(f'  {t:10s} {np.median(e):.1e}/{np.quantile(e, .99):.1e}')
