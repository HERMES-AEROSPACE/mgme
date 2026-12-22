"""Train and score a Delta box-pair gain network on delta_data.py shards.

Model: two low-rank exp-cubic densities (box_lowrank), one network each,
inputs = the 13 pair features (box_net.features, clipped to +-12):
  gain density d0   R = R_H terms, binned likelihood on H (160 x 160)
  vz'^2 density dz  R = R_Z terms, binned likelihood on Hz (80 x 80)
f and M pairs are trained alike (the Delta bracket is formed at run time);
exact symmetries (particle swap, reflections, x <-> y) applied identically
to H and Hz.

Score (the thing that matters for Delta): per matched (f, M) couple of the
validation shards, receiver masses on the cell's own boxes,
  plain  |w_f L_f (g_f,net - g_f,lab)|
  delta  |(w_f L_f g_f - w_M L_M g_M)_net - (...)_lab|
  f=M    |w_M L_M (g_M,net - g_M,lab)|
each divided by the couple's f loss w_f L_f, max over receivers, binned by eps.
Labels are 2e6-sample histograms drawn with common random numbers for f and M,
so the label noise of the Delta target shrinks with eps as well.

    python train_delta.py train TAG [kw]   e.g. train pilot "epochs=40,width=512,threads=32"
    python train_delta.py score TAG
"""
import math
import sys
import time
from pathlib import Path as _P

HERE = _P(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
RES = HERE.parent / 'results'
DATA = RES / 'box_delta_data'

import numpy as np

from src.collision_table import box_lowrank as LR
from src.collision_table import box_net as BN

XCLIP = 12.0


def load_split(split, with_eval=False):
    fs = sorted(DATA.glob(f'{split}_*.npz'))
    cols = {k: [] for k in ('X', 'H', 'Hz', 'PX', 'PY')}
    ev = []
    for f in fs:
        d = np.load(f)
        if int(d['n']) == 0:
            continue
        for k in cols:
            cols[k].append(d[k])
        if with_eval:
            ev.append({k: d[k] for k in ('kind', 'b', 'c', 'w', 'eps', 'RM', 'Lb', 'Lc', 'EC', 'frame', 'X', 'PX', 'PY', 'bounds', 'U')})
    out = {k: np.concatenate(v) for k, v in cols.items()}
    out['X'] = np.clip(out['X'], -XCLIP, XCLIP).astype(np.float32)
    return out, ev


def _aug2(X, H, Hz, PX, PY, gen):
    """box_net._augment applied with the same random draws to H and Hz."""
    st = gen.get_state()
    X1, H1, PX1, PY1 = BN._augment(X, H, PX, PY, gen)
    gen.set_state(st)
    _, Hz1, _, _ = BN._augment(X, Hz, PX, PY, gen)
    return X1, H1, Hz1, PX1, PY1


def train(tag, epochs=40, width=512, depth=4, R_H=8, R_Z=4, batch=32, lr=1e-3, wd=1e-6, threads=32, seed=0,
          wz=1.0, n_train=None):
    import torch
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    tr, _ = load_split('train'); va, _ = load_split('val')
    n = n_train or tr['X'].shape[0]
    T = {k: torch.tensor(v[:n]) for k, v in tr.items()}
    V = {k: torch.tensor(v) for k, v in va.items()}
    xmu = torch.zeros(13); xsd = torch.ones(13) * 1.5; xsd[12] = 2.0
    netH = LR.make_net(R_H, width, depth); netZ = LR.make_net(R_Z, width, depth)
    params = list(netH.parameters()) + list(netZ.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    steps = epochs * math.ceil(n / batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.05)
    LsH, wsH = LR.subcell_consts(8); LsZ, wsZ = LR.subcell_consts(4)

    def nll(net, R, Ls, ws, nsub, xb, hb, pxb, pyb):
        la, tx, ty = LR.params_of(net, xb, pxb, pyb, xmu, xsd, R)
        lx = LR.log_cell_integrals(tx, pxb, Ls, ws, nsub); ly = LR.log_cell_integrals(ty, pyb, Ls, ws, nsub)
        lx = lx - torch.logsumexp(lx, 2, keepdim=True); ly = ly - torch.logsumexp(ly, 2, keepdim=True)
        la = la - torch.logsumexp(la, 1, keepdim=True)
        return LR.binned_nll(LR.mixture_logq(la, lx, ly), hb)

    def loss_of(xb, hb, hzb, pxb, pyb):
        a = nll(netH, R_H, LsH, wsH, 8, xb, hb, pxb, pyb)
        b = nll(netZ, R_Z, LsZ, wsZ, 4, xb, hzb, pxb, pyb)
        return a, b

    # entropy of the labels: nll - entropy = KL, comparable across data
    def ent(P):
        return float(-(P * torch.where(P > 0, torch.log(P.clamp_min(1e-300)), torch.zeros_like(P))).sum() / P.shape[0])
    eH, eZ = ent(V['H'].double()), ent(V['Hz'].double())
    # netH and netZ are independent, so each keeps its own best epoch: a spike in
    # one validation term must not discard the other's progress.
    snap = lambda net: {k: t.detach().clone() for k, t in net.state_dict().items()}
    bestH, bestZ = (math.inf, -1, None), (math.inf, -1, None)     # (nll, epoch, state)

    def save(name, sH, sZ, **meta):
        tmp = RES / f'box_delta_{name}.pt.tmp'
        torch.save(dict(stateH=sH, stateZ=sZ, R_H=R_H, R_Z=R_Z, width=width, depth=depth, xmu=xmu, xsd=xsd, **meta), tmp)
        tmp.replace(RES / f'box_delta_{name}.pt')

    def pair_ent(P):
        return -(P * torch.where(P > 0, torch.log(P.clamp_min(1e-300)), torch.zeros_like(P))).flatten(1).sum(1)

    log = open(RES / f'box_delta_{tag}.log', 'a')
    t0 = time.perf_counter()
    for ep in range(epochs):
        netH.train(); netZ.train()
        idx = torch.randperm(n, generator=gen)
        tot = [0.0, 0.0]
        for i in range(0, n, batch):
            j = idx[i:i + batch]
            xb, hb, hzb, pxb, pyb = _aug2(T['X'][j], T['H'][j], T['Hz'][j], T['PX'][j], T['PY'][j], gen)
            a, b = loss_of(xb, hb.double(), hzb.double(), pxb, pyb)
            loss = a.mean() + wz * b.mean()
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 10.0)
            opt.step(); sched.step()
            tot[0] += float(a.detach().sum()); tot[1] += float(b.detach().sum())
        netH.eval(); netZ.eval()
        kH, kZ = [], []                                       # per-pair KL
        with torch.no_grad():
            for i in range(0, V['X'].shape[0], 64):
                hb, hzb = V['H'][i:i + 64].double(), V['Hz'][i:i + 64].double()
                a, b = loss_of(V['X'][i:i + 64], hb, hzb, V['PX'][i:i + 64], V['PY'][i:i + 64])
                kH.append(a - pair_ent(hb)); kZ.append(b - pair_ent(hzb))
        kH, kZ = torch.cat(kH), torch.cat(kZ)
        vH, vZ = float(kH.mean()) + eH, float(kZ.mean()) + eZ
        if vH < bestH[0]:
            bestH = (vH, ep, snap(netH))
        if vZ < bestZ[0]:
            bestZ = (vZ, ep, snap(netZ))
        msg = (f'epoch {ep:3d}  train {tot[0] / n:.6f} {tot[1] / n:.6f}  val KL H {vH - eH:.3e}  Hz {vZ - eZ:.3e}  '
               f'{time.perf_counter() - t0:.0f} s')
        for nm, k in (('H', kH), ('Hz', kZ)):                 # name the pairs behind a spike
            if not float(k.max()) < 1.0:
                v, j = torch.topk(torch.nan_to_num(k, nan=math.inf), 3)
                msg += f'\n    {nm} outliers (val row: KL, share of mean) ' + '  '.join(
                    f'{int(q)}: {float(u):.2e}, {float(u) / float(k.sum()):.2f}' for u, q in zip(v, j))
        print(msg, flush=True); log.write(msg + '\n'); log.flush()
        # best-so-far and latest weights on disk every epoch
        save(f'{tag}_last', snap(netH), snap(netZ), val=vH + wz * vZ, epochH=ep, epochZ=ep)
        if bestH[2] is not None and bestZ[2] is not None:
            save(tag, bestH[2], bestZ[2], val=bestH[0] + wz * bestZ[0], epochH=bestH[1], epochZ=bestZ[1])
    msg = f'saved best: H epoch {bestH[1]} (KL {bestH[0] - eH:.3e})  Hz epoch {bestZ[1]} (KL {bestZ[0] - eZ:.3e})'
    print(msg, flush=True); log.write(msg + '\n'); log.close()


# ------------------------------------------------------------ score

def _load(tag):
    import torch
    c = torch.load(RES / f'box_delta_{tag}.pt', weights_only=False)
    nH = LR.make_net(c['R_H'], c['width'], c['depth']); nH.load_state_dict(c['stateH']); nH.eval()
    nZ = LR.make_net(c['R_Z'], c['width'], c['depth']); nZ.load_state_dict(c['stateZ']); nZ.eval()
    return nH, nZ, c


def interval_moments(theta, pe, edges, q=12):
    """Integrals of x^k exp(theta . L(x)), k = 0, 1, 2, over consecutive intervals
    [edges[i], edges[i+1]] (clipped to the layout), each divided by the full-layout
    k = 0 integral. theta (R, 80) -> (R, K, 3)."""
    from src.collision_table import box_mle as M
    br = np.unique(np.concatenate([pe, np.clip(edges, pe[0], pe[-1])]))
    lo, hi = br[:-1], br[1:]
    keep = hi > lo
    lo, hi = lo[keep], hi[keep]
    gx, gw = np.polynomial.legendre.leggauss(q)
    mid, half = 0.5 * (lo + hi), 0.5 * (hi - lo)
    xs = (mid[:, None] + half[:, None] * gx[None, :]).ravel()
    wq = (half[:, None] * gw[None, :]).ravel()
    pan, tloc = LR._panel_local(pe, xs)
    L = M._lagrange(tloc)
    idx = pan[:, None] * 4 + np.arange(4)[None, :]
    F = np.einsum('pk,rpk->rp', L, theta[:, idx])
    F = np.exp(F - F.max(1, keepdims=True)) * wq
    Z = F.sum(1)
    rec = np.clip(np.searchsorted(np.clip(edges, pe[0], pe[-1]), np.repeat(mid, q), side='right') - 1, 0, len(edges) - 2)
    out = np.zeros((theta.shape[0], len(edges) - 1, 3))
    for k in range(3):
        for r in range(theta.shape[0]):
            out[r, :, k] = np.bincount(rec, F[r] * xs ** k, len(edges) - 1)
    return out / Z[:, None, None]


def receiver_moments(nH, nZ, c, X, PX, PY, xr, yr):
    """Network receiver moments (n, Kx, Ky, 5) = (mass, x, y, x^2 + y^2, dz mass) in the pair frame,
    normalized to unit total mass (dz: unit total)."""
    import torch
    Xt = torch.tensor(np.clip(X, -XCLIP, XCLIP)); Pt, Qt = torch.tensor(PX), torch.tensor(PY)
    with torch.no_grad():
        par = [LR.params_of(nH, Xt, Pt, Qt, c['xmu'], c['xsd'], c['R_H']),
               LR.params_of(nZ, Xt, Pt, Qt, c['xmu'], c['xsd'], c['R_Z'])]
    Kx, Ky = len(xr[0]) - 1, len(yr[0]) - 1
    out = np.zeros((X.shape[0], Kx, Ky, 5))
    for n_ in range(X.shape[0]):
        for h, (la, tx, ty) in enumerate(par):
            a = torch.softmax(la[n_], 0).numpy()
            mx = interval_moments(tx[n_].numpy(), PX[n_], xr[n_])        # (R, Kx, 3)
            my = interval_moments(ty[n_].numpy(), PY[n_], yr[n_])
            if h == 0:
                out[n_, ..., 0] = np.einsum('r,ri,rj->ij', a, mx[..., 0], my[..., 0])
                out[n_, ..., 1] = np.einsum('r,ri,rj->ij', a, mx[..., 1], my[..., 0])
                out[n_, ..., 2] = np.einsum('r,ri,rj->ij', a, mx[..., 0], my[..., 1])
                out[n_, ..., 3] = (np.einsum('r,ri,rj->ij', a, mx[..., 2], my[..., 0])
                                   + np.einsum('r,ri,rj->ij', a, mx[..., 0], my[..., 2]))
            else:
                out[n_, ..., 4] = np.einsum('r,ri,rj->ij', a, mx[..., 0], my[..., 0])
    return out


def to_phys(m, cx, cy, sS):
    """Pair-frame receiver moments (..., 5) -> physical (n, px, py, e_xy, e_z)."""
    n, x, y, r2, ez = (m[..., k] for k in range(5))
    return np.stack([n, cx * n + sS * x, cy * n + sS * y,
                     (cx * cx + cy * cy) * n + 2 * sS * (cx * x + cy * y) + sS * sS * r2, sS * sS * ez], -1)


COLS = ['n', 'px', 'py', 'e_xy', 'e_z']


def score(tag, threads=16):
    import torch
    torch.set_num_threads(threads)
    nH, nZ, c = _load(tag)
    _, ev = load_split('val', with_eval=True)
    p = 0.3                                                      # 1 - omega (Ar VHS 0.7)
    rows = []
    for d in ev:
        b = d['bounds']
        XE = np.unique(np.concatenate([b[:, 0], b[:, 1]])); YE = np.unique(np.concatenate([b[:, 2], b[:, 3]]))
        cx, cy, sS = d['frame'][:, 0], d['frame'][:, 1], d['frame'][:, 2]
        xr = [(XE - cx[k]) / sS[k] for k in range(len(cx))]; yr = [(YE - cy[k]) / sS[k] for k in range(len(cy))]
        for e_ in xr + yr:                                   # outer receivers open, as the labels
            e_[0], e_[-1] = -1e300, 1e300
        g = receiver_moments(nH, nZ, c, d['X'], d['PX'], d['PY'], xr, yr)
        zf = d['EC'][:, 0] / (d['Lb'][:, 0] + d['Lc'][:, 0])     # exact E[vz'^2] per unit gain mass
        g[..., 4] *= zf[:, None, None]
        lab = d['RM']
        f3 = lambda a: a[:, None, None]
        G = to_phys(g, f3(cx), f3(cy), f3(sS)); Lb_ = to_phys(lab, f3(cx), f3(cy), f3(sS))
        L = (d['Lb'][:, 0] + d['Lc'][:, 0]) * sS ** (2 * p) * d['w']  # physical loss rate of the pair
        N, ux, uy, Tc = (lambda t: (t[0], t[1] / t[0], t[2] / t[0], (t[4] / t[0] - (t[1] ** 2 + t[2] ** 2) / t[0] ** 2) / 3))(d['U'].sum(0))
        u2 = ux * ux + uy * uy
        unit = np.array([1.0, math.sqrt(u2 + Tc), math.sqrt(u2 + Tc), u2 + 2 * Tc, Tc])
        k = d['kind']
        for i in np.nonzero(k == 0)[0]:
            j = np.nonzero((k == 1) & (d['b'] == d['b'][i]) & (d['c'] == d['c'][i]))[0]
            if not j.size:
                continue
            j = j[0]
            sc = L[i] * unit
            err = lambda A: (np.abs(A).reshape(-1, 5).max(0) / sc)
            rows.append([float(d['eps']),
                         *err(L[i] * (G[i] - Lb_[i])),                                 # plain
                         *err((L[i] * G[i] - L[j] * G[j]) - (L[i] * Lb_[i] - L[j] * Lb_[j])),   # delta
                         *err(L[i] * Lb_[i] - L[j] * Lb_[j])])                          # |Delta| (truth)
    R = np.array(rows)
    print(f'{tag}: {len(R)} matched couples. Receiver errors / (own f loss x unit), max over receivers, MEDIAN over couples')
    print('  units: n 1, px py sqrt(u^2+T), e_xy u^2+2T, e_z T (cell values); e_z net = dz shape x exact E[vz^2]')
    for lo, hi in ((0.0, 0.03), (0.03, 0.1), (0.1, 0.3), (0.3, 0.99), (0.99, 1.01)):
        s = (R[:, 0] >= lo) & (R[:, 0] < hi)
        if not s.any():
            continue
        print(f'  eps [{lo:.2f}, {hi:.2f})  n {s.sum()}      ' + '  '.join(f'{c_:>8s}' for c_ in COLS))
        for name, o in (('plain', 1), ('delta', 6), ('|Delta|', 11)):
            print(f'    {name:8s}' + ' ' * 14 + '  '.join(f'{np.median(R[s, o + q]):8.2e}' for q in range(5)))


if __name__ == '__main__':
    if sys.argv[1] == 'train':
        kw = {}
        if len(sys.argv) > 3:
            for item in sys.argv[3].split(','):
                k, v = item.split('=')
                kw[k] = float(v) if ('.' in v or 'e' in v) and k not in ('epochs', 'width', 'depth', 'threads') else int(v)
        train(sys.argv[2], **kw)
    else:
        score(sys.argv[2])
