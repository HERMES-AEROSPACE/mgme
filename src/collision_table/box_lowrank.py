"""Low-rank (mixture of separable terms) representation of a box-pair gain
density, in the corner-function form:

    d(x, y) = sum_r a_r px_r(x) py_r(y),   a_r >= 0, sum a_r = 1,
    px_r(x) = exp(theta_x[r] . Lx(x)) / Zx_r       (same for y)

Each 1-D factor is exp(piecewise cubic) on a 1-D panel layout (box_mle /
box_net layouts: 20 panels x 4 nodes). The gain in any receiving box is

    G(box) = mass * sum_r a_r Ix_r[x0, x1] Iy_r[y0, y1]

with Ix_r the factor's integral over the interval, computed DIRECTLY on the
interval (Gauss on the pieces between panel and box edges), never as a
difference of cumulative values, so tail boxes keep relative accuracy.
Positive boxes and exact mass hold by construction.

Fitting uses binned likelihood on layout-aligned cells: each panel split into
NSUB equal sub-cells, so the cell integral is a Gauss sum of the panel's
cubic and binning loses nothing at the panel kinks.
"""
import math

import numpy as np

from . import box_mle as M

NSUB = 4        # sub-cells per panel for binned data
NQ = 8          # Gauss points per sub-cell


# ------------------------------------------------------------ numpy: 1-D factors

def subcell_edges(pe, nsub=None):
    """Layout-aligned bin edges: every panel split into nsub equal cells
    (zero-width panels give nsub zero-width cells)."""
    nsub = nsub or NSUB
    a, b = pe[:-1], pe[1:]
    t = np.arange(nsub) / nsub
    e = (a[:, None] + (b - a)[:, None] * t[None, :]).ravel()
    return np.concatenate([e, pe[-1:]])


def interval_integrals(theta, pe, edges, q=12):
    """Integrals of exp(theta . L(x)) (unnormalized) over consecutive
    intervals [edges[k], edges[k+1]]. theta (..., 80); returns (..., K).
    Outside the layout the factor is zero."""
    theta = np.asarray(theta, float)
    lead = theta.shape[:-1]
    th = theta.reshape(-1, theta.shape[-1])
    edges = np.asarray(edges, float)
    br = np.unique(np.concatenate([pe, np.clip(edges, pe[0], pe[-1])]))
    lo, hi = br[:-1], br[1:]
    keep = hi > lo
    lo, hi = lo[keep], hi[keep]
    gx, gw = np.polynomial.legendre.leggauss(q)
    mid, half = 0.5 * (lo + hi), 0.5 * (hi - lo)
    xs = (mid[:, None] + half[:, None] * gx[None, :]).ravel()
    pan, tloc = _panel_local(pe, xs)
    L = M._lagrange(tloc)                                   # (P, 4)
    idx = pan[:, None] * 4 + np.arange(4)[None, :]
    F = np.einsum('pk,npk->np', L, th[:, idx])              # (n, P)
    sh = F.max(1, keepdims=True)
    piece = (np.exp(F - sh).reshape(len(th), len(lo), q) * gw).sum(2) * half
    # pieces -> target intervals
    cen = mid
    k = np.searchsorted(edges, cen) - 1
    ok = (k >= 0) & (k < len(edges) - 1)
    out = np.zeros((len(th), len(edges) - 1))
    for n in range(len(th)):
        np.add.at(out[n], k[ok], piece[n, ok])
    out *= np.exp(sh)
    return out.reshape(*lead, len(edges) - 1)


def _panel_local(pe, x):
    p = np.clip(np.searchsorted(pe, x, side='right') - 1, 0, len(pe) - 2)
    # a point exactly on an edge of a zero-width panel: move to a real panel
    w = pe[p + 1] - pe[p]
    while np.any(w <= 0):
        bad = w <= 0
        p[bad] = np.minimum(p[bad] + 1, len(pe) - 2)
        w = pe[p + 1] - pe[p]
    t = 2.0 * (x - pe[p]) / w - 1.0
    return p, t


class LowRankDensity:
    """mass * sum_r a_r px_r(x) py_r(y) with normalized exp-cubic factors."""

    def __init__(self, pex, pey, a, thx, thy, mass=1.0):
        self.pex, self.pey = np.asarray(pex, float), np.asarray(pey, float)
        self.a = np.asarray(a, float)
        self.thx, self.thy = np.asarray(thx, float), np.asarray(thy, float)
        self.mass = mass
        self.lzx = np.log(interval_integrals(self.thx, self.pex, self.pex[[0, -1]])[:, 0])
        self.lzy = np.log(interval_integrals(self.thy, self.pey, self.pey[[0, -1]])[:, 0])

    def cell_integrals(self, xe, ye):
        Ix = interval_integrals(self.thx, self.pex, xe) / np.exp(self.lzx)[:, None]
        Iy = interval_integrals(self.thy, self.pey, ye) / np.exp(self.lzy)[:, None]
        return self.mass * np.einsum('r,ri,rj->ij', self.a, Ix, Iy)


# ------------------------------------------------------------ torch: binned likelihood

def _torch():
    import torch
    return torch


def subcell_consts(nsub=None, nq=NQ, dtype=None):
    """Lagrange values (nsub*nq, 4) at the Gauss points of the nsub equal
    sub-cells of the reference panel [-1, 1], and their weights in panel-
    local units (sum = 2)."""
    nsub = nsub or NSUB
    torch = _torch()
    dtype = dtype or torch.float64
    gx, gw = np.polynomial.legendre.leggauss(nq)
    t = (-1.0 + (np.arange(nsub)[:, None] + 0.5 * (gx[None, :] + 1.0)) * 2.0 / nsub).ravel()
    w = np.tile(gw / nsub, nsub)
    return torch.tensor(M._lagrange(t), dtype=dtype), torch.tensor(w, dtype=dtype)


def log_cell_integrals(theta, pe, Ls, ws, nsub=None, nq=NQ):
    """theta (B, R, 80), pe (B, 21) -> log integrals of exp(theta . L) over
    the (B, R, 20*nsub) layout-aligned sub-cells (-inf for zero width)."""
    nsub = nsub or NSUB
    torch = _torch()
    B, R, _ = theta.shape
    npan = pe.shape[1] - 1
    Th = theta.reshape(B, R, npan, 4)
    F = torch.einsum('qk,brpk->brpq', Ls, Th)                       # (B, R, P, nsub*nq)
    half = 0.5 * (pe[:, 1:] - pe[:, :-1])                          # (B, P)
    # zero-width panels: a huge negative log weight instead of -inf keeps
    # logsumexp gradients finite
    lw = torch.log((half[:, None, :, None] * ws[None, None, None, :]).clamp_min(1e-300))
    A = (F + lw).reshape(B, R, npan, nsub, nq)
    return torch.logsumexp(A, dim=4).reshape(B, R, npan * nsub)


def log_cell_probs(loga, thx, thy, pex, pey, Ls, ws):
    """log of the normalized model mass in each (x, y) sub-cell: (B, nx, ny)."""
    torch = _torch()
    lx = log_cell_integrals(thx, pex, Ls, ws)
    ly = log_cell_integrals(thy, pey, Ls, ws)
    lx = lx - torch.logsumexp(lx, dim=2, keepdim=True)
    ly = ly - torch.logsumexp(ly, dim=2, keepdim=True)
    loga = loga - torch.logsumexp(loga, dim=1, keepdim=True)
    return torch.logsumexp(loga[:, :, None, None] + lx[:, :, :, None] + ly[:, :, None, :], dim=1)


def mixture_logq(la, lx, ly, floor=-700.0):
    """log sum_r a_r Ix_r[i] Iy_r[j] as one batched matrix product: each cell
    row/column is shifted by its max over r, so only cells where every term is
    below e^-700 relative to the largest single factor underflow (clamped)."""
    torch = _torch()
    mx = lx.max(1, keepdim=True).values.clamp_min(floor)       # (B, 1, nx)
    my = ly.max(1, keepdim=True).values.clamp_min(floor)
    Ex = torch.exp(lx - mx + la[:, :, None])                   # (B, R, nx)
    Ey = torch.exp(ly - my)
    Q = torch.bmm(Ex.transpose(1, 2), Ey)                      # (B, nx, ny)
    return torch.log(Q.clamp_min(1e-300)) + mx.transpose(1, 2) + my


def binned_nll(logQ, P):
    """-sum P log Q over cells with P > 0 (P normalized per pair)."""
    torch = _torch()
    return -(P * torch.where(P > 0, logQ, torch.zeros_like(logQ))).sum(dim=(1, 2))


# ------------------------------------------------------------ per-pair fit (check)

def _nmf_kl(P, r, iters=3000, seed=0):
    rng = np.random.default_rng(seed)
    U, s, Vt = np.linalg.svd(P)
    W = np.abs(U[:, :r]) * np.sqrt(s[:r]) + 1e-6 * rng.random((P.shape[0], r))
    H = (np.abs(Vt[:r]).T * np.sqrt(s[:r])).T + 1e-6 * rng.random((r, P.shape[1]))
    for _ in range(iters):
        H *= (W.T @ (P / np.maximum(W @ H, 1e-300))) / np.maximum(W.sum(0)[:, None], 1e-300)
        W *= ((P / np.maximum(W @ H, 1e-300)) @ H.T) / np.maximum(H.sum(1)[None, :], 1e-300)
    return W, H


def _theta_from_cells(u, ce, nodes, min_sd=0.05):
    """Initial factor log-density at layout nodes: a Gaussian with the mean
    and variance of the cell masses u (K,). Smooth everywhere, so every node
    starts with gradient (an interpolated histogram floors at the empty cells,
    and a factor with no mass in a region never moves there)."""
    c = 0.5 * (ce[:-1] + ce[1:])
    u = np.maximum(u, 0) / max(u.sum(), 1e-300)
    mu = (u * c).sum()
    var = max((u * (c - mu) ** 2).sum(), min_sd ** 2)
    return -0.5 * (nodes - mu) ** 2 / var


def curvature_form():
    """K (4, 4): int_{-1}^{1} (d^2/dt^2 sum_k theta_k L_k(t))^2 dt = theta^T K theta."""
    V = np.vander(M.TN, 4, increasing=True)                 # theta = V c
    Vi = np.linalg.inv(V)
    # theta'' = 2 c2 + 6 c3 t ; int (2c2 + 6c3 t)^2 = 8 c2^2 + 24 c3^2
    C = np.zeros((4, 4)); C[2, 2] = 8.0; C[3, 3] = 24.0
    return Vi.T @ C @ Vi


def curvature_penalty(theta, pe, K):
    """sum over factors of int theta''(x)^2 dx on the layout (zero-width panels
    skipped). theta (B, R, 80), pe (B, 21)."""
    torch = _torch()
    B, R, _ = theta.shape
    Th = theta.reshape(B, R, pe.shape[1] - 1, 4)
    q = torch.einsum('brpi,ij,brpj->brp', Th, K, Th)
    half = 0.5 * (pe[:, 1:] - pe[:, :-1])
    wt = torch.where(half > 0, half.clamp_min(1e-300) ** -3, torch.zeros_like(half))
    return (q * wt[:, None, :]).sum(dim=(1, 2))


def fit_pair(P, pex, pey, R=8, iters=300, ridge=1e-9, curv=1e-4, verbose=False):
    """Fit the rank-R form to binned masses P (80, 80) on the layout-aligned
    sub-cells of (pex, pey) by binned maximum likelihood. Returns (a, thx, thy)."""
    torch = _torch()
    P = np.asarray(P, float) / P.sum()
    W, H = _nmf_kl(P, R)
    cx, cy = subcell_edges(pex), subcell_edges(pey)
    nx, ny = node_x(pex), node_x(pey)
    a0 = W.sum(0) * H.sum(1)
    thx0 = np.stack([_theta_from_cells(W[:, r], cx, nx) for r in range(R)])
    thy0 = np.stack([_theta_from_cells(H[r], cy, ny) for r in range(R)])
    Ls, ws = subcell_consts()
    K = torch.tensor(curvature_form())
    tx = torch.tensor(thx0[None], requires_grad=True)
    ty = torch.tensor(thy0[None], requires_grad=True)
    la = torch.tensor(np.log(np.maximum(a0, 1e-30))[None], requires_grad=True)
    Pt = torch.tensor(P[None]); px = torch.tensor(pex[None]); py = torch.tensor(pey[None])
    opt = torch.optim.LBFGS([tx, ty, la], lr=1.0, max_iter=100, history_size=50,
                            tolerance_grad=1e-12, tolerance_change=1e-15, line_search_fn='strong_wolfe')

    def closure():
        opt.zero_grad()
        lq = log_cell_probs(la, tx, ty, px, py, Ls, ws)
        loss = (binned_nll(lq, Pt).sum() + ridge * ((tx ** 2).sum() + (ty ** 2).sum())
                + curv * (curvature_penalty(tx, px, K) + curvature_penalty(ty, py, K)).sum())
        loss.backward()
        return loss
    for _ in range(max(1, iters // 100)):
        opt.step(closure)
    if verbose:
        Pp = P[P > 0]
        print('final nll - entropy', float(closure()) + float((Pp * np.log(Pp)).sum()))
    a = torch.softmax(la, 1)[0].detach().numpy()
    return a, tx[0].detach().numpy(), ty[0].detach().numpy()


def node_x(pe):
    mid = 0.5 * (pe[1:] + pe[:-1]); half = 0.5 * (pe[1:] - pe[:-1])
    return (mid[:, None] + half[:, None] * M.TN[None, :]).ravel()


def fit_factor(u, pe, iters=400, ridge=1e-10):
    """Binned max-likelihood fit of one exp-cubic 1-D factor (80 node values)
    to cell masses u on the layout-aligned sub-cells of pe."""
    torch = _torch()
    u = np.maximum(np.asarray(u, float), 0); u = u / u.sum()
    th = torch.tensor(_theta_from_cells(u, subcell_edges(pe), node_x(pe))[None, None], requires_grad=True)
    Ls, ws = subcell_consts()
    U = torch.tensor(u); p = torch.tensor(pe[None])
    opt = torch.optim.LBFGS([th], lr=1.0, max_iter=iters, history_size=50, tolerance_grad=1e-14,
                            tolerance_change=1e-16, line_search_fn='strong_wolfe')

    def closure():
        opt.zero_grad()
        l = log_cell_integrals(th, p, Ls, ws)[0, 0]
        l = l - torch.logsumexp(l, 0)
        loss = -(U * torch.where(U > 0, l, torch.zeros_like(l))).sum() + ridge * (th ** 2).sum()
        loss.backward()
        return loss
    for _ in range(3):
        opt.step(closure)
    return th[0, 0].detach().numpy()


def project_nmf(P, pex, pey, R=8):
    """Rank-R KL-NMF of binned P, then each factor projected onto the
    exp-cubic family separately (representability check, no joint fit)."""
    P = np.asarray(P, float) / P.sum()
    W, H = _nmf_kl(P, R)
    a = W.sum(0) * H.sum(1)
    thx = np.stack([fit_factor(W[:, r], pex) for r in range(R)])
    thy = np.stack([fit_factor(H[r], pey) for r in range(R)])
    return a / a.sum(), thx, thy, W, H


# ------------------------------------------------------------ training data

def pair_hist(gb, gc, omega, pex, pey, N, seed, nsub=None, chunk=500_000):
    """Importance-weighted histogram of the gain landing points on the
    layout-aligned sub-cells (box_mle sampler: heated mixture, g^(2p),
    isotropic scattering, both particles). Returns H / sum(w inside)."""
    rng = np.random.default_rng(seed)
    p = 1.0 - omega
    cx, cy = subcell_edges(pex, nsub), subcell_edges(pey, nsub)
    nx, ny = len(cx) - 1, len(cy) - 1
    H = np.zeros(nx * ny)
    wsum = 0.0
    done = 0
    while done < N:
        m = min(chunk, N - done)
        v, lb = M._sample_group(rng, gb, m)
        w, lc = M._sample_group(rng, gc, m)
        g = np.linalg.norm(w - v, axis=1)
        W = np.exp(lb + lc) * g ** (2 * p)
        V = 0.5 * (v + w)
        nv = rng.standard_normal((m, 3)); nv /= np.linalg.norm(nv, axis=1)[:, None]
        for sg in (1.0, -1.0):
            P = V + sg * 0.5 * g[:, None] * nv
            ix = np.searchsorted(cx, P[:, 0], side='right') - 1   # duplicates -> the real cell
            iy = np.searchsorted(cy, P[:, 1], side='right') - 1
            ok = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
            H += np.bincount(ix[ok] * ny + iy[ok], W[ok], nx * ny)
            wsum += W[ok].sum()
        done += m
    return (H / wsum).reshape(nx, ny)


def make_chunk(seed, n_pairs, N, omega=0.7, p_self=0.15, nsub=8):
    from . import box_net as BN
    rng = np.random.default_rng(seed)
    nc = BN.NPAN * nsub
    X = np.zeros((n_pairs, 13), np.float32)
    HH = np.zeros((n_pairs, nc, nc), np.float32)
    PX = np.zeros((n_pairs, BN.NPAN + 1)); PY = np.zeros((n_pairs, BN.NPAN + 1))
    for k in range(n_pairs):
        gb, gc = BN.random_pair(rng, p_self)
        pex, pey = BN.layouts(gb, gc)
        HH[k] = pair_hist(gb, gc, omega, pex, pey, N, int(rng.integers(2 ** 62)), nsub)
        X[k] = BN.features(gb, gc); PX[k] = pex; PY[k] = pey
    return X, HH, PX, PY


def make_data(path, n_pairs, N, seed0=0, jobs=128, per_job=None, nsub=8):
    """Same pair distribution and seeds convention as box_net.make_data, but
    stores binned histograms H (n, 20*nsub, 20*nsub) for the mixture model."""
    from joblib import Parallel, delayed
    per_job = per_job or max(1, n_pairs // (jobs * 8))
    nchunk = math.ceil(n_pairs / per_job)
    out = Parallel(n_jobs=jobs, verbose=0)(
        delayed(make_chunk)(seed0 + i, per_job, N, nsub=nsub) for i in range(nchunk))
    X, HH, PX, PY = (np.concatenate(z)[:n_pairs] for z in zip(*out))
    np.savez(path, X=X, H=HH, PX=PX, PY=PY, N=N, nsub=nsub)


# ------------------------------------------------------------ amortized network

def base_widths(R):
    """Per-term Gaussian widths of the base factors (S = 1 frame); distinct
    widths break the symmetry between terms."""
    return np.geomspace(0.3, 1.5, R)


def make_net(R=8, width=1024, depth=4, nin=13, head_scale=0.01):
    torch = _torch()
    nn = torch.nn
    from . import box_net as BN
    layers, d = [], nin
    for _ in range(depth):
        layers += [nn.Linear(d, width), nn.SiLU()]
        d = width
    head = nn.Linear(d, R * (1 + 2 * BN.NN))
    with torch.no_grad():
        head.weight.mul_(head_scale); head.bias.zero_()
    return nn.Sequential(*layers, head)


def params_of(net, X, pex, pey, xmu, xsd, R):
    """Network -> (log a (B, R), theta_x (B, R, 80), theta_y (B, R, 80))."""
    torch = _torch()
    from . import box_net as BN
    Z = net(((X - xmu) / xsd).float()).double()
    B = Z.shape[0]
    la = Z[:, :R]
    tx = Z[:, R:R + R * BN.NN].reshape(B, R, BN.NN)
    ty = Z[:, R + R * BN.NN:].reshape(B, R, BN.NN)
    s = torch.tensor(base_widths(R), dtype=torch.float64)
    xn, yn = BN._nodes(pex), BN._nodes(pey)
    tx = tx - 0.5 * xn[:, None, :] ** 2 / s[None, :, None] ** 2
    ty = ty - 0.5 * yn[:, None, :] ** 2 / s[None, :, None] ** 2
    return la, tx, ty


def train(train_path, val_path, out_path, R=8, width=1024, depth=4, epochs=100, batch=32, lr=1e-3,
          wd=1e-6, augment=True, threads=32, seed=0, curv=0.0, n_train=None, clip=None, keep='best', objective='nll', mse_floor=10.0, log=print):
    """loss='nll': binned likelihood on H (histogram or distilled fit probabilities).
    objective='logmse': mean squared log error vs H on cells within e^-mse_floor of the pair max
    (distillation from smooth per-pair fits only)."""
    torch = _torch()
    from . import box_net as BN
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    d = np.load(train_path); v = np.load(val_path)
    nsub = int(d['nsub'])
    n = n_train or d['X'].shape[0]
    X = torch.tensor(d['X'][:n]); H = torch.tensor(d['H'][:n]); PX = torch.tensor(d['PX'][:n]); PY = torch.tensor(d['PY'][:n])
    Xv = torch.tensor(v['X']); Hv = torch.tensor(v['H']).double(); PXv = torch.tensor(v['PX']); PYv = torch.tensor(v['PY'])
    del d, v
    xmu = torch.zeros(13); xsd = torch.ones(13) * 1.5
    xsd[12] = 2.0
    net = make_net(R, width, depth)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    steps = epochs * math.ceil(n / batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.05)
    Ls, ws = subcell_consts(nsub)
    K = torch.tensor(curvature_form())

    def loss_of(xb, hb, pxb, pyb):
        la, tx, ty = params_of(net, xb, pxb, pyb, xmu, xsd, R)
        lx = log_cell_integrals(tx, pxb, Ls, ws, nsub)
        ly = log_cell_integrals(ty, pyb, Ls, ws, nsub)
        lx = lx - torch.logsumexp(lx, 2, keepdim=True); ly = ly - torch.logsumexp(ly, 2, keepdim=True)
        la = la - torch.logsumexp(la, 1, keepdim=True)
        lq = mixture_logq(la, lx, ly)
        if objective == 'logmse':
            lp = torch.log(hb.clamp_min(1e-300))
            m = (lp > lp.amax((1, 2), keepdim=True) - mse_floor).double()
            nll = (m * (lq - lp) ** 2).sum((1, 2)) / m.sum((1, 2))
        else:
            nll = binned_nll(lq, hb)
        if curv > 0:
            nll = nll + curv * (curvature_penalty(tx, pxb, K) + curvature_penalty(ty, pyb, K))
        return nll

    best = (math.inf, None)
    for ep in range(epochs):
        net.train()
        idx = torch.randperm(n, generator=gen)
        tot = 0.0
        for i in range(0, n, batch):
            j = idx[i:i + batch]
            xb, hb, pxb, pyb = X[j], H[j], PX[j], PY[j]
            if augment:
                xb, hb, pxb, pyb = BN._augment(xb, hb, pxb, pyb, gen)
            loss = loss_of(xb, hb.double(), pxb, pyb).mean()
            opt.zero_grad(); loss.backward()
            if clip:
                torch.nn.utils.clip_grad_norm_(net.parameters(), clip)
            opt.step(); sched.step()
            tot += float(loss.detach()) * len(j)
        net.eval()
        with torch.no_grad():
            vl = sum(float(loss_of(Xv[i:i + 64], Hv[i:i + 64], PXv[i:i + 64], PYv[i:i + 64]).sum())
                     for i in range(0, Xv.shape[0], 64)) / Xv.shape[0]
        if vl < best[0] or keep == 'last':
            best = (vl, {k: t.clone() for k, t in net.state_dict().items()})
        log(f'epoch {ep:3d}  train nll {tot / n:.6f}  val nll {vl:.6f}')
    torch.save(dict(state=best[1], R=R, width=width, depth=depth, xmu=xmu, xsd=xsd, val=best[0], nsub=nsub), out_path)
    return best[0]


def load(path):
    torch = _torch()
    c = torch.load(path, weights_only=False)
    net = make_net(c['R'], c['width'], c['depth']); net.load_state_dict(c['state']); net.eval()
    return net, c


def net_density(net, c, f, pex, pey, mass=1.0):
    torch = _torch()
    with torch.no_grad():
        la, tx, ty = params_of(net, torch.tensor(f)[None], torch.tensor(pex)[None], torch.tensor(pey)[None],
                               c['xmu'], c['xsd'], c['R'])
    a = torch.softmax(la, 1)[0].numpy()
    return LowRankDensity(pex, pey, a, tx[0].numpy(), ty[0].numpy(), mass)
