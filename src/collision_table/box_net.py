"""Amortized box-pair gain density: one network over pair geometry, trained
by maximum likelihood on Monte Carlo samples (no labels).

Frame: velocities shifted per axis to the centre of the pair's 4 edges and
scaled by sqrt(S), S = Tb + Tc (so S = 1). Layout: fixed 80 nodes per axis
(the 4 sorted edges, coincident ones kept as zero-width intervals, tails
LT; 5 intervals x 4 sub-panels x 4 Chebyshev nodes), so every pair has the
same parameter shape Theta (80, 80) and

    log d0(x, y) = sum Theta[m, n] Lx_m(x) Ly_n(y) - log Z.

Because every panel uses the same local Lagrange basis, the Gauss quadrature
for Z needs only the panel widths: F = Lq Theta_panel Lq^T on each panel pair.

Data per pair: the normalized sufficient statistic That = T / sum w
(box_mle.suff_stats, heated-mixture importance sampling) and the panel
widths. Loss per pair: -<Theta, That> + log Z(Theta) (exact log-likelihood).
"""
import math

import numpy as np

from . import box_mle as M
from .box_labels import BoxGroup

LT = 6.0
NPAN = 20
NN = NPAN * (M.Q + 1)       # 80
NQ = 8                       # Gauss points per panel for Z


# ------------------------------------------------------------ geometry

def fixed_layout(e4, LT=LT):
    e = np.sort(np.asarray(e4, float))
    kn = np.concatenate([[e[0] - LT], e, [e[-1] + LT]])
    pe = [kn[0]]
    for a, b in zip(kn[:-1], kn[1:]):
        h = 0.5 * (b - a)
        pe += [a + M.LEV_R * h, a + h, b - M.LEV_R * h, b]
    return np.array(pe)


def _interval_pair(rng):
    """(ab, bb, ac, bc, relation) for one axis, S = 1 units."""
    wb, wc = np.exp(rng.uniform(math.log(0.15), math.log(3.0), 2))
    rel = rng.choice(['same', 'adjacent', 'gap', 'overlap'], p=[0.2, 0.35, 0.25, 0.2])
    ab, bb = 0.0, wb
    if rel == 'same':
        ac, bc = ab, bb
    elif rel == 'adjacent':
        if rng.random() < 0.5:
            ac, bc = bb, bb + wc
        else:
            ac, bc = ab - wc, ab
    elif rel == 'gap':
        gap = rng.uniform(0.0, 3.0)
        if rng.random() < 0.5:
            ac, bc = bb + gap, bb + gap + wc
        else:
            ac, bc = ab - gap - wc, ab - gap
    else:
        ac = rng.uniform(ab - wc, bb)
        bc = ac + wc
        if abs(ac - ab) < 1e-9 and abs(bc - bb) < 1e-9:
            ac += 0.01
            bc += 0.01
    return ab, bb, ac, bc, rel


def _overlaps(ab, bb, ac, bc):
    return min(bb, bc) - max(ab, ac) > 1e-12


def random_pair(rng, p_self=0.15):
    """A normalized box pair (gb, gc) as a tiling produces: identical (self
    pair: same box, mean and T) or boxes disjoint in the plane."""
    tb = 1.0 / (1.0 + math.exp(-rng.normal(0.0, 1.2)))
    if rng.random() < p_self:
        x = _interval_pair(rng)[:2]
        y = _interval_pair(rng)[:2]
        T = 0.5
        g = _make(x[0], x[1], y[0], y[1], T, rng)
        return _center(g, g)
    while True:
        xa = _interval_pair(rng)
        ya = _interval_pair(rng)
        if not (_overlaps(*xa[:4]) and _overlaps(*ya[:4])):
            break
    gb = _make(xa[0], xa[1], ya[0], ya[1], tb, rng)
    gc = _make(xa[2], xa[3], ya[2], ya[3], 1.0 - tb, rng)
    return _center(gb, gc)


def _make(ax, bx, ay, by, T, rng):
    s = math.sqrt(T)
    mx = 0.5 * (ax + bx) + rng.uniform(-1, 1) * (0.5 * (bx - ax) + s)
    my = 0.5 * (ay + by) + rng.uniform(-1, 1) * (0.5 * (by - ay) + s)
    return BoxGroup(ax, bx, mx, ay, by, my, T)


def _center(gb, gc):
    cx = 0.5 * (min(gb.ax, gc.ax) + max(gb.bx, gc.bx))
    cy = 0.5 * (min(gb.ay, gc.ay) + max(gb.by, gc.by))
    sh = lambda g: BoxGroup(g.ax - cx, g.bx - cx, g.mx - cx, g.ay - cy, g.by - cy, g.my - cy, g.T)
    return sh(gb), sh(gc)


def normalize_pair(gb, gc):
    """Map an arbitrary pair to the S = 1 centred frame. Returns the pair and
    (cx, cy, sS) to map densities back."""
    sS = math.sqrt(gb.T + gc.T)
    cx = 0.5 * (min(gb.ax, gc.ax) + max(gb.bx, gc.bx))
    cy = 0.5 * (min(gb.ay, gc.ay) + max(gb.by, gc.by))
    f = lambda g: BoxGroup((g.ax - cx) / sS, (g.bx - cx) / sS, (g.mx - cx) / sS,
                           (g.ay - cy) / sS, (g.by - cy) / sS, (g.my - cy) / sS, g.T / sS ** 2)
    return f(gb), f(gc), (cx, cy, sS)


def features(gb, gc):
    return np.array([gb.ax, gb.bx, gc.ax, gc.bx, gb.mx, gc.mx,
                     gb.ay, gb.by, gc.ay, gc.by, gb.my, gc.my,
                     math.log(gb.T / gc.T)], dtype=np.float32)


def layouts(gb, gc):
    return (fixed_layout([gb.ax, gb.bx, gc.ax, gc.bx]), fixed_layout([gb.ay, gb.by, gc.ay, gc.by]))


# ------------------------------------------------------------ data

def make_chunk(seed, n_pairs, N, omega=0.7, p_self=0.15):
    rng = np.random.default_rng(seed)
    X = np.zeros((n_pairs, 13), np.float32)
    TH = np.zeros((n_pairs, NN, NN), np.float32)
    PX = np.zeros((n_pairs, NPAN + 1)); PY = np.zeros((n_pairs, NPAN + 1))
    for k in range(n_pairs):
        gb, gc = random_pair(rng, p_self)
        pex, pey = layouts(gb, gc)
        T, ws = M.suff_stats(gb, gc, omega, pex, pey, N, int(rng.integers(2 ** 62)), chunk=min(N, 500_000))
        X[k] = features(gb, gc); TH[k] = T / ws; PX[k] = pex; PY[k] = pey
    return X, TH, PX, PY


def make_data(path, n_pairs, N, seed0=0, jobs=64, per_job=None):
    from joblib import Parallel, delayed
    per_job = per_job or max(1, n_pairs // (jobs * 8))
    nchunk = math.ceil(n_pairs / per_job)
    out = Parallel(n_jobs=jobs, verbose=0)(
        delayed(make_chunk)(seed0 + i, per_job, N) for i in range(nchunk))
    X, TH, PX, PY = (np.concatenate(z)[:n_pairs] for z in zip(*out))
    np.savez(path, X=X, TH=TH, PX=PX, PY=PY, N=N)


def pair_from_features(f):
    gb = BoxGroup(f[0], f[1], f[4], f[6], f[7], f[10], 1.0 / (1.0 + math.exp(-f[12])))
    gc = BoxGroup(f[2], f[3], f[5], f[8], f[9], f[11], 1.0 - gb.T)
    return gb, gc


# ------------------------------------------------------------ model (torch)

def _torch():
    import torch
    return torch


def quad_consts(dtype=None):
    torch = _torch()
    dtype = dtype or torch.float64
    gx, gw = np.polynomial.legendre.leggauss(NQ)
    Lq = M._lagrange(gx)                                  # (NQ, 4)
    return torch.tensor(Lq, dtype=dtype), torch.tensor(gw, dtype=dtype)


def log_Z(Theta, pex, pey, Lq, gw):
    """Theta (B, 80, 80), pex/pey (B, 21) panel edges. Gauss quadrature on
    every panel pair; zero-width panels get zero weight."""
    torch = _torch()
    B = Theta.shape[0]
    Th = Theta.reshape(B, NPAN, 4, NPAN, 4)
    F = torch.einsum('ia,jb,BpaPb->BpiPj', Lq, Lq, Th)    # (B, 20, NQ, 20, NQ)
    hx = 0.5 * (pex[:, 1:] - pex[:, :-1])
    hy = 0.5 * (pey[:, 1:] - pey[:, :-1])
    lwx = torch.log(hx[:, :, None] * gw[None, None, :])    # -inf for zero-width
    lwy = torch.log(hy[:, :, None] * gw[None, None, :])
    A = F + lwx[:, :, :, None, None] + lwy[:, None, None, :, :]
    return torch.logsumexp(A.reshape(B, -1), dim=1)


def nll(Theta, That, pex, pey, Lq, gw):
    return -(Theta * That).sum(dim=(1, 2)) + log_Z(Theta, pex, pey, Lq, gw)


def _nodes(pe):
    torch = _torch()
    TN = torch.tensor(M.TN.copy(), dtype=pe.dtype)
    mid = 0.5 * (pe[:, 1:] + pe[:, :-1]); half = 0.5 * (pe[:, 1:] - pe[:, :-1])
    return (mid[:, :, None] + half[:, :, None] * TN).reshape(pe.shape[0], NN)


def base_theta(pex, pey, mom=None):
    """Gaussian base in node coordinates that the network output is added to.
    mom None: unit variance at the origin (S = 1 frame). mom (B, 5) =
    (mean x, mean y, var x, var y, cov xy) of the gain landing density: the
    moment-matched Gaussian. Cubic panels reproduce a quadratic exactly, so
    this is the exact log-Gaussian on the layout."""
    xn, yn = _nodes(pex), _nodes(pey)
    if mom is None:
        return -0.5 * (xn[:, :, None] ** 2 + yn[:, None, :] ** 2)
    mom = mom.to(xn.dtype)
    mx, my, vx, vy, cxy = mom.unbind(1)
    det = vx * vy - cxy ** 2
    a, b, c = vy / det, -cxy / det, vx / det                  # precision matrix
    dx = (xn - mx[:, None])[:, :, None]; dy = (yn - my[:, None])[:, None, :]
    return -0.5 * (a[:, None, None] * dx ** 2 + 2 * b[:, None, None] * dx * dy + c[:, None, None] * dy ** 2)


def moments_TH(TH, pex, pey):
    """(B, 5) landing moments (mean x, mean y, var x, var y, cov xy) from
    normalized sufficient statistics. Exact up to the mass beyond the layout
    tails: x, y, x^2, xy, y^2 all lie in the span of the cubic panel bases."""
    torch = _torch()
    TH = TH.to(pex.dtype)
    xn, yn = _nodes(pex), _nodes(pey)
    m0 = TH.sum(dim=(1, 2))
    px = TH.sum(2) / m0[:, None]; py = TH.sum(1) / m0[:, None]
    mx = (px * xn).sum(1); my = (py * yn).sum(1)
    vx = (px * xn ** 2).sum(1) - mx ** 2; vy = (py * yn ** 2).sum(1) - my ** 2
    cxy = torch.einsum('bm,bmn,bn->b', xn, TH, yn) / m0 - mx * my
    return torch.stack([mx, my, vx, vy, cxy], 1)


def mom_features(mom):
    """Gaussian parameters as network inputs: means, log std, correlation."""
    torch = _torch()
    sx, sy = mom[:, 2].sqrt(), mom[:, 3].sqrt()
    return torch.stack([mom[:, 0], mom[:, 1], sx.log(), sy.log(), mom[:, 4] / (sx * sy)], 1)


def net_inputs(X, mom=None, sorted_edges=False):
    """13 geometry features, optionally + sorted x and y edges (8), which are
    continuous where the layout ordering of the 4 edges changes, optionally
    + the landing-Gaussian parameters (5)."""
    torch = _torch()
    parts = [X]
    if sorted_edges:
        parts += [X[:, [0, 1, 2, 3]].sort(1).values, X[:, [6, 7, 8, 9]].sort(1).values]
    if mom is not None:
        parts.append(mom_features(mom).to(X.dtype))
    return torch.cat(parts, 1)


def n_inputs(use_mom, sorted_edges):
    return 13 + 8 * bool(sorted_edges) + 5 * bool(use_mom)


def make_net(width=512, depth=4, nin=13):
    torch = _torch()
    nn = torch.nn
    layers, d = [], nin
    for _ in range(depth):
        layers += [nn.Linear(d, width), nn.SiLU()]
        d = width
    head = nn.Linear(d, NN * NN)
    nn.init.zeros_(head.weight); nn.init.zeros_(head.bias)
    return nn.Sequential(*layers, head)


def theta_of(net, X, pex, pey, xmu, xsd, mom=None, sorted_edges=False):
    Xi = net_inputs(X, mom, sorted_edges)
    Z = net(((Xi - xmu) / xsd).float()).double().reshape(-1, NN, NN)
    return Z + base_theta(pex, pey, mom)


def pair_density(Theta, pex, pey, mass=1.0):
    """numpy PairDensity for one pair from a (80, 80) Theta."""
    torch = _torch()
    Lq, gw = quad_consts()
    Th = torch.as_tensor(Theta, dtype=torch.float64)[None]
    lz = float(log_Z(Th, torch.as_tensor(pex)[None], torch.as_tensor(pey)[None], Lq, gw)[0])
    return M.PairDensity(pex, pey, np.asarray(Theta, float), lz, mass)


# ------------------------------------------------------------ training

def _augment(X, TH, PX, PY, gen):
    """Random exact symmetries per pair: particle swap b<->c, axis swap
    x<->y, reflection of each axis."""
    torch = _torch()
    B = X.shape[0]
    X = X.clone(); TH = TH.clone(); PX = PX.clone(); PY = PY.clone()
    r = torch.rand(B, 4, generator=gen) < 0.5
    # particle swap
    s = r[:, 0]
    if s.any():
        perm = torch.tensor([2, 3, 0, 1, 5, 4, 8, 9, 6, 7, 11, 10, 12])
        Xs = X[s][:, perm]; Xs[:, 12] = -Xs[:, 12]; X[s] = Xs
    # reflections
    for k, (sl, P) in enumerate(((slice(0, 6), 'x'), (slice(6, 12), 'y'))):
        s = r[:, 1 + k]
        if s.any():
            o = sl.start
            Xr = X[s].clone()
            Xr[:, o + 0], Xr[:, o + 1] = -X[s][:, o + 1], -X[s][:, o + 0]
            Xr[:, o + 2], Xr[:, o + 3] = -X[s][:, o + 3], -X[s][:, o + 2]
            Xr[:, o + 4], Xr[:, o + 5] = -X[s][:, o + 4], -X[s][:, o + 5]
            X[s] = Xr
            if P == 'x':
                PX[s] = -PX[s].flip(1); TH[s] = TH[s].flip(1)
            else:
                PY[s] = -PY[s].flip(1); TH[s] = TH[s].flip(2)
    # axis swap
    s = r[:, 3]
    if s.any():
        perm = torch.tensor([6, 7, 8, 9, 10, 11, 0, 1, 2, 3, 4, 5, 12])
        X[s] = X[s][:, perm]
        TH[s] = TH[s].transpose(1, 2)
        PX[s], PY[s] = PY[s].clone(), PX[s].clone()
    return X, TH, PX, PY


def train(train_path, val_path, out_path, width=512, depth=4, epochs=100, batch=32, lr=1e-3,
          wd=1e-6, augment=True, threads=32, seed=0, n_train=None, use_mom=False, sorted_edges=False,
          log=print):
    """use_mom: Gaussian base and input features from the pair's landing
    moments (here taken from the sample statistics, i.e. an oracle for an
    exact moment computation); sorted_edges: 8 extra sorted-edge inputs."""
    torch = _torch()
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    paths = train_path if isinstance(train_path, (list, tuple)) else [train_path]
    ds = [np.load(q) for q in paths]
    d = {k: np.concatenate([z[k] for z in ds]) for k in ('X', 'TH', 'PX', 'PY')}
    v = np.load(val_path)
    n = n_train or d['X'].shape[0]
    X = torch.tensor(d['X'][:n]); TH = torch.tensor(d['TH'][:n]); PX = torch.tensor(d['PX'][:n]); PY = torch.tensor(d['PY'][:n])
    del d, ds
    Xv = torch.tensor(v['X']); THv = torch.tensor(v['TH']).double(); PXv = torch.tensor(v['PX']); PYv = torch.tensor(v['PY'])
    nin = n_inputs(use_mom, sorted_edges)
    xmu = torch.zeros(nin); xsd = torch.ones(nin) * 1.5      # symmetric scaling (augmentation-invariant)
    xsd[12] = 2.0
    mom_of = (lambda T, px, py: moments_TH(T, px, py)) if use_mom else (lambda T, px, py: None)
    momv = mom_of(THv, PXv, PYv)
    net = make_net(width, depth, nin)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    steps = epochs * math.ceil(n / batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.05)
    Lq, gw = quad_consts()
    best = (math.inf, None)
    for ep in range(epochs):
        net.train()
        idx = torch.randperm(n, generator=gen)
        tot = 0.0
        for i in range(0, n, batch):
            j = idx[i:i + batch]
            xb, tb, pxb, pyb = X[j], TH[j], PX[j], PY[j]
            if augment:
                xb, tb, pxb, pyb = _augment(xb, tb, pxb, pyb, gen)
            Th = theta_of(net, xb, pxb, pyb, xmu, xsd, mom_of(tb, pxb, pyb), sorted_edges)
            loss = nll(Th, tb.double(), pxb, pyb, Lq, gw).mean()
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tot += float(loss.detach()) * len(j)
        net.eval()
        with torch.no_grad():
            vl = 0.0
            for i in range(0, Xv.shape[0], 128):
                sl = slice(i, i + 128)
                vl += float(nll(theta_of(net, Xv[sl], PXv[sl], PYv[sl], xmu, xsd, None if momv is None else momv[sl], sorted_edges), THv[sl], PXv[sl], PYv[sl], Lq, gw).sum())
            vl /= Xv.shape[0]
        if vl < best[0]:
            best = (vl, {k: t.clone() for k, t in net.state_dict().items()})
        log(f'epoch {ep:3d}  train nll {tot / n:.6f}  val nll {vl:.6f}')
    torch.save(dict(state=best[1], width=width, depth=depth, xmu=xmu, xsd=xsd, val=best[0],
                    use_mom=use_mom, sorted_edges=sorted_edges), out_path)
    return best[0]


def load(path):
    torch = _torch()
    c = torch.load(path, weights_only=False)
    net = make_net(c['width'], c['depth'], len(c['xmu'])); net.load_state_dict(c['state']); net.eval()
    net.use_mom = c.get('use_mom', False); net.sorted_edges = c.get('sorted_edges', False)
    return net, c['xmu'], c['xsd']


def net_theta(net, xmu, xsd, f, pex, pey, mom=None):
    """mom: the pair's 5 landing moments (needed iff the net was trained
    with use_mom)."""
    torch = _torch()
    m = torch.as_tensor(np.asarray(mom, float))[None] if getattr(net, 'use_mom', False) else None
    with torch.no_grad():
        return theta_of(net, torch.tensor(f)[None], torch.tensor(pex)[None], torch.tensor(pey)[None], xmu, xsd,
                        m, getattr(net, 'sorted_edges', False))[0].numpy()
