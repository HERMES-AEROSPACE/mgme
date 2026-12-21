"""Neural-network GAIN surrogate for slab-group collisions (loss is exact).

    python -m src.collision_table.slab_gain_nn data  --tag g2
    python -m src.collision_table.slab_gain_nn train --tag g1
    python -m src.collision_table.slab_gain_nn score --tag g1

What is learned
---------------
After the closed-form sphere average, the gain of a unit-density pair (b, c)
is two POSITIVE functions of the post-collision vx' = x (both particles):

    d0(x) = vx' density,   t(x) = E[|v'_perp|^2 | vx' = x],
    gain density of phi = (1, vx, |v|^2) = (1, x, x^2 + t(x)) * d0(x).

The network outputs log d0 (minus a Gaussian baseline) and log t at fixed
nodes of the PAIR FRAME (slab_pair_tt: shift X0 = mean of the two in-box
means, scale s = sqrt(Tb + Tc); 6 coordinates z). The nodes come from the
pair's 4 window edges: 5 intervals (tail, 3 between the sorted edges, tail),
each split into 4 sub-panels graded toward its ends (ratio LEV_R), Q+1
Chebyshev nodes per sub-panel. Between nodes: the degree-Q interpolant per
sub-panel. Log space gives each receiving slab RELATIVE accuracy, however
far into a tail it sits; this is what the cumulative-output TT lacked.

Conservation: per pair, d0 is tilted by exp(a + b u) and t scaled by g so
the pair's total gain of (1, vx, |v|^2) equals its exact total loss
(slab_labels.pair_loss). Then every cell conserves exactly.

Labels: slab_labels.pair_gain_density_2d (transverse integral in closed
form; exact relative accuracy in far tails).
"""
import argparse
import json
import os
import time

import numpy as np

from .slab_labels import SlabGroup, batch_loss, pair_gain_density_2d, pair_loss
from .slab_pair_tt import COORDS, coords_from_groups, groups_from_coords

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, 'results')

LT = 10.0          # tail interval length (pair-frame units)
LEV_R = 0.25       # grading: sub-panel edges at h*r from each interval end
Q = 3              # degree per sub-panel
NPI = 4            # sub-panels per interval
NI = 5             # intervals
NPAN = NI * NPI
NN_ = NPAN * (Q + 1)               # nodes per function (80)
CLIP = 60.0        # log d0 is clipped at max - CLIP (relative density e^-60)
OMEGA_RANGE = (0.5, 1.0)
BOX_LO = np.array([c[1] for c in COORDS])     # legacy input box (models without a stored box)
BOX_HI = np.array([c[2] for c in COORDS])


def make_box(lrho=None):
    """(lo, hi) input box: the COORDS box with |lrho| widened to `lrho`
    (log temperature ratio of the pair; Ma 10 shocks reach ~3.8)."""
    lo, hi = BOX_LO.copy(), BOX_HI.copy()
    if lrho is not None:
        lo[1], hi[1] = -lrho, lrho
    return lo, hi

TN = np.cos(np.pi * (np.arange(Q + 1) + 0.5) / (Q + 1))[::-1]     # Chebyshev-Gauss nodes
_V = np.polynomial.chebyshev.chebvander(TN, Q)
VINV = np.linalg.inv(_V)                                          # values -> Chebyshev coefs
GLX, GLW = np.polynomial.legendre.leggauss(8)


# ------------------------------------------------------------------ layout

def knots(gb, gc):
    e = np.sort(np.concatenate([gb.window(), gc.window()]))
    return np.concatenate([[e[0] - LT], e, [e[-1] + LT]])


def panel_edges(kn):
    """(NPAN + 1,) sub-panel edges from the 6 knots."""
    out = [kn[0]]
    for i in range(NI):
        a, b = kn[i], kn[i + 1]
        h = 0.5 * (b - a)
        out += [a + LEV_R * h, a + h, b - LEV_R * h, b]
    return np.array(out)


def node_x(pe):
    mid = 0.5 * (pe[1:] + pe[:-1])
    half = 0.5 * (pe[1:] - pe[:-1])
    return (mid[:, None] + half[:, None] * TN[None, :]).ravel()


def baseline(Ltot, x):
    """Normalization of log d0: the peak height of a Gaussian with the pair's
    exact total gain mass and a third of its per-particle energy spread as the
    vx variance. No quadratic term: log d0 is clipped at max - CLIP in the far
    tails, where a Gaussian baseline would keep falling and blow the residual
    up (to +80); the per-node standardization carries the shape instead."""
    M = Ltot[0]
    mu = Ltot[1] / M
    v = max((Ltot[2] / M - mu * mu) / 3.0, 0.05)
    return np.full_like(x, np.log(M) - 0.5 * np.log(2 * np.pi * v))


# ------------------------------------------------------------------ labels

def label(z, omega):
    """Exact node values for pair-frame coordinates z: (log d0, log t, Lb, Lc).
    log d0 = -inf / log t = nan where the density underflows."""
    gb, gc = groups_from_coords(z)
    x = node_x(panel_edges(knots(gb, gc)))
    d = pair_gain_density_2d(gb, gc, omega, x)
    Lb, Lc = pair_loss(gb, gc, omega)
    with np.errstate(divide='ignore', invalid='ignore'):
        ld0 = np.log(d[0])
        t = d[2] / d[0] - x * x
        lt = np.where((d[0] > 0) & (t > 0), np.log(np.where(t > 0, t, 1.0)), np.nan)
    return ld0, lt, Lb, Lc


def targets(ld0, lt, Lb, Lc, x):
    """Network targets and weights from raw labels (per pair)."""
    top = np.nanmax(ld0)
    rel = ld0 - top
    ld0c = np.where(np.isfinite(rel) & (rel > -CLIP), ld0, top - CLIP)
    y0 = ld0c - baseline(Lb + Lc, x)
    w0 = np.where(rel > -40.0, 1.0, 0.05)
    ok = np.isfinite(lt)
    if ok.any():
        y1 = np.where(ok, lt, np.interp(x, x[ok], lt[ok]))
    else:
        y1 = np.zeros_like(x)
    w1 = np.where(ok & (rel > -40.0), 1.0, 0.0)
    return np.concatenate([y0, y1]), np.concatenate([w0, w1])


def geometry(z):
    """Pair-frame geometry the node layout is built from: the 4 sorted window
    edges, both means, both sqrt(T) (smooth functions of z; given explicitly so
    the network need not rediscover them)."""
    gb, gc = groups_from_coords(z)
    e = np.sort(np.concatenate([gb.window(), gc.window()]))
    return np.concatenate([e / 10.0, [gb.m / 10.0, gc.m / 10.0, np.sqrt(gb.T), np.sqrt(gc.T)]])


def in_norm(z, omega, features=True, box=None):
    """Network input: the 6 coordinates (sqrt D) and omega, mapped to ~[-1, 1]
    over `box` (default: the legacy COORDS box), plus (features=True) the
    pair-frame geometry."""
    z = np.atleast_2d(z)
    u = np.array(z, dtype=float, copy=True)
    u[:, 0] = np.sqrt(np.maximum(u[:, 0], 0.0))
    lo, hi = box if box is not None else (BOX_LO, BOX_HI)
    u = 2 * (u - lo) / (hi - lo) - 1
    om = 2 * (np.atleast_1d(omega) - OMEGA_RANGE[0]) / (OMEGA_RANGE[1] - OMEGA_RANGE[0]) - 1
    parts = [u, om[:, None]]
    if features:
        parts.append(np.array([geometry(zz) for zz in z]))
    return np.concatenate(parts, axis=1)


def _label_job(z, omega):
    gb, gc = groups_from_coords(z)
    x = node_x(panel_edges(knots(gb, gc)))
    ld0, lt, Lb, Lc = label(z, omega)
    y, w = targets(ld0, lt, Lb, Lc, x)
    return y, w, np.concatenate([Lb, Lc])


def _v1_arrays():
    with np.load(os.path.join(RES, 'slab_train_v1.npz')) as f:      # npz access is lazy: load once
        return {k: f[k] for k in f.files}


def _same_box_maxwellian(groups, n):
    """f_M of a cell: its total n, u, T as a Maxwellian on the SAME boxes."""
    from scipy import special
    N = n.sum()
    px = sum(nk * g.moments()[1] for g, nk in zip(groups, n))
    E = sum(nk * g.moments()[4] for g, nk in zip(groups, n))
    u = px / N
    T = (E / N - u * u) / 3.0
    e = np.array([g.a for g in groups] + [groups[-1].b])
    return [SlabGroup(g.a, g.b, u, T) for g in groups], N * np.diff(special.ndtr((e - u) / np.sqrt(T)))


def make_data(tag, n_real=200000, n_jit=60000, n_max=40000, n_box=15000, seed=0, n_jobs=96,
              lrho=None, extra=None, n_hot=0):
    """Training pairs (z, omega) from four sources, labelled in parallel:
    real   pairs of slab_train_v1 cells, at the cell's omega
    jit    real pairs with their coordinates jittered (coverage near real)
    max    pairs of the same-box Maxwellian of real cells (what equilibrium
           subtraction evaluates), weight > 1e-14 of the cell total
    box    uniform in the coordinate box (thin coverage)
    snap   (extra) pairs from saved run snapshots: a dict of arrays Z, OM
    hot    real pairs with |lrho| > 2 pushed further out in |lrho| (n_hot)
    lrho: widen the input box in log temperature ratio (stored with the data)."""
    from joblib import Parallel, delayed
    rng = np.random.default_rng(seed)
    D = _v1_arrays()
    g0 = D['cell_g0']
    cell_of_group = np.repeat(np.arange(g0.size - 1), np.diff(g0))
    grp = lambda g: SlabGroup(D['grp_a'][g], D['grp_b'][g], D['grp_m'][g], D['grp_T'][g])
    lo, hi = make_box(lrho)
    Z, OM, SRC = [], [], []
    idx = rng.choice(D['pair_b'].size, min(n_real, D['pair_b'].size), replace=False)
    for k in idx:
        Z.append(coords_from_groups(grp(D['pair_b'][k]), grp(D['pair_c'][k]))[0])
        OM.append(D['cell_omega'][cell_of_group[D['pair_b'][k]]]); SRC.append(0)
    sd = np.array([0.15, 0.3, 0.15, 0.2, 0.15, 0.2])
    for k in rng.choice(len(idx), n_jit):
        u = Z[k].copy(); u[0] = np.sqrt(u[0])
        u = np.clip(u + sd * rng.standard_normal(6), lo, hi); u[0] = u[0] ** 2
        Z.append(u); OM.append(rng.uniform(*OMEGA_RANGE)); SRC.append(1)
    nm = 0
    while nm < n_max:
        ci = rng.integers(g0.size - 1)
        groups = [grp(g) for g in range(g0[ci], g0[ci + 1])]
        gM, nM = _same_box_maxwellian(groups, D['grp_n'][g0[ci]:g0[ci + 1]])
        S = len(gM)
        pb, pc = np.triu_indices(S)
        w = nM[pb] * nM[pc]
        for k in np.where(w > 1e-14 * w.sum())[0]:
            Z.append(coords_from_groups(gM[pb[k]], gM[pc[k]])[0]); OM.append(D['cell_omega'][ci]); SRC.append(2)
            nm += 1
    for _ in range(n_box):
        u = rng.uniform(lo, hi); u[0] = u[0] ** 2
        Z.append(u); OM.append(rng.uniform(*OMEGA_RANGE)); SRC.append(3)
    if extra is not None:
        for z, om in zip(extra['Z'], extra['OM']):
            Z.append(np.asarray(z, float)); OM.append(float(om)); SRC.append(5)
    if n_hot:
        pool = [k for k in range(len(idx)) if abs(Z[k][1]) > 2.0]
        if extra is not None:
            base = len(Z) - len(extra['Z'])
            pool += [base + k for k in range(len(extra['Z'])) if abs(extra['Z'][k][1]) > 2.0]
        for k in rng.choice(pool, n_hot):
            u = Z[k].copy(); u[0] = np.sqrt(u[0])
            u = u + sd * rng.standard_normal(6)
            u[1] = np.sign(u[1]) * (abs(u[1]) + rng.uniform(0.0, 1.0))
            u = np.clip(u, lo, hi); u[0] = u[0] ** 2
            Z.append(u); OM.append(rng.uniform(*OMEGA_RANGE)); SRC.append(6)
    Z, OM, SRC = np.array(Z), np.array(OM), np.array(SRC)
    names = ['real', 'jit', 'max', 'box', 'hard', 'snap', 'hot']
    print(f'{len(Z)} pairs: ' + ', '.join(f'{nm_} {np.sum(SRC == i)}' for i, nm_ in enumerate(names) if np.any(SRC == i)), flush=True)
    t0 = time.perf_counter()
    res = Parallel(n_jobs=n_jobs, batch_size=64)(delayed(_label_job)(z, om) for z, om in zip(Z, OM))
    print(f'labels in {time.perf_counter() - t0:.0f} s', flush=True)
    Y = np.array([r[0] for r in res]); W = np.array([r[1] for r in res]); L = np.array([r[2] for r in res])
    t0 = time.perf_counter()
    X = Parallel(n_jobs=n_jobs, batch_size=2048)(delayed(in_norm)(z[None], np.array([om]), True, (lo, hi))
                                                 for z, om in zip(Z, OM))
    X = np.concatenate(X)
    print(f'features in {time.perf_counter() - t0:.0f} s', flush=True)
    np.savez_compressed(os.path.join(RES, f'gain_nn_data_{tag}.npz'), Z=Z, OM=OM, Y=Y, W=W, L=L, src=SRC, X=X,
                        box_lo=lo, box_hi=hi)


def pair_error(net, X, Y, W, chunk=20000):
    """Per-pair difficulty: max |log error| over the nodes that matter (d0 within
    e^-25 of the pair's peak; t where it is a valid target there too)."""
    out = np.empty(len(X))
    for i in range(0, len(X), chunk):
        P = net(X[i:i + chunk])
        y = Y[i:i + chunk]
        rel = y[:, :NN_] - y[:, :NN_].max(1, keepdims=True)
        m = rel > -25.0
        e0 = np.where(m, np.abs(P[:, :NN_] - y[:, :NN_]), 0.0).max(1)
        mt = m & (W[i:i + chunk, NN_:] > 0.5)
        e1 = np.where(mt, np.abs(P[:, NN_:] - y[:, NN_:]), 0.0).max(1)
        out[i:i + chunk] = np.maximum(e0, e1)
    return out


def make_hard_data(tag, model, base_data, n_keep=100000, n_jit1=200000, n_jit2=100000, n_max=50000,
                   seed=1, n_jobs=96):
    """Hard-example mining: label a large candidate pool near the real
    distribution (all real pairs, real pairs jittered at 1x and 2x the make_data
    spread, extra same-box-Maxwellian pairs), score it with `model`, keep the
    n_keep hardest (src 4) and append them to `base_data`."""
    from joblib import Parallel, delayed
    rng = np.random.default_rng(seed)
    D = _v1_arrays()
    g0 = D['cell_g0']
    cell_of_group = np.repeat(np.arange(g0.size - 1), np.diff(g0))
    grp = lambda g: SlabGroup(D['grp_a'][g], D['grp_b'][g], D['grp_m'][g], D['grp_T'][g])
    lo = np.array([c[1] for c in COORDS]); hi = np.array([c[2] for c in COORDS])
    Z, OM = [], []
    for k in range(D['pair_b'].size):
        Z.append(coords_from_groups(grp(D['pair_b'][k]), grp(D['pair_c'][k]))[0])
        OM.append(D['cell_omega'][cell_of_group[D['pair_b'][k]]])
    n_real = len(Z)
    sd = np.array([0.15, 0.3, 0.15, 0.2, 0.15, 0.2])
    for n_j, f in ((n_jit1, 1.0), (n_jit2, 2.0)):
        for k in rng.choice(n_real, n_j):
            u = Z[k].copy(); u[0] = np.sqrt(u[0])
            u = np.clip(u + f * sd * rng.standard_normal(6), lo, hi); u[0] = u[0] ** 2
            Z.append(u); OM.append(rng.uniform(*OMEGA_RANGE))
    nm = 0
    while nm < n_max:
        ci = rng.integers(g0.size - 1)
        groups = [grp(g) for g in range(g0[ci], g0[ci + 1])]
        gM, nM = _same_box_maxwellian(groups, D['grp_n'][g0[ci]:g0[ci + 1]])
        pb, pc = np.triu_indices(len(gM))
        w = nM[pb] * nM[pc]
        for k in np.where(w > 1e-14 * w.sum())[0]:
            Z.append(coords_from_groups(gM[pb[k]], gM[pc[k]])[0]); OM.append(D['cell_omega'][ci]); nm += 1
    Z, OM = np.array(Z), np.array(OM)
    print(f'pool {len(Z)} (real {n_real})', flush=True)
    t0 = time.perf_counter()
    res = Parallel(n_jobs=n_jobs, batch_size=64)(delayed(_label_job)(z, om) for z, om in zip(Z, OM))
    Y = np.array([r[0] for r in res]); W = np.array([r[1] for r in res]); L = np.array([r[2] for r in res])
    del res
    X = np.concatenate(Parallel(n_jobs=n_jobs, batch_size=2048)(
        delayed(in_norm)(z[None], np.array([om])) for z, om in zip(Z, OM)))
    print(f'labels + features in {time.perf_counter() - t0:.0f} s', flush=True)
    good = np.isfinite(Y).all(1) & np.isfinite(X).all(1)
    err = np.full(len(Z), -1.0)
    err[good] = pair_error(GainNet(os.path.join(RES, f'gain_nn_{model}.npz')), X[good], Y[good], W[good])
    is_real = np.arange(len(Z)) < n_real
    for lab, m in (('real', is_real & good), ('jit/max', ~is_real & good)):
        print(f'{model} pool error {lab}: median {np.median(err[m]):.1e} p90 {np.quantile(err[m], .9):.1e} '
              f'p99 {np.quantile(err[m], .99):.1e} max {err[m].max():.1e}', flush=True)
    keep = np.argsort(-err)[:n_keep]
    print(f'kept {n_keep}: error >= {err[keep].min():.2e}, {is_real[keep].mean():.0%} real; '
          f'sqrt D quantiles {np.quantile(np.sqrt(Z[keep, 0]), [.1, .5, .9]).round(2)} vs pool '
          f'{np.quantile(np.sqrt(Z[:, 0]), [.1, .5, .9]).round(2)}', flush=True)
    B = np.load(os.path.join(RES, f'gain_nn_data_{base_data}.npz')); B = {k: B[k] for k in B.files}
    np.savez_compressed(os.path.join(RES, f'gain_nn_data_{tag}.npz'),
                        Z=np.concatenate([B['Z'], Z[keep]]), OM=np.concatenate([B['OM'], OM[keep]]),
                        Y=np.concatenate([B['Y'], Y[keep]]), W=np.concatenate([B['W'], W[keep]]),
                        L=np.concatenate([B['L'], L[keep]]), X=np.concatenate([B['X'], X[keep]]),
                        src=np.concatenate([B['src'], np.full(n_keep, 4)]))


# ------------------------------------------------------------------- model

class GainNet:
    """Numpy forward pass of the trained MLP (SiLU), plus output scaling."""

    def __init__(self, path):
        f = np.load(path)
        self.Ws = [f[f'W{i}'] for i in range(int(f['n_layers']))]
        self.bs = [f[f'b{i}'] for i in range(int(f['n_layers']))]
        self.y_mu, self.y_sd = f['y_mu'], f['y_sd']
        self.features = bool(f['features']) if 'features' in f.files else False
        # multi-stage: this net fits the residual of a base model (Wang & Lai 2024)
        self.base = GainNet(os.path.join(RES, f"gain_nn_{str(f['base'])}.npz")) if 'base' in f.files else None
        self.features_any = self.features or (self.base is not None and self.base.features_any)
        self.kappa = float(f['kappa']) if 'kappa' in f.files else None
        self.box = (f['box_lo'], f['box_hi']) if 'box_lo' in f.files else (BOX_LO, BOX_HI)

    def __call__(self, X):
        """X: in_norm(..., features=True) (sliced to 7 columns for nets without features)."""
        h = X if self.features else X[:, :7]
        for i, (W, b) in enumerate(zip(self.Ws, self.bs)):
            h = h @ W.T + b
            if i == 0 and self.kappa:
                h = np.sin(self.kappa * h)
            elif i < len(self.Ws) - 1:
                h = h / (1.0 + np.exp(-h))
        out = h * self.y_sd + self.y_mu
        return out + self.base(X) if self.base is not None else out


def train(tag, width=384, depth=5, epochs=400, lr=2e-3, batch=512, seed=0, threads=32, data=None, out=None, base=None,
          tail_rel=None, huber=None, kappa=None):
    """tail_rel: full weight only for d0/t nodes within e^tail_rel of the pair's
    peak (0.05 below); huber: Huber loss with this delta in log units (robust to
    the few unfittable deep-tail pairs that hard mining brings in)."""
    import torch
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    f = np.load(os.path.join(RES, f'gain_nn_data_{data or tag}.npz'))
    f = {k: f[k] for k in f.files}
    features = 'X' in f
    if base and 'box_lo' in f:
        bb = GainNet(os.path.join(RES, f'gain_nn_{base}.npz')).box
        if not (np.allclose(bb[0], f['box_lo']) and np.allclose(bb[1], f['box_hi'])):
            raise ValueError('base model and data use different input boxes')
    X = (f['X'] if features else in_norm(f['Z'], f['OM'], features=False)).astype(np.float32)
    Y, W = f['Y'], f['W']
    SRC = f['src']
    good = np.isfinite(Y).all(1) & np.isfinite(X).all(1)
    X, Y, W, SRC = X[good], Y[good], W[good], SRC[good]
    if tail_rel is not None:
        rel = Y[:, :NN_] - Y[:, :NN_].max(1, keepdims=True)      # baseline is a per-pair constant
        low = np.concatenate([rel < tail_rel, rel < tail_rel], axis=1)
        W = np.where(low, np.minimum(W, 0.05), W)
    if base:
        if not features:
            raise ValueError('a multi-stage model needs data with features (X)')
        Y = Y - GainNet(os.path.join(RES, f'gain_nn_{base}.npz'))(X.astype(float))
        print(f'stage on top of {base}: residual sd (weighted, d0 nodes) {np.sqrt((W[:, :NN_] * Y[:, :NN_] ** 2).sum() / W[:, :NN_].sum()):.2e}', flush=True)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(X))
    nv = len(X) // 20
    vi, ti = perm[:nv], perm[nv:]
    y_mu = (Y[ti] * W[ti]).sum(0) / np.maximum(W[ti].sum(0), 1e-9)
    y_sd = np.sqrt((W[ti] * (Y[ti] - y_mu) ** 2).sum(0) / np.maximum(W[ti].sum(0), 1e-9)) + 1e-3
    Yn = ((Y - y_mu) / y_sd).astype(np.float32)
    Wn = W.astype(np.float32)
    layers = []
    d_in = X.shape[1]
    for _ in range(depth):
        layers += [torch.nn.Linear(d_in, width), torch.nn.SiLU()]
        d_in = width
    layers.append(torch.nn.Linear(d_in, Y.shape[1]))
    if kappa:                       # sine first layer, frequency kappa (Wang & Lai multi-stage)
        class Sin(torch.nn.Module):
            def forward(self, h):
                return torch.sin(kappa * h)
        layers[1] = Sin()
    net = torch.nn.Sequential(*layers)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    steps = epochs * int(np.ceil(len(ti) / batch))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    Xt, Yt, Wt = map(torch.from_numpy, (X, Yn, Wn))
    sd_t = torch.from_numpy(y_sd.astype(np.float32))

    def loss_fn(idx):
        pred = net(Xt[idx])
        # error in the ORIGINAL log units (relative error of d0, t), weighted
        r = (pred - Yt[idx]) * sd_t
        if huber is not None:
            a = r.abs()
            return (Wt[idx] * torch.where(a < huber, r ** 2, 2 * huber * a - huber ** 2)).mean()
        return (Wt[idx] * r ** 2).mean()

    t0 = time.perf_counter()
    for ep in range(epochs):
        net.train()
        p = torch.from_numpy(rng.permutation(ti))
        for k in range(0, len(p), batch):
            opt.zero_grad()
            l = loss_fn(p[k:k + batch])
            l.backward()
            opt.step()
            sched.step()
        if ep % 20 == 0 or ep == epochs - 1:
            net.eval()
            with torch.no_grad():
                vl = loss_fn(torch.from_numpy(vi)).item()
                pred = net(Xt[torch.from_numpy(vi)]).numpy()
            err = np.abs((pred - Yn[vi]) * y_sd) * (W[vi] > 0.5)
            real = SRC[vi] == 0
            er = err[real][W[vi][real] > 0.5]
            print(f'ep {ep:4d}  val rms log-err {np.sqrt(vl):.2e}  max |log err| d0 {err[:, :NN_].max():.2e} '
                  f't {err[:, NN_:].max():.2e}  p99 {np.quantile(err.max(1), .99):.2e} | real pairs: median {np.median(er):.1e} '
                  f'p99 {np.quantile(er, .99):.1e}  {time.perf_counter() - t0:.0f} s', flush=True)
    res = {'n_layers': np.array(len([l for l in net if isinstance(l, torch.nn.Linear)])),
           'y_mu': y_mu, 'y_sd': y_sd, 'features': np.array(features)}
    if 'box_lo' in f:
        res['box_lo'], res['box_hi'] = f['box_lo'], f['box_hi']
    if base:
        res['base'] = np.array(base)
    if kappa:
        res['kappa'] = np.array(float(kappa))
    i = 0
    for l in net:
        if isinstance(l, torch.nn.Linear):
            res[f'W{i}'] = l.weight.detach().numpy().astype(float)
            res[f'b{i}'] = l.bias.detach().numpy().astype(float)
            i += 1
    np.savez(os.path.join(RES, f'gain_nn_{out or tag}.npz'), **res)


# ------------------------------------------------------- pair -> slab gains

def _panel_coefs(vals):
    """(NPAN, Q+1) Chebyshev coefficients of the per-sub-panel interpolants."""
    return vals.reshape(NPAN, Q + 1) @ VINV.T


def _pieces(pe, cuts):
    """Integration pieces: every sub-panel cut at the receiver edges `cuts`.
    Returns (lo, hi, panel index, receiver index) arrays; receivers outside
    the sub-panel range are clipped to it."""
    lo, hi, pi, ri = [], [], [], []
    for j in range(NPAN):
        a, b = pe[j], pe[j + 1]
        if b <= a:
            continue
        inner = cuts[(cuts > a) & (cuts < b)]
        pts = np.concatenate([[a], inner, [b]])
        for k in range(pts.size - 1):
            m = 0.5 * (pts[k] + pts[k + 1])
            lo.append(pts[k]); hi.append(pts[k + 1]); pi.append(j)
            ri.append(np.searchsorted(cuts, m) )
    return np.array(lo), np.array(hi), np.array(pi), np.array(ri)


def _eval(coefs, pe, pi, u):
    """Interpolant of panel pi at u (vectorized)."""
    a, b = pe[pi], pe[pi + 1]
    t = (u - 0.5 * (a + b)) / (0.5 * (b - a))
    T = np.polynomial.chebyshev.chebvander(t, Q)
    return np.einsum('nk,nk->n', T, coefs[pi])


def pair_gains(ld0_nodes, lt_nodes, z, omega, X0, s, cuts_phys, tilt=True, Ltot=None):
    """Slab gains (R, 3) of one unit-density pair into the receivers defined by
    the interior physical edges `cuts_phys` (R = len + 1, outer receivers
    open to +-inf), from node values of log d0 and log t in the pair frame."""
    gb, gc = groups_from_coords(z)
    pe = panel_edges(knots(gb, gc))
    cuts = (np.asarray(cuts_phys, float) - X0) / s
    c0 = _panel_coefs(ld0_nodes)
    c1 = _panel_coefs(lt_nodes)
    lo, hi, pi, ri = _pieces(pe, cuts)
    h = 0.5 * (hi - lo)
    u = (0.5 * (hi + lo))[:, None] + h[:, None] * GLX[None, :]
    wq = h[:, None] * GLW[None, :]
    P = np.repeat(pi, GLX.size)
    uu = u.ravel()
    d0 = np.exp(_eval(c0, pe, P, uu))
    tt = np.exp(_eval(c1, pe, P, uu))
    wq = wq.ravel()
    if tilt:
        if Ltot is None:
            Lb, Lc = pair_loss(gb, gc, omega)
            Ltot = Lb + Lc
        al, be = 0.0, 0.0
        for _ in range(30):
            e = d0 * np.exp(al + be * uu) * wq
            m0, m1, m2 = e.sum(), (e * uu).sum(), (e * uu * uu).sum()
            F = np.array([m0 - Ltot[0], m1 - Ltot[1]])
            J = np.array([[m0, m1], [m1, m2]])
            step = np.linalg.solve(J, F)
            al -= step[0]; be -= step[1]
            if np.abs(step).max() < 1e-14:
                break
        d0 = d0 * np.exp(al + be * uu)
        e = d0 * wq
        ga = (Ltot[2] - (e * uu * uu).sum()) / (e * tt).sum()
        tt = tt * ga
    R = cuts.size + 1
    rr = np.repeat(ri, GLX.size)
    out = np.zeros((R, 3))
    e = d0 * wq
    for col, f in enumerate((e, e * uu, e * (uu * uu + tt))):
        out[:, col] = np.bincount(rr, weights=f, minlength=R)
    # back to the physical frame: d0 dx -> s^(2p) d0' du, x = X0 + s u
    p = 1.0 - omega
    sc = s ** (2 * p)
    m0, m1, m2 = out[:, 0].copy(), out[:, 1].copy(), out[:, 2].copy()
    out[:, 0] = sc * m0
    out[:, 1] = sc * (X0 * m0 + s * m1)
    out[:, 2] = sc * (X0 * X0 * m0 + 2 * X0 * s * m1 + s * s * m2)
    return out


OOD_COUNT = {'pairs': 0, 'ood': 0}


def in_domain(Z, OM, margin=0.02, tol=1e-9, box=None):
    """Rows whose coordinates (sqrt D) and omega lie inside the training box,
    widened by `margin` of each coordinate's range: open outer slabs sit at
    alpha ~ -12 (their window cut), a hair past the ya limit, where the
    network is still accurate."""
    Z = np.atleast_2d(Z)
    u = np.array(Z, dtype=float, copy=True)
    u[:, 0] = np.sqrt(np.maximum(u[:, 0], 0.0))
    lo, hi = box if box is not None else (BOX_LO, BOX_HI)
    pad = margin * (hi - lo)
    om = np.atleast_1d(OM)
    return (((u >= lo - pad) & (u <= hi + pad)).all(1) & (om >= OMEGA_RANGE[0] - tol) & (om <= OMEGA_RANGE[1] + tol))


def model_nodes(net, Z, OM, fallback=True):
    """(N, 2*NN_) predicted node values: log d0 (baseline added back) and log t.
    fallback: pairs outside the training box get exact labels instead (the
    network extrapolates garbage there; a relaxing slab whose mean drifts far
    outside its box does leave the box)."""
    box = getattr(net, 'box', None)
    Y = net(in_norm(Z, OM, features=True, box=box))
    out = np.empty_like(Y)
    ood = ~in_domain(Z, OM, box=box) if fallback else np.zeros(len(Z), bool)
    OOD_COUNT['pairs'] += len(Z); OOD_COUNT['ood'] += int(ood.sum())
    if ood.any():
        out[ood] = exact_nodes(np.atleast_2d(Z)[ood], np.atleast_1d(OM)[ood])
    for k, (z, om) in enumerate(zip(Z, OM)):
        if ood[k]:
            continue
        gb, gc = groups_from_coords(z)
        x = node_x(panel_edges(knots(gb, gc)))
        Lb, Lc = pair_loss(gb, gc, om)
        out[k, :NN_] = Y[k, :NN_] + baseline(Lb + Lc, x)
        out[k, NN_:] = Y[k, NN_:]
    return out


def exact_nodes(Z, OM):
    out = np.empty((len(Z), 2 * NN_))
    for k, (z, om) in enumerate(zip(Z, OM)):
        ld0, lt, Lb, Lc = label(z, om)
        top = np.nanmax(ld0)
        ld0 = np.where(np.isfinite(ld0) & (ld0 > top - CLIP), ld0, top - CLIP)
        gb, gc = groups_from_coords(z)
        x = node_x(panel_edges(knots(gb, gc)))
        ok = np.isfinite(lt)
        out[k, :NN_] = ld0
        out[k, NN_:] = np.where(ok, lt, np.interp(x, x[ok], lt[ok]))
    return out


# ------------------------------------------------------------- cell rates

def cell_rates(groups, n, omega, nodes_fn, tilt=True):
    """Per-slab net rates (S, 3) and exact losses (S, 3) of a cell of slab
    groups with densities n. Receivers: the groups' boxes, outermost open.
    nodes_fn(Z, OM) -> node values for the cell's pairs (model or exact)."""
    S = len(groups)
    cuts = np.array([g.b for g in groups[:-1]])
    pb, pc = np.triu_indices(S)
    a = np.array([g.a for g in groups]); b = np.array([g.b for g in groups])
    m = np.array([g.m for g in groups]); T = np.array([g.T for g in groups])
    Lb, Lc = batch_loss(a, b, m, T, pb, pc, omega)
    loss = np.zeros((S, 3)); gain = np.zeros((S, 3))
    Z, X0s, ss = [], [], []
    for k in range(pb.size):
        z, X0, s, _ = coords_from_groups(groups[pb[k]], groups[pc[k]])
        Z.append(z); X0s.append(X0); ss.append(s)
    Z = np.array(Z)
    nodes = nodes_fn(Z, np.full(len(Z), omega))
    for k in range(pb.size):
        w = n[pb[k]] * n[pc[k]] * (0.5 if pb[k] == pc[k] else 1.0)
        loss[pb[k]] += w * Lb[k]; loss[pc[k]] += w * Lc[k]
        gain += w * pair_gains(nodes[k, :NN_], nodes[k, NN_:], Z[k], omega, X0s[k], ss[k], cuts, tilt=tilt)
    return gain - loss, loss


def own_scale(L):
    return np.stack([L[:, 0], np.sqrt(np.abs(L[:, 0] * L[:, 2])), L[:, 2]], 1)


def score(tag, n_cells=60, omega=0.7, seed=5):
    """Held-out cells (slab_train_w1_bench) at a fixed omega: per-slab net-rate
    error of the network vs the exact density labels run through the same
    pipeline, relative to each slab's own loss."""
    net = GainNet(os.path.join(RES, f'gain_nn_{tag}.npz'))
    with np.load(os.path.join(RES, 'slab_train_w1_bench.npz')) as f:
        D = {k: f[k] for k in f.files}
    g0 = D['cell_g0']
    rng = np.random.default_rng(seed)
    cells = rng.choice(g0.size - 1, n_cells, replace=False)
    rows = []
    for ci in cells:
        gs = range(g0[ci], g0[ci + 1])
        groups = [SlabGroup(D['grp_a'][g], D['grp_b'][g], D['grp_m'][g], D['grp_T'][g]) for g in gs]
        n = D['grp_n'][g0[ci]:g0[ci + 1]]
        R_nn, L = cell_rates(groups, n, omega, lambda Z, OM: model_nodes(net, Z, OM))
        R_ex, _ = cell_rates(groups, n, omega, exact_nodes)
        R_nt, _ = cell_rates(groups, n, omega, lambda Z, OM: model_nodes(net, Z, OM), tilt=False)
        own = own_scale(L)
        # fair scale: the larger of the slab's own loss and its own (exact) gain;
        # a light slab being filled (gain >> loss) is not judged by its tiny loss
        own_gl = own_scale(np.maximum(L, R_ex + L))
        for k in range(len(groups)):
            rows.append((D['cell_src'][ci], n[k], *(np.abs(R_nn[k] - R_ex[k]) / own[k]),
                         np.max(np.abs(R_nt[k] - R_ex[k]) / own[k]), np.max(np.abs(R_ex[k]) / own[k]),
                         np.abs(R_nn.sum(0)).max() / np.abs(L.sum(0)).max(),
                         np.max(np.abs(R_nn[k] - R_ex[k]) / own_gl[k])))
    r = np.array(rows)
    e = r[:, 2:5].max(1)
    egl = r[:, 8]
    light = r[:, 1] < 1e-3
    summ = {'tag': tag, 'omega': omega, 'n_cells': n_cells, 'n_slabs': len(r),
            'own_err_median': float(np.median(e)), 'own_err_p90': float(np.quantile(e, .9)),
            'own_err_p99': float(np.quantile(e, .99)), 'own_err_max': float(e.max()),
            'light_n': int(light.sum()), 'light_max': float(e[light].max()) if light.any() else None,
            'untilted_max': float(r[:, 5].max()), 'exact_rate_over_own_median': float(np.median(r[:, 6])),
            'conservation_max': float(r[:, 7].max()),
            'gainloss_err_median': float(np.median(egl)), 'gainloss_err_p90': float(np.quantile(egl, .9)),
            'gainloss_err_p99': float(np.quantile(egl, .99)), 'gainloss_err_max': float(egl.max()),
            'gainloss_light_max': float(egl[light].max()) if light.any() else None}
    print(json.dumps(summ, indent=1))
    return summ


def equilibrium(tag, omega=0.7, t_end=6.0, dt_nu=0.05, parts=None, out=None):
    """The test the cumulative TT failed: a Maxwellian split into vx slabs
    (every exact rate is 0). static: per-slab |rate| / own loss for the network
    and for exact node values through the same pipeline (representation floor).
    rollout: forward Euler in slab moments with network rates, each slab refit
    to a truncated normal every step; reports the fixed point's tau_xx/p and
    q, max slab-moment drift, and whether any slab went unrealizable."""
    from .slab_tt_equilibrium import PARTITIONS, maxwellian_slabs, refit, slab_moments, stress_heat
    net = GainNet(os.path.join(RES, f'gain_nn_{tag}.npz'))
    nn_nodes = lambda Z, OM: model_nodes(net, Z, OM)
    res = {}
    for name in (parts or PARTITIONS):
        edges = PARTITIONS[name]
        groups, n = maxwellian_slabs(edges)
        R_nn, L = cell_rates(groups, n, omega, nn_nodes)
        R_ex, _ = cell_rates(groups, n, omega, exact_nodes)
        own = own_scale(L)
        st = {'nn_own_max': float((np.abs(R_nn) / own).max()), 'repr_own_max': float((np.abs(R_ex) / own).max()),
              'lightest': float(n.min())}
        # rollout
        mom = np.array([[nk, nk * slab_moments(g)[0], nk * slab_moments(g)[1]] for g, nk in zip(groups, n)])
        mom0 = mom.copy()
        nu = L[:, 0].sum() / n.sum()
        dt = dt_nu / nu
        steps = int(np.ceil(t_end / dt_nu))
        hist = []
        failed = None
        t0 = time.perf_counter()
        for k in range(steps + 1):
            if k % max(1, steps // 12) == 0 or k == steps:
                tau, q = stress_heat(groups, n)
                drift = np.abs(mom - mom0) / np.maximum(np.abs(mom0), mom0[:, :1])
                hist.append({'t_nu': round(k * dt_nu, 3), 'tau_xx_p': tau, 'q': q, 'max_drift': float(drift.max()),
                             'cons': float(np.abs(mom.sum(0) - mom0.sum(0)).max())})
            if k == steps:
                break
            R, _ = cell_rates(groups, n, omega, nn_nodes)
            mom = mom + dt * R
            n = mom[:, 0]
            try:
                groups = [SlabGroup(g.a, g.b, *refit(g.a, g.b, mom[i, 1] / n[i], mom[i, 2] / n[i], (g.m, g.T)))
                          for i, g in enumerate(groups)]
            except RuntimeError as err:
                failed = {'t_nu': (k + 1) * dt_nu, 'err': str(err)}
                break
        st['rollout'] = hist
        st['failed'] = failed
        st['rollout_seconds'] = time.perf_counter() - t0
        res[name] = st
        last = hist[-1]
        print(f"{name:10s} static: nn own-loss max {st['nn_own_max']:.1e} (repr floor {st['repr_own_max']:.1e}, lightest slab {st['lightest']:.1e}) | "
              f"rollout to t*nu={last['t_nu']}: tau_xx/p {last['tau_xx_p']:+.1e} q {last['q']:+.1e} max drift {last['max_drift']:.1e} "
              f"cons {last['cons']:.0e}{' FAILED ' + str(failed) if failed else ''} ({st['rollout_seconds']:.0f} s)", flush=True)
    if out:
        with open(out, 'w') as f:
            json.dump(res, f, indent=1)
    return res


def _mix_slabs(edges, comps, v_out=40.0):
    """Slab cell of a sum of isotropic Maxwellians comps = [(rho, u, T), ...] on
    interior edges: each slab refit to the mixture's slab moments."""
    from .slab_tt_equilibrium import slab_moments, refit
    from scipy import special
    e = np.concatenate([[min(c[1] for c in comps) - v_out], edges, [max(c[1] for c in comps) + v_out]])
    groups, n = [], []
    for a, b in zip(e[:-1], e[1:]):
        nk = m1 = m2 = 0.0
        best = (-1.0, None)
        for rho, u, T in comps:
            w = rho * (special.ndtr((b - u) / np.sqrt(T)) - special.ndtr((a - u) / np.sqrt(T)))
            if w < 1e-300:
                continue
            g = SlabGroup(a, b, u, T)
            x1, x2 = slab_moments(g)
            nk += w; m1 += w * x1; m2 += w * x2
            if w > best[0]:
                best = (w, (u, T))
        guess = best[1]
        mm, TT = refit(a, b, m1 / nk, m2 / nk, guess)
        groups.append(SlabGroup(a, b, mm, TT)); n.append(nk)
    return groups, np.array(n)


def _vx_kurtosis(groups, n):
    """<c_x^4> / <c_x^2>^2 of the slab mixture (3 at equilibrium)."""
    from .slab_tt_equilibrium import slab_moments
    N = n.sum(); u = sum(nk * slab_moments(g)[0] for g, nk in zip(groups, n)) / N
    m2 = m4 = 0.0
    for g, nk in zip(groups, n):
        lo, hi = g.window()
        x, w = np.polynomial.legendre.leggauss(200)
        v = 0.5 * (hi - lo) * x + 0.5 * (hi + lo)
        pw = 0.5 * (hi - lo) * w * g.pdf(v); pw /= pw.sum()
        c = v - u
        m2 += nk * np.sum(pw * c ** 2); m4 += nk * np.sum(pw * c ** 4)
    return (m4 / N) / (m2 / N) ** 2


def _relax_run(groups, n, omega, nodes_fn, t_end, dt_nu, n_out=24):
    from .slab_tt_equilibrium import slab_moments, refit, stress_heat
    mom = np.array([[nk, nk * slab_moments(g)[0], nk * slab_moments(g)[1]] for g, nk in zip(groups, n)])
    _, L = cell_rates(groups, n, omega, nodes_fn)
    nu = L[:, 0].sum() / n.sum()
    dt = dt_nu / nu
    steps = int(np.ceil(t_end / dt_nu))
    hist = []
    for k in range(steps + 1):
        if k % max(1, steps // n_out) == 0 or k == steps:
            tau, q = stress_heat(groups, n)
            hist.append([k * dt_nu, tau, q, _vx_kurtosis(groups, n), *n])
        if k == steps:
            break
        R, _ = cell_rates(groups, n, omega, nodes_fn)
        mom = mom + dt * R
        n = mom[:, 0]
        groups = [SlabGroup(g.a, g.b, *refit(g.a, g.b, mom[i, 1] / n[i], mom[i, 2] / n[i], (g.m, g.T)))
                  for i, g in enumerate(groups)]
    return np.array(hist)


def _relax_job(tag, case, groups, n, omega, which, t_end, dt_nu):
    if which == 'nn':
        net = GainNet(os.path.join(RES, f'gain_nn_{tag}.npz'))
        fn = lambda Z, OM: model_nodes(net, Z, OM)
    else:
        fn = exact_nodes
    t0 = time.perf_counter()
    OOD_COUNT['pairs'] = OOD_COUNT['ood'] = 0
    try:
        h = _relax_run(groups, n, omega, fn, t_end, dt_nu)
        err = None
    except RuntimeError as e:
        h, err = None, str(e)
    if which == 'nn':
        err = (err, OOD_COUNT['ood'] / max(OOD_COUNT['pairs'], 1))
    return case, omega, which, h, err, time.perf_counter() - t0


def relax(tag, omegas=(0.7, 1.0), t_end=4.0, dt_nu=0.05, n_shock=4, n_mix=2, n_jobs=64):
    """End-to-end 0-D test: relax strongly non-equilibrium slab cells with the
    network rates and with exact node values through the same pipeline
    (forward Euler in slab moments, refit each step); compare tau_xx/p, q,
    vx kurtosis and slab densities along the trajectory. Cells: the most
    anisotropic held-out bench cells (shock and mixture sources) and two
    constructed bimodal states."""
    from joblib import Parallel, delayed
    from .slab_tt_equilibrium import stress_heat
    D = np.load(os.path.join(RES, 'slab_train_w1_bench.npz')); D = {k: D[k] for k in D.files}
    g0 = D['cell_g0']
    cells = {}
    aniso = []
    for ci in range(g0.size - 1):
        gs = [SlabGroup(D['grp_a'][g], D['grp_b'][g], D['grp_m'][g], D['grp_T'][g]) for g in range(g0[ci], g0[ci + 1])]
        nn_ = D['grp_n'][g0[ci]:g0[ci + 1]].copy()
        aniso.append((abs(stress_heat(gs, nn_)[0]), ci, gs, nn_))
    for src, k in ((0, n_shock), (1, n_mix)):
        sel = sorted([a for a in aniso if D['cell_src'][a[1]] == src], key=lambda a: -a[0])[:k]
        for a in sel:
            cells[f"{'shock' if src == 0 else 'mix'}{a[1]}"] = (a[2], a[3])
    cells['beams12'] = _mix_slabs(np.linspace(-3, 3, 11), [(0.5, -1.5, 0.3), (0.5, 1.5, 0.3)])
    cells['ms7'] = _mix_slabs(np.linspace(-2.5, 3.5, 6), [(0.5, 2.0, 0.25), (0.5, 0.0, 1.0)])
    for c, (gs, nn_) in cells.items():
        tq = stress_heat(gs, nn_)
        print(f'{c:10s} G={len(gs):2d}  tau_xx/p {tq[0]:+.3f}  q {tq[1]:+.3f}  K {_vx_kurtosis(gs, nn_):.2f}  min n {nn_.min() / nn_.sum():.1e}', flush=True)
    jobs = [(c, om, w) for c in cells for om in omegas for w in ('nn', 'exact')]
    out = Parallel(n_jobs=min(n_jobs, len(jobs)))(delayed(_relax_job)(tag, c, *cells[c], om, w, t_end, dt_nu) for c, om, w in jobs)
    R = {(c, om, w): (h, err, sec) for c, om, w, h, err, sec in out}
    save = {}
    print(f"\n{'case':10s} {'omega':>5s} | {'max|dtau|/|tau0|':>16s} {'max|dq|/max(|q0|,1e-3)':>12s} {'max|dK|/|K0-3|':>14s} {'max slab dn/n':>13s} | tau(t_end) nn / exact | sec nn/exact")
    for c in cells:
        for om in omegas:
            hn, (en, ood), sn = R[(c, om, 'nn')]; he, ee, se = R[(c, om, 'exact')]
            if hn is None or he is None:
                print(f'{c:10s} {om:5.2f} | FAILED nn: {str(en)[:50]} exact: {str(ee)[:50]} (OOD pairs {ood:.1%})'); continue
            save[f'{c}_w{om}_nn'] = hn; save[f'{c}_w{om}_exact'] = he
            tau0, q0, K0 = he[0, 1], he[0, 2], he[0, 3]
            dt_ = np.abs(hn[:, 1] - he[:, 1]).max() / abs(tau0)
            dq = np.abs(hn[:, 2] - he[:, 2]).max() / max(abs(q0), 1e-3)
            dK = np.abs(hn[:, 3] - he[:, 3]).max() / abs(K0 - 3)
            dn = (np.abs(hn[:, 4:] - he[:, 4:]) / np.maximum(he[:, 4:], 1e-300)).max()
            print(f'{c:10s} {om:5.2f} | {dt_:16.1e} {dq:12.1e} {dK:14.1e} {dn:13.1e} | {hn[-1, 1]:+.1e} / {he[-1, 1]:+.1e} | {sn:.0f}/{se:.0f}  OOD pairs {ood:.1%}')
    np.savez(os.path.join(RES, f'gain_nn_{tag}_relax.npz'), **save)
    return R


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['data', 'train', 'score', 'equilibrium', 'hard', 'relax'])
    ap.add_argument('--tag', default='g1')
    ap.add_argument('--n-real', type=int, default=60000)
    ap.add_argument('--n-box', type=int, default=40000)
    ap.add_argument('--epochs', type=int, default=400)
    ap.add_argument('--width', type=int, default=384)
    ap.add_argument('--depth', type=int, default=5)
    ap.add_argument('--batch', type=int, default=512)
    ap.add_argument('--lr', type=float, default=2e-3)
    ap.add_argument('--data', default=None, help='data tag if different from --tag')
    ap.add_argument('--tail-rel', type=float, default=None)
    ap.add_argument('--huber', type=float, default=None)
    ap.add_argument('--kappa', type=float, default=None)
    ap.add_argument('--base', default=None, help='train on the residual of this model (multi-stage)')
    ap.add_argument('--omega', type=float, default=0.7)
    ap.add_argument('--n-cells', type=int, default=60)
    a = ap.parse_args(argv)
    if a.cmd == 'data':
        make_data(a.tag)
    elif a.cmd == 'relax':
        relax(a.tag)
    elif a.cmd == 'hard':
        make_hard_data(a.tag, a.base, a.data)
    elif a.cmd == 'train':
        train(a.tag, width=a.width, depth=a.depth, epochs=a.epochs, batch=a.batch, lr=a.lr, data=a.data, base=a.base,
              tail_rel=a.tail_rel, huber=a.huber, kappa=a.kappa)
    elif a.cmd == 'score':
        score(a.tag, n_cells=a.n_cells, omega=a.omega)
    else:
        equilibrium(a.tag, omega=a.omega, out=os.path.join(RES, f'gain_nn_{a.tag}_equilibrium_w{a.omega}.json'))


if __name__ == '__main__':
    main()
