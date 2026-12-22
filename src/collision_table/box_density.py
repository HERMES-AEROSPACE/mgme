"""Building blocks of the 2-D box network (box_delta, trained by box_teacher).

A box group (bounded in vx and vy, vz free) is per unit density a product of two
truncated normals and N(vz; 0, T). The gain density of a pair in the
post-collision plane is modelled as a mixture of R separable terms,

    d(x, y) = sum_r a_r px_r(x) py_r(y),   px_r = exp(theta_x[r] . Lx) / Zx_r,

each 1-D factor the exponential of a piecewise cubic on a fixed layout of 20
panels x 4 Chebyshev nodes built from the pair's box edges. Positive gains and
exact mass hold by construction. The gain in a box is a sum of products of 1-D
interval integrals, taken directly on the interval, so tail boxes keep their
relative accuracy.

Frame: velocities centred on the pair's edges and scaled by sqrt(Tb + Tc).
Torch is imported only by the training functions.
"""
import math
from dataclasses import dataclass

import numpy as np
from scipy import special

Q = 3
TN = np.cos(np.pi * (np.arange(Q + 1) + 0.5) / (Q + 1))[::-1]
LT = 6.0
NPAN = 20
NN = NPAN * (Q + 1)       # 80
NSUB = 4        # sub-cells per panel for binned data
NQ = 8          # Gauss points per sub-cell
TAUS = np.array([1.0, 2.0, 4.0, 8.0])
PIS = np.array([0.4, 0.3, 0.2, 0.1])


# ------------------------------------------------------------------ groups

@dataclass
class BoxGroup:
    """Unit-density box group: truncated normals in vx and vy (common T), N(0, T) in vz."""
    ax: float
    bx: float
    mx: float
    ay: float
    by: float
    my: float
    T: float

    @classmethod
    def from_lam(cls, lam, bounds):
        """From maxent multipliers lam = [lam0, lam1, lam2, lam3, lam4] and a
        box row (ax, bx, ay, by, ...); lam3 (vz) must be 0."""
        if lam[4] >= 0:
            raise ValueError('box group needs lam4 < 0 (vz is unbounded)')
        T = -1.0 / (2.0 * lam[4])
        return cls(bounds[0], bounds[1], lam[1] * T, bounds[2], bounds[3], lam[2] * T, T)

    def moments(self):
        """(1, <vx>, <vy>, <|v|^2>) per unit density."""
        s = math.sqrt(self.T)
        out = [1.0]
        e = 0.0
        for a, b, m in ((self.ax, self.bx, self.mx), (self.ay, self.by, self.my)):
            m1, m2 = _tn_moments(a, b, m, s)
            out.append(m1)
            e += m2
        out.append(e + self.T)
        return np.array(out)


def _tn_moments(a, b, m, s):
    """First and second raw moments of N(m, s^2) truncated to [a, b]."""
    al, be = (a - m) / s, (b - m) / s
    if al > 0:          # stable in the upper tail
        Z = special.ndtr(-al) - special.ndtr(-be)
    else:
        Z = special.ndtr(be) - special.ndtr(al)
    pa = math.exp(-0.5 * al * al) / math.sqrt(2 * math.pi) if np.isfinite(al) else 0.0
    pb = math.exp(-0.5 * be * be) / math.sqrt(2 * math.pi) if np.isfinite(be) else 0.0
    if Z <= 0:
        # deep tail: use the log form
        lZ = _log_diff_ndtr(al, be)
        ra, rb = (math.exp(-0.5 * al * al - lZ) / math.sqrt(2 * math.pi) if np.isfinite(al) else 0.0,
                  math.exp(-0.5 * be * be - lZ) / math.sqrt(2 * math.pi) if np.isfinite(be) else 0.0)
    else:
        ra, rb = pa / Z, pb / Z
    ea = al * ra if np.isfinite(al) else 0.0
    eb = be * rb if np.isfinite(be) else 0.0
    mu = m + s * (ra - rb)
    var = s * s * (1.0 + ea - eb - (ra - rb) ** 2)
    return mu, var + mu * mu


def _log_diff_ndtr(a, b):
    if a > 0:
        a, b = -b, -a
    lb, la = special.log_ndtr(b), special.log_ndtr(a)
    return lb + math.log1p(-math.exp(la - lb))


# ------------------------------------------------------------------ 1-D layout

LEV_R = 0.25


def _lagrange(t):
    """(N, Q+1) cardinal Lagrange values on TN at local t in [-1, 1]."""
    L = np.ones((t.size, Q + 1))
    for j in range(Q + 1):
        for k in range(Q + 1):
            if k != j:
                L[:, j] *= (t - TN[k]) / (TN[j] - TN[k])
    return L


def fixed_layout(e4, LT=LT):
    e = np.sort(np.asarray(e4, float))
    kn = np.concatenate([[e[0] - LT], e, [e[-1] + LT]])
    pe = [kn[0]]
    for a, b in zip(kn[:-1], kn[1:]):
        h = 0.5 * (b - a)
        pe += [a + LEV_R * h, a + h, b - LEV_R * h, b]
    return np.array(pe)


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


def subcell_edges(pe, nsub=None):
    """Layout-aligned bin edges: every panel split into nsub equal cells
    (zero-width panels give nsub zero-width cells)."""
    nsub = nsub or NSUB
    a, b = pe[:-1], pe[1:]
    t = np.arange(nsub) / nsub
    e = (a[:, None] + (b - a)[:, None] * t[None, :]).ravel()
    return np.concatenate([e, pe[-1:]])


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


# ------------------------------------------------------------------ Monte Carlo samples of a group

def _tn_logZ(a, b, m, s):
    al, be = (a - m) / s, (b - m) / s
    if al > 0:
        return float(np.log(special.ndtr(-al) - special.ndtr(-be)))
    return float(np.log(special.ndtr(be) - special.ndtr(al)))


def _sample_tn(rng, a, b, m, s, N):
    lo, hi = special.ndtr((a - m) / s), special.ndtr((b - m) / s)
    if hi - lo > 1e-10:
        u = lo + (hi - lo) * rng.random(N)
        return m + s * special.ndtri(np.clip(u, 1e-300, 1 - 1e-16))
    lo, hi = special.ndtr(-(b - m) / s), special.ndtr(-(a - m) / s)
    return m - s * special.ndtri(lo + (hi - lo) * rng.random(N))


def _log_tn(x, a, b, m, s, lZ):
    return -0.5 * ((x - m) / s) ** 2 - math.log(s * math.sqrt(2 * math.pi)) - lZ


def _sample_group(rng, g, N):
    """Velocities (N, 3) from the heated mixture, and log f - log q_mix."""
    s = math.sqrt(g.T)
    comp = rng.choice(len(TAUS), N, p=PIS)
    v = np.empty((N, 3))
    for k, tau in enumerate(TAUS):
        idx = np.where(comp == k)[0]
        st = s * math.sqrt(tau)
        v[idx, 0] = _sample_tn(rng, g.ax, g.bx, g.mx, st, idx.size)
        v[idx, 1] = _sample_tn(rng, g.ay, g.by, g.my, st, idx.size)
        v[idx, 2] = st * rng.standard_normal(idx.size)
    logq = []
    for tau in TAUS:
        st = s * math.sqrt(tau)
        lq = (_log_tn(v[:, 0], g.ax, g.bx, g.mx, st, _tn_logZ(g.ax, g.bx, g.mx, st))
              + _log_tn(v[:, 1], g.ay, g.by, g.my, st, _tn_logZ(g.ay, g.by, g.my, st))
              - 0.5 * (v[:, 2] / st) ** 2 - math.log(st * math.sqrt(2 * math.pi)))
        logq.append(lq)
    logq = special.logsumexp(np.array(logq) + np.log(PIS)[:, None], axis=0)
    lf = (_log_tn(v[:, 0], g.ax, g.bx, g.mx, s, _tn_logZ(g.ax, g.bx, g.mx, s))
          + _log_tn(v[:, 1], g.ay, g.by, g.my, s, _tn_logZ(g.ay, g.by, g.my, s))
          - 0.5 * (v[:, 2] / s) ** 2 - math.log(s * math.sqrt(2 * math.pi)))
    return v, lf - logq


# ------------------------------------------------------------------ network and likelihood (torch)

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
    return torch.tensor(_lagrange(t), dtype=dtype), torch.tensor(w, dtype=dtype)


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


def base_widths(R):
    """Per-term Gaussian widths of the base factors (S = 1 frame); distinct
    widths break the symmetry between terms."""
    return np.geomspace(0.3, 1.5, R)


def _nodes(pe):
    torch = _torch()
    tn = torch.tensor(TN.copy(), dtype=pe.dtype)
    mid = 0.5 * (pe[:, 1:] + pe[:, :-1]); half = 0.5 * (pe[:, 1:] - pe[:, :-1])
    return (mid[:, :, None] + half[:, :, None] * tn).reshape(pe.shape[0], NN)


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


def make_net(R=8, width=1024, depth=4, nin=13, head_scale=0.01):
    torch = _torch()
    nn = torch.nn
    layers, d = [], nin
    for _ in range(depth):
        layers += [nn.Linear(d, width), nn.SiLU()]
        d = width
    head = nn.Linear(d, R * (1 + 2 * NN))
    with torch.no_grad():
        head.weight.mul_(head_scale); head.bias.zero_()
    return nn.Sequential(*layers, head)


def params_of(net, X, pex, pey, xmu, xsd, R):
    """Network -> (log a (B, R), theta_x (B, R, 80), theta_y (B, R, 80))."""
    torch = _torch()
    Z = net(((X - xmu) / xsd).float()).double()
    B = Z.shape[0]
    la = Z[:, :R]
    tx = Z[:, R:R + R * NN].reshape(B, R, NN)
    ty = Z[:, R + R * NN:].reshape(B, R, NN)
    s = torch.tensor(base_widths(R), dtype=torch.float64)
    xn, yn = _nodes(pex), _nodes(pey)
    tx = tx - 0.5 * xn[:, None, :] ** 2 / s[None, :, None] ** 2
    ty = ty - 0.5 * yn[:, None, :] ** 2 / s[None, :, None] ** 2
    return la, tx, ty
