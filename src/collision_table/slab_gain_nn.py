"""The slab pair GAIN as a function a network can learn: pair coordinates, nodes,
exact labels, and the trained network (GainNet). Loss is exact (slab_labels).
Training: slab_delta. Solver: slab_fast.

What is learned
---------------
After the closed-form sphere average, the gain of a unit-density pair (b, c)
is two POSITIVE functions of the post-collision vx' = x (both particles):

    d0(x) = vx' density,   t(x) = E[|v'_perp|^2 | vx' = x],
    gain density of phi = (1, vx, |v|^2) = (1, x, x^2 + t(x)) * d0(x).

The network outputs log d0 (minus a Gaussian baseline) and log t at fixed
nodes of the PAIR FRAME (shift X0 = mean of the two in-box
means, scale s = sqrt(Tb + Tc); 6 coordinates z). The nodes come from the
pair's 4 window edges: 5 intervals (tail, 3 between the sorted edges, tail),
each split into 4 sub-panels graded toward its ends (ratio LEV_R), Q+1
Chebyshev nodes per sub-panel. Between nodes: the degree-Q interpolant per
sub-panel. Log space gives each receiving slab RELATIVE accuracy, however
far into a tail it sits.

Conservation: per pair, d0 is tilted by exp(a + b u) and t scaled by g so
the pair's total gain of (1, vx, |v|^2) equals its exact total loss
(slab_labels.pair_loss). Then every cell conserves exactly.

Labels: slab_labels.pair_gain_density_2d (transverse integral in closed
form; exact relative accuracy in far tails).
"""
import os

import numpy as np

from .slab_labels import SlabGroup, pair_gain_density_2d, pair_loss

# input coordinates of a pair: (name, lo, hi) of the training range
COORDS = [('sqrtD', 0.0, np.sqrt(14.0)),
          ('lrho', -3.6, 3.6),
          ('ya_b', np.arcsinh(-12.0 / 1.5), np.arcsinh(8.5 / 1.5)),
          ('lw_b', -3.8, 3.0),
          ('ya_c', np.arcsinh(-12.0 / 1.5), np.arcsinh(8.5 / 1.5)),
          ('lw_c', -3.8, 3.0)]


BIG = 1e3


def _unit_group(ya, lw, T):
    """SlabGroup with variance T, box (alpha, alpha + w) in sqrt(T) units,
    and m = 0. Returns (group, in-box mean)."""
    al = 1.5 * np.sinh(ya)
    w = np.exp(lw)
    s = np.sqrt(T)
    g = SlabGroup(s * al, s * (al + w), 0.0, T)
    return g, g.vx_moments()[0]


def groups_from_coords(z):
    """Pair-frame groups (b, c) for coordinates z = (D, lrho, ya_b, lw_b, ya_c, lw_c)."""
    D, lrho, ya_b, lw_b, ya_c, lw_c = z
    rho = 1.0 / (1.0 + np.exp(-lrho))
    out = []
    for ya, lw, T, mu_target in ((ya_b, lw_b, rho, -0.5 * D), (ya_c, lw_c, 1.0 - rho, 0.5 * D)):
        g, mu = _unit_group(ya, lw, T)
        sh = mu_target - mu
        out.append(SlabGroup(g.a + sh, g.b + sh, g.m + sh, T))
    return out


def coords_from_groups(gb, gc):
    """(z, X0, s, swapped) for a pair of groups in any frame. swapped means
    the frame's (b, c) are the caller's (c, b)."""
    mub, muc = gb.vx_moments()[0], gc.vx_moments()[0]
    swapped = muc < mub
    if swapped:
        gb, gc, mub, muc = gc, gb, muc, mub
    s = np.sqrt(gb.T + gc.T)
    z = [(muc - mub) / s, np.log(gb.T / gc.T)]
    for g in (gb, gc):
        lo, hi = g.window()
        sq = np.sqrt(g.T)
        al, be = (lo - g.m) / sq, (hi - g.m) / sq
        z += [np.arcsinh(al / 1.5), np.log(max(be - al, 1e-300))]
    return np.array(z), 0.5 * (mub + muc), s, swapped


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
BOX_LO = np.array([c[1] for c in COORDS])     # training box
BOX_HI = np.array([c[2] for c in COORDS])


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


def geometry(z):
    """Pair-frame geometry the node layout is built from: the 4 sorted window
    edges, both means, both sqrt(T) (smooth functions of z; given explicitly so
    the network need not rediscover them)."""
    gb, gc = groups_from_coords(z)
    e = np.sort(np.concatenate([gb.window(), gc.window()]))
    return np.concatenate([e / 10.0, [gb.m / 10.0, gc.m / 10.0, np.sqrt(gb.T), np.sqrt(gc.T)]])


def in_norm(z, omega):
    """Network input: the 6 coordinates (sqrt D) and omega, mapped to ~[-1, 1]
    over the COORDS box, plus the pair-frame geometry."""
    z = np.atleast_2d(z)
    u = np.array(z, dtype=float, copy=True)
    u[:, 0] = np.sqrt(np.maximum(u[:, 0], 0.0))
    lo, hi = BOX_LO, BOX_HI
    u = 2 * (u - lo) / (hi - lo) - 1
    om = 2 * (np.atleast_1d(omega) - OMEGA_RANGE[0]) / (OMEGA_RANGE[1] - OMEGA_RANGE[0]) - 1
    return np.concatenate([u, om[:, None], np.array([geometry(zz) for zz in z])], axis=1)


def _v1_arrays():
    with np.load(os.path.join(RES, 'slab_train_v1.npz')) as f:      # npz access is lazy: load once
        return {k: f[k] for k in f.files}


# ------------------------------------------------------------------- model

class GainNet:
    """Numpy forward pass of the trained MLP (SiLU), plus output scaling. Input:
    in_norm(...) and slab_delta.m_context, 17 columns."""

    def __init__(self, path, dtype=float):
        f = np.load(path)
        self.Ws = [f[f'W{i}'].astype(dtype) for i in range(int(f['n_layers']))]
        self.bs = [f[f'b{i}'].astype(dtype) for i in range(int(f['n_layers']))]
        self.y_mu, self.y_sd = f['y_mu'].astype(dtype), f['y_sd'].astype(dtype)

    def __call__(self, X):
        h = X
        for i, (W, b) in enumerate(zip(self.Ws, self.bs)):
            h = h @ W.T + b
            if i < len(self.Ws) - 1:
                h = h / (1.0 + np.exp(-h))
        return h * self.y_sd + self.y_mu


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


def in_domain(Z, OM, margin=0.02, tol=1e-9):
    """Rows whose coordinates (sqrt D) and omega lie inside the training box,
    widened by `margin` of each coordinate's range: open outer slabs sit at
    alpha ~ -12 (their window cut), a hair past the ya limit, where the
    network is still accurate."""
    Z = np.atleast_2d(Z)
    u = np.array(Z, dtype=float, copy=True)
    u[:, 0] = np.sqrt(np.maximum(u[:, 0], 0.0))
    lo, hi = BOX_LO, BOX_HI
    pad = margin * (hi - lo)
    om = np.atleast_1d(OM)
    return (((u >= lo - pad) & (u <= hi + pad)).all(1) & (om >= OMEGA_RANGE[0] - tol) & (om <= OMEGA_RANGE[1] + tol))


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
