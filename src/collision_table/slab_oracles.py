"""Independent checks on slab_labels.pair_labels.

Each oracle computes the same label C_phi(x) by different mathematics:

* mc_pair_labels  - brute-force Monte Carlo of the definition: sample v, w and
  the scattering direction explicitly, exactly as collide() does. Any omega.
  Statistical error only.
* bobylev_pair_labels - omega = 1 (Maxwell molecules) only. The gain comes
  from Bobylev's Fourier identity
      E[exp(i xi.v')] = E_sigma[ fhat_b(xi+) fhat_c(xi-) ],
      xi+- = (xi +- |xi| sigma) / 2,
  with analytic transforms of the truncated Maxwellians (Faddeeva function),
  inverted to a cumulative by the Gil-Pelaez formula. The loss is closed form
  (truncated-normal partial moments). Shares nothing with the quadrature but
  the definition.
"""
import numpy as np
from scipy import special, stats

SQ2 = np.sqrt(2.0)


# ------------------------------------------------------------- Monte Carlo

def _sample_vx(g, n, rng):
    return stats.truncnorm.rvs(g.alpha, g.beta, loc=g.m, scale=g.s, size=n, random_state=rng)


def mc_pair_labels(gb, gc, omega, xq, n_samples=10**7, batch=10**6, seed=0):
    """Monte Carlo estimate of pair_labels(...)['gain'/'loss'/'net'] and its
    standard error (keys '*_se'), from n_samples collisions."""
    rng = np.random.default_rng(seed)
    xq = np.asarray(xq, dtype=float)
    nb = max(n_samples // batch, 2)
    acc = {k: np.zeros((nb, 3, xq.size)) for k in ('gain', 'loss')}

    def cum(vx, phis, w):
        idx = np.searchsorted(xq, vx, side='left')      # 1{vx <= x_j} for j >= idx
        out = np.empty((3, xq.size))
        for j, ph in enumerate(phis):
            h = np.bincount(idx, weights=w * ph, minlength=xq.size + 1)[:xq.size]
            out[j] = np.cumsum(h)
        return out

    for ib in range(nb):
        v = np.empty((batch, 3))
        u = np.empty((batch, 3))
        v[:, 0] = _sample_vx(gb, batch, rng)
        u[:, 0] = _sample_vx(gc, batch, rng)
        v[:, 1:] = rng.normal(0.0, gb.s, (batch, 2))
        u[:, 1:] = rng.normal(0.0, gc.s, (batch, 2))
        V = 0.5 * (v + u)
        gv = np.linalg.norm(v - u, axis=1)
        mu = rng.uniform(-1, 1, batch)
        ph = rng.uniform(0, 2 * np.pi, batch)
        st = np.sqrt(1 - mu * mu)
        sig = np.stack([mu, st * np.cos(ph), st * np.sin(ph)], axis=1)
        vp = V + 0.5 * gv[:, None] * sig
        up = V - 0.5 * gv[:, None] * sig
        w = gv ** (2 - 2 * omega) / batch
        e = lambda a: (np.ones(batch), a[:, 0], np.einsum('ij,ij->i', a, a))
        acc['gain'][ib] = cum(vp[:, 0], e(vp), w) + cum(up[:, 0], e(up), w)
        acc['loss'][ib] = cum(v[:, 0], e(v), w) + cum(u[:, 0], e(u), w)
    out = {}
    net = acc['gain'] - acc['loss']
    for k, a in (('gain', acc['gain']), ('loss', acc['loss']), ('net', net)):
        out[k] = a.mean(axis=0)
        out[k + '_se'] = a.std(axis=0, ddof=1) / np.sqrt(nb)
    return out


# ------------------------------------------------- Bobylev (omega = 1) oracle

def _chf(g, t):
    """Characteristic function of a slab group's vx and its first two moments:
    h(t) = E[e^{itv}], J1 = E[v e^{itv}], J2 = E[v^2 e^{itv}], v ~ N_trunc."""
    t = np.asarray(t, dtype=float)
    al, be, s, m, T = g.alpha, g.beta, g.s, g.m, g.T
    tau = s * t
    if al > 0:      # box above the mean: factor out exp(-al^2/2)
        num = (np.exp(1j * al * tau) * special.wofz((tau + 1j * al) / SQ2)
               - np.exp(-(be * be - al * al) / 2 + 1j * be * tau) * special.wofz((tau + 1j * be) / SQ2))
        Z = special.erfcx(al / SQ2) - np.exp(-(be * be - al * al) / 2) * special.erfcx(be / SQ2)
    elif be < 0:    # box below the mean: factor out exp(-be^2/2)
        num = (np.exp(1j * be * tau) * special.wofz((-tau - 1j * be) / SQ2)
               - np.exp(-(al * al - be * be) / 2 + 1j * al * tau) * special.wofz((-tau - 1j * al) / SQ2))
        Z = special.erfcx(-be / SQ2) - np.exp(-(al * al - be * be) / 2) * special.erfcx(-al / SQ2)
    else:           # mean inside the box
        Eb = np.exp(-tau * tau / 2) - 0.5 * np.exp(-be * be / 2 + 1j * be * tau) * special.wofz((tau + 1j * be) / SQ2)
        Ea = 0.5 * np.exp(-al * al / 2 + 1j * al * tau) * special.wofz((-tau - 1j * al) / SQ2)
        num = Eb - Ea
        Z = special.ndtr(be) - special.ndtr(al)
    h = np.exp(1j * t * m) * num / Z
    pa, pb = g.pdf(g.a), g.pdf(g.b)
    ea, eb = np.exp(1j * t * g.a), np.exp(1j * t * g.b)
    J1 = m * h + 1j * T * t * h - T * (pb * eb - pa * ea)
    J2 = m * J1 + T * h + 1j * T * t * J1 - T * (g.b * pb * eb - g.a * pa * ea)
    return h, J1, J2


def _transforms(gb, gc, k, n_mu):
    """Fourier transforms in k of the post-collision vx' law of ONE particle,
    weighted by phi = 1, vx', |v'|^2. Shape (3, k.size)."""
    mu, wm = np.polynomial.legendre.leggauss(n_mu)
    wm = 0.5 * wm                                # uniform sigma: d(sigma)/4pi -> dmu/2
    K = k[:, None]
    a1, a2 = 0.5 * (1 + mu), 0.5 * (1 - mu)
    S = gb.T + gc.T
    c = S * (1 - mu * mu) / 4
    hb, J1b, J2b = _chf(gb, K * a1)
    hc, J1c, J2c = _chf(gc, K * a2)
    G = np.exp(-c * K * K / 2)
    F1, F1p, F1pp = hb, 1j * a1 * J1b, -a1 * a1 * J2b
    F2, F2p, F2pp = hc, 1j * a2 * J1c, -a2 * a2 * J2c
    Gp, Gpp = -c * K * G, (c * c * K * K - c) * G
    psi = (F1 * F2 * G) @ wm
    dpsi = (F1p * F2 * G + F1 * F2p * G + F1 * F2 * Gp) @ wm
    d2psi = (F1pp * F2 * G + F1 * F2pp * G + F1 * F2 * Gpp
             + 2 * (F1p * F2p * G + F1p * F2 * Gp + F1 * F2p * Gp)) @ wm
    # Transverse Laplacian at xi = (k, eps, 0), eps -> 0. With q = eps^2:
    #   |xi| = k + q/(2k), so the vx arguments shift by +-q mu/(4k);
    #   the Gaussian factors give exp(-S k^2 (1-mu^2)/8 - S q (2-mu^2)/8)
    #   times, after the azimuthal average, I0((Tb-Tc) eps r / 4)
    #   = 1 + (Tb-Tc)^2 q k^2 (1-mu^2)/64 + O(q^2).
    # Psi is radial in eps, so Lap_perp Psi = 4 dPsi/dq at q = 0.
    dq = ((mu / (4 * K)) * (1j * J1b * hc - hb * 1j * J1c) * G
          + (-S * (2 - mu * mu) / 8 + (gb.T - gc.T) ** 2 * K * K * (1 - mu * mu) / 64) * hb * hc * G) @ wm
    lap = 4 * dq
    return np.stack([psi, -1j * dpsi, -d2psi - lap])


def bobylev_gain(gb, gc, xq, k_max=400.0, panel=0.25, n_gl=12, n_mu=None):
    """Gain part of the omega = 1 label (both particles), by Gil-Pelaez
    inversion of the Bobylev transform. k_max is in units of 1/sqrt(T_min)."""
    xq = np.asarray(xq, dtype=float)
    kmax = k_max / np.sqrt(min(gb.T, gc.T))
    npan = int(np.ceil(kmax / panel))
    gx, gw = np.polynomial.legendre.leggauss(n_gl)
    k = (np.arange(npan)[:, None] + 0.5 * (gx + 1)).ravel() * panel
    wk = np.tile(0.5 * gw * panel, npan)
    span = max(gb.b, gc.b) - min(gb.a, gc.a) + 10 * np.sqrt(max(gb.T, gc.T))
    if n_mu is None:
        n_mu = int(max(64, 1.2 * kmax * span / 2))
    out = np.zeros((3, xq.size))
    chunk = max(1, 2_000_000 // n_mu)
    for i0 in range(0, k.size, chunk):
        kk, ww = k[i0:i0 + chunk], wk[i0:i0 + chunk]
        Fk = _transforms(gb, gc, kk, n_mu)                  # (3, nk)
        ph = np.exp(-1j * np.outer(kk, xq))                 # (nk, nx)
        out += np.imag(Fk[:, :, None] * ph[None]).transpose(0, 2, 1) @ (ww / kk)
    mb1, mb2 = gb.vx_moments()
    mc1, mc2 = gc.vx_moments()
    tot = np.array([1.0, 0.5 * (mb1 + mc1), 0.5 * (mb2 + 2 * gb.T + mc2 + 2 * gc.T)])
    one = tot[:, None] / 2 - out / np.pi
    return 2 * one                                          # v' and w' share one law


def analytic_loss_w1(gb, gc, xq):
    """Loss part of the omega = 1 label: sum over both particles of
    E[phi(v) 1{vx <= x}], closed form."""
    xq = np.asarray(xq, dtype=float)
    out = np.zeros((3, xq.size))
    for g in (gb, gc):
        y = np.clip(xq, g.a, g.b)
        ly = (np.where(y > g.a, special.ndtr((y - g.m) / g.s), special.ndtr(g.alpha)))
        M0 = (ly - special.ndtr(g.alpha)) / np.exp(g.log_Z())
        if g.alpha > 0:     # precision in the far upper tail
            M0 = (special.ndtr(-g.alpha) - special.ndtr(-(y - g.m) / g.s)) / np.exp(g.log_Z())
        py, pa = g.pdf(y), g.pdf(g.a)
        M1 = g.m * M0 - g.T * (py - pa)
        M2 = g.m * M1 + g.T * M0 - g.T * (y * py - g.a * pa)
        out += np.stack([M0, M1, M2 + 2 * g.T * M0])
    return out


def bobylev_pair_labels(gb, gc, xq, **kw):
    gain = bobylev_gain(gb, gc, xq, **kw)
    loss = analytic_loss_w1(gb, gc, xq)
    return {'gain': gain, 'loss': loss, 'net': gain - loss}
