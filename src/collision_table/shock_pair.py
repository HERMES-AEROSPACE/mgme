"""Pair-quadratic collision surrogate for the 1-D shock on ONE fixed partition.

Setting: vx slabs (split_axes=[0]) with one y/z extent, so every group has
uy = uz = 0 and its state is (n, ux, e/n). collide() is bilinear in the group
weights, so the per-cell rate splits exactly into pair terms

    C_a = sum_{b <= c} n_b n_c * P_a^{bc}(s_b, s_c),     s = (ux, e/n),

where P^{bc} is the rate between UNIT-density groups b and c (b = c: one
group). Each pair term is a smooth function of 4 shape variables (2 for a
self pair); we fit it by least squares on a polynomial basis. Linear LSQ of
conserving targets conserves, and a per-pair projection removes round-off.

The oracle is pair_oracle.collide_pair (a copy of collide()'s scattering) fed
with the shock's own sample grids (maxent_batch + shock_helper), the shock's
omega / alpha / sigma_coeff_hat and velocity-domain clamp, so its expectation
is exactly what collide() computes in the shock step.

Groups whose fit is not ok (gated or failed) have no samples in collide(), so
pairs involving them contribute nothing; the surrogate does the same.
"""
import math

import numpy as np
from numba import njit
from scipy import special

from ..config_1d import FREESTREAM_PARAMS, SIMULATION_PARAMS, THRESHOLDS, VELOCITY_SPACE
from ..physics.collide import collide
from ..physics.maxent_batch import fit_cells_analytic
from ..shock_helper import generate_regular_samples
from .pair_oracle import collide_pair

OMEGA = FREESTREAM_PARAMS['omega']
ALPHA = SIMULATION_PARAMS['alpha']
M_R = 0.5
SIGMA_HAT = M_R ** (0.5 - OMEGA) / special.gamma(2.5 - OMEGA)
N_FINE = SIMULATION_PARAMS['n_fine']
N_SIGMA = SIMULATION_PARAMS['n_sigma']
RHO_FLOOR = THRESHOLDS['cell_rho_floor']
DOM = (*VELOCITY_SPACE['cx_range'], *VELOCITY_SPACE['cy_range'], *VELOCITY_SPACE['cz_range'])
KEEP = np.array([0, 1, 4])          # n, px, e  (py = pz = 0 by symmetry)


def pairs_of(G):
    return [(b, c) for b in range(G) for c in range(b, G)]


# ------------------------------------------------------------------ oracle

def cell_samples(U_cell, bounds):
    """Shock-step sample grids for one cell: (weights, nvalid, x, y, z, offsets, ok)."""
    lam, ok = fit_cells_analytic(U_cell[None], np.zeros((1,) + U_cell.shape), bounds,
                                 RHO_FLOOR, N_SIGMA)
    w, nv, lam_out, x, y, z, off = generate_regular_samples(U_cell, len(bounds), bounds, lam[0],
                                                            ok[0], N_SIGMA, N_FINE)
    return w, nv, x, y, z, off, nv > 0


def mc_rate(U_cell, bounds, n_coll):
    """What the shock step's collide() returns for this cell, (G, 5)."""
    w, nv, x, y, z, off, _ = cell_samples(U_cell, bounds)
    out = collide(x, y, z, w, nv, bounds, len(bounds), n_coll, *DOM, None,
                  SIGMA_HAT, OMEGA, ALPHA)
    return np.array(out).T


def unit_state(s):
    """Unit-density group moment vector from shape (ux, e/n)."""
    return np.array([1.0, s[0], 0.0, 0.0, s[1]])


def pair_rate_unit(b, c, sb, sc, bounds, n_coll):
    """P^{bc} for unit-density groups with shapes sb, sc: (G, 5), or None if
    either group is not fittable."""
    G = len(bounds)
    U = np.zeros((G, 5))
    U[:, 0] = 0.0
    U[b] = unit_state(sb)
    U[c] = unit_state(sc)
    w, nv, x, y, z, off, ok = cell_samples(U, bounds)
    if not (ok[b] and ok[c]):
        return None
    sl = lambda g: slice(off[g], off[g + 1])
    out = collide_pair(x[sl(b)], y[sl(b)], z[sl(b)], w[sl(b)],
                       x[sl(c)], y[sl(c)], z[sl(c)], w[sl(c)],
                       b, c, bounds, G, n_coll, *DOM, SIGMA_HAT, OMEGA, ALPHA)
    return out.T


def shapes(U):
    """(..., G, 5) moments -> (..., G, 2) shapes (ux, e/n); nan where n <= 0."""
    n = U[..., 0]
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.stack([U[..., 1] / n, U[..., 4] / n], axis=-1)


# ------------------------------------------------------------------ data

def load_pool(dirs, t_min=100):
    """Cell states (M, G, 5) from U*.npy snapshots (step >= t_min) of runs on
    the partition `bounds`; checks every snapshot used the same partition."""
    import glob, os, re
    Us, bounds = [], None
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(d, 'U*.npy'))):
            t = int(re.findall(r'U(\d+)\.npy$', f)[0])
            if t < t_min:
                continue
            b = np.load(os.path.join(d, f'bounds{t}.npy'))
            if bounds is None:
                bounds = b
            elif not np.array_equal(b, bounds):
                raise ValueError(f'{f}: partition differs')
            Us.append(np.load(f))
    return np.concatenate(Us), bounds


def group_vars(U):
    """(..., G, 5) -> (..., G, 2) fit variables (ux, log T)."""
    n = np.maximum(U[..., 0], 1e-300)
    ux = U[..., 1] / n
    T = np.maximum(2.0 / 3.0 * (U[..., 4] / n - ux ** 2), 1e-12)
    return np.stack([ux, np.log(T)], axis=-1)


def vars_to_shape(v):
    """(ux, log T) -> (ux, e/n) with uy = uz = 0."""
    ux, T = v[..., 0], np.exp(v[..., 1])
    return np.stack([ux, ux ** 2 + 1.5 * T], axis=-1)


def pool_ok(U, bounds):
    from ..physics.maxent_batch import _fittable
    return np.array([[_fittable(U[i, g], bounds[g], RHO_FLOOR, N_SIGMA)
                      for g in range(len(bounds))] for i in range(len(U))])


def draw_rows(U, ok, b, c, K, rng, nbins=20):
    """K pool rows where both groups are fittable, spread evenly over cell
    density so the shock layer is not swamped by the uniform end states."""
    idx = np.nonzero(ok[:, b] & ok[:, c])[0]
    rho = U[idx, :, 0].sum(1)
    h, edges = np.histogram(rho, nbins)
    which = np.clip(np.digitize(rho, edges[1:-1]), 0, nbins - 1)
    p = 1.0 / h[which]
    return idx[rng.choice(len(idx), size=min(K, len(idx)), replace=False, p=p / p.sum())]


def _task(b, c, vb, vc, bounds, n_coll, seed):
    from ..physics.collide import seed_collide
    seed_collide(seed)
    out = np.full((len(vb), len(bounds), 3), np.nan)
    for k in range(len(vb)):
        r = pair_rate_unit(b, c, vars_to_shape(vb[k]), vars_to_shape(vc[k]), bounds, n_coll)
        if r is not None:
            out[k] = r[:, KEEP]
    return out


def generate(U, bounds, K, n_coll, n_rep, n_jobs, seed=0, chunk=50):
    """Per pair: K input points (rows of the pool) and their unit-density pair
    rates; the first n_rep points are evaluated twice (noise estimate)."""
    from joblib import Parallel, delayed
    rng = np.random.default_rng(seed)
    V = group_vars(U)
    ok = pool_ok(U, bounds)
    G = len(bounds)
    data, jobs = {}, []
    for b, c in pairs_of(G):
        rows = draw_rows(U, ok, b, c, K, rng)
        vb, vc = V[rows, b], V[rows, c]
        vb = np.concatenate([vb, vb[:n_rep]]); vc = np.concatenate([vc, vc[:n_rep]])
        data[(b, c)] = dict(vb=vb, vc=vc, n_rep=n_rep)
        for s in range(0, len(vb), chunk):
            jobs.append((b, c, s, vb[s:s + chunk], vc[s:s + chunk]))
    seeds = rng.integers(1, 2**31, len(jobs))
    res = Parallel(n_jobs=n_jobs)(delayed(_task)(b, c, vb, vc, bounds, n_coll, int(sd))
                                  for (b, c, s, vb, vc), sd in zip(jobs, seeds))
    for (b, c, s, vb, vc), r in zip(jobs, res):
        data[(b, c)].setdefault('parts', []).append((s, r))
    for key, d in data.items():
        d['y'] = np.concatenate([r for s, r in sorted(d.pop('parts'), key=lambda x: x[0])])
    return data, ok


# ------------------------------------------------------------------ model

def _legendre(x, deg):
    """P_0..P_deg at x in [-1, 1]: (..., deg+1)."""
    P = [np.ones_like(x), x]
    for k in range(1, deg):
        P.append(((2 * k + 1) * x * P[k] - k * P[k - 1]) / (k + 1))
    return np.stack(P[:deg + 1], axis=-1)


def exponents(nvar, deg):
    import itertools
    return np.array([e for e in itertools.product(range(deg + 1), repeat=nvar)
                     if sum(e) <= deg])


def design(z, E):
    """Total-degree Legendre design matrix for z (M, nvar) in [-1, 1]."""
    L = _legendre(np.clip(z, -1, 1), E.max())
    A = np.ones((len(z), len(E)))
    for j in range(z.shape[1]):
        A *= L[:, j, E[:, j]]
    return A


def pair_inputs(b, c, vb, vc):
    return vb if b == c else np.concatenate([vb, vc], axis=1)


def project(Y):
    """Remove the conservation defect: sum over receiving groups of each of
    n, px, e must vanish. Y (..., G, 3)."""
    return Y - Y.mean(axis=-2, keepdims=True)


def fit_pairs(data, bounds, deg, lo, hi, test_frac=0.0, seed=1):
    """Per pair LSQ on the Legendre basis. lo/hi: (G, 2) variable ranges.
    Returns model dict and, if test_frac, per-pair held-out errors."""
    G = len(bounds)
    rng = np.random.default_rng(seed)
    coef, report = {}, {}
    for (b, c), d in data.items():
        nr = d['n_rep']
        y = d['y'][:len(d['y']) - nr]
        X = pair_inputs(b, c, d['vb'][:len(y)], d['vc'][:len(y)])
        good = np.all(np.isfinite(y.reshape(len(y), -1)), axis=1)
        X, y = X[good], y[good]
        gl = np.concatenate([lo[b], lo[c]]) if b != c else lo[b]
        gh = np.concatenate([hi[b], hi[c]]) if b != c else hi[b]
        z = 2 * (X - gl) / (gh - gl) - 1
        E = exponents(X.shape[1], deg)
        test = rng.random(len(y)) < test_frac
        A = design(z, E)
        Yf = y.reshape(len(y), -1)
        C, *_ = np.linalg.lstsq(A[~test], Yf[~test], rcond=None)
        coef[(b, c)] = C
        if test_frac:
            # noise: replicate pairs (first nr points were evaluated twice)
            y1 = d['y'][:nr].reshape(nr, -1); y2 = d['y'][-nr:].reshape(nr, -1)
            gg = np.all(np.isfinite(y1), 1) & np.all(np.isfinite(y2), 1)
            noise = np.sqrt(np.mean((y1[gg] - y2[gg]) ** 2) / 2)
            err = np.sqrt(np.mean((A[test] @ C - Yf[test]) ** 2))
            scale = np.sqrt(np.mean(Yf ** 2))
            report[(b, c)] = dict(err=err, noise=noise, scale=scale, n=len(y))
    return dict(coef=coef, deg=deg, lo=lo, hi=hi, bounds=bounds), report


def var_ranges(U, ok, pad=0.02):
    V = group_vars(U)
    G = V.shape[1]
    lo = np.zeros((G, 2)); hi = np.zeros((G, 2))
    for g in range(G):
        v = V[ok[:, g], g]
        a, z = v.min(0), v.max(0)
        w = np.maximum(z - a, 1e-6)
        lo[g] = a - pad * w; hi[g] = z + pad * w
    return lo, hi


# ------------------------------------------------------------------ model v2
# Non-parent receivers (a not in {b, c}) only GAIN: n_a >= 0 with tails that
# decay ~exponentially across the training range, which a polynomial in the
# raw rate overshoots (negative gain into a light group -> spurious cooling).
# So fit log(n_gain) and the per-particle means px/n, e/n (smooth, bounded),
# weighted by n_gain (Poisson: var(log n) ~ 1/count). Outputs that are almost
# never nonzero are structural zeros. Parent receivers keep the linear fit.
# Conservation: the (small) defect of the nonlinear part goes onto the
# parents, which are large, instead of being spread over every group.

ZERO_FRAC = 0.98     # positive in < 2% of samples -> structural zero
GAIN_FRAC = 0.90     # log model only where positive in >= 90% (else linear)


def _z(b, c, vb, vc, lo, hi):
    X = pair_inputs(b, c, vb, vc)
    gl = np.concatenate([lo[b], lo[c]]) if b != c else lo[b]
    gh = np.concatenate([hi[b], hi[c]]) if b != c else hi[b]
    return 2 * (X - gl) / (gh - gl) - 1


def fit_pairs_v2(data, bounds, deg, lo, hi, test_frac=0.0, seed=1):
    G = len(bounds)
    rng = np.random.default_rng(seed)
    out, report = {}, {}
    for (b, c), d in data.items():
        nr = d['n_rep']
        y = d['y'][:len(d['y']) - nr]
        good = np.all(np.isfinite(y.reshape(len(y), -1)), axis=1)
        y = y[good]
        z = _z(b, c, d['vb'][:len(good)][good], d['vc'][:len(good)][good], lo, hi)
        E = exponents(z.shape[1], deg)
        A = design(z, E)
        test = rng.random(len(y)) < test_frac
        tr = ~test
        lin = np.zeros((len(E), G, 3))
        gain = np.zeros((len(E), G, 3))
        kind = np.zeros(G, np.int64)            # 0 parent-linear, 1 gain, 2 zero
        logmax = np.zeros(G)                    # cap on log n_gain (training max)
        mrange = np.zeros((G, 2, 2))            # [px/n, e/n] x [min, max]
        for a in range(G):
            n = y[tr, a, 0]
            pos = n > 0
            if a not in (b, c) and pos.mean() < 1 - ZERO_FRAC:
                kind[a] = 2
                continue
            if a in (b, c) or pos.mean() < GAIN_FRAC or pos.sum() < 3 * len(E):
                C, *_ = np.linalg.lstsq(A[tr], y[tr, a, :], rcond=None)
                lin[:, a, :] = C
                continue
            kind[a] = 1
            logmax[a] = np.log(n[pos].max())
            for k in (1, 2):
                r = y[tr, a, k][pos] / n[pos]
                mrange[a, k - 1] = r.min(), r.max()
            sw = np.sqrt(n[pos] / n[pos].max())[:, None]
            Ap = A[tr][pos] * sw
            gain[:, a, 0] = np.linalg.lstsq(Ap, np.log(n[pos]) * sw[:, 0], rcond=None)[0]
            gain[:, a, 1] = np.linalg.lstsq(Ap, (y[tr, a, 1][pos] / n[pos]) * sw[:, 0], rcond=None)[0]
            gain[:, a, 2] = np.linalg.lstsq(Ap, (y[tr, a, 2][pos] / n[pos]) * sw[:, 0], rcond=None)[0]
        out[(b, c)] = dict(lin=lin, gain=gain, kind=kind, logmax=logmax, mrange=mrange)
        if test_frac:
            pred = predict_pair_v2(out[(b, c)], A[test], b, c)
            report[(b, c)] = dict(pred=pred, y=y[test])
    return dict(pairs=out, deg=deg, lo=lo, hi=hi, bounds=bounds), report


def predict_pair_v2(m, A, b, c):
    """A (M, nf) design rows -> (M, G, 3) pair rates (unit density)."""
    G = len(m['kind'])
    y = np.einsum('mf,fgk->mgk', A, m['lin'])
    for a in range(G):
        if m['kind'][a] != 1:
            continue
        n = np.exp(np.minimum(A @ m['gain'][:, a, 0], m['logmax'][a]))
        y[:, a, 0] = n
        y[:, a, 1] = n * np.clip(A @ m['gain'][:, a, 1], *m['mrange'][a, 0])
        y[:, a, 2] = n * np.clip(A @ m['gain'][:, a, 2], *m['mrange'][a, 1])
    D = y.sum(axis=1)                          # conservation defect (M, 3)
    if b == c:
        y[:, b, :] -= D
    else:
        y[:, b, :] -= D / 2
        y[:, c, :] -= D / 2
    return y
