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


def mc_rate(U_cell, bounds, n_coll, dom=None):
    """What the shock step's collide() returns for this cell, (G, 5)."""
    w, nv, x, y, z, off, _ = cell_samples(U_cell, bounds)
    out = collide(x, y, z, w, nv, bounds, len(bounds), n_coll, *(DOM if dom is None else dom), None,
                  SIGMA_HAT, OMEGA, ALPHA)
    return np.array(out).T


def unit_state(s):
    """Unit-density group moment vector from shape (ux, e/n)."""
    return np.array([1.0, s[0], 0.0, 0.0, s[1]])


def pair_rate_unit(b, c, sb, sc, bounds, n_coll, dom=None):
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
                       b, c, bounds, G, n_coll, *(DOM if dom is None else dom),
                       SIGMA_HAT, OMEGA, ALPHA)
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


def _task(b, c, vb, vc, bounds, n_coll, seed, dom):
    from ..physics.collide import seed_collide
    seed_collide(seed)
    out = np.full((len(vb), len(bounds), 3), np.nan)
    for k in range(len(vb)):
        r = pair_rate_unit(b, c, vars_to_shape(vb[k]), vars_to_shape(vc[k]), bounds, n_coll, dom)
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
    # The velocity domain is passed explicitly: joblib workers re-import this
    # module and would otherwise read config_1d's DEFAULT domain, ignoring any
    # in-memory config patch of the parent (e.g. a non-default Mach's grid),
    # and clamp post-collision velocities to the wrong box.
    res = Parallel(n_jobs=n_jobs)(delayed(_task)(b, c, vb, vc, bounds, n_coll, int(sd), DOM)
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


# ------------------------------------------------------------------ model v3
# v2's bystander receivers (a not in {b, c}) had two failure modes, traced on
# the Ma3 run (2026-12-10): (1) a bystander that was positive in < 90% of the
# samples fell back to the plain linear fit, which undershoots below zero where
# the true gain is ~0 -- pair (4,4) predicted -8e-5 into group 1 in the cold
# upstream, where MC gives exactly 0, drove group 1's e/n negative, and the
# unfittable group then only gained (its loss pairs and flux are skipped) and
# grew without bound; (2) its per-particle e/n and px/n were fitted and clamped
# independently, so a deposit could have e/n < (px/n)^2.
#
# v3 models EVERY bystander the same way, valid by construction:
#   n  = exp(poly)                 log link, quasi-Poisson IRLS (fits y itself,
#                                  zeros included; never negative)
#   u  = clamp(poly, train range)  mean vx of the deposit, weighted by n
#   k  = exp(clamp(poly, range))   e/n - u^2 = deposit's thermal part, > 0
#   px = n u,  e = n (u^2 + k)
# Summing such deposits into a realizable group keeps it realizable
# (e_tot >= px_tot^2 / n_tot by Cauchy-Schwarz). Parents stay linear and take
# the conservation defect, as in v2.

ETA_MIN = 60.0      # loglink_fit: mu >= exp(-60) x mean label inside the fit (no underflow)


def loglink_fit(A, y, max_iter=200, tol=1e-12, ridge=1e-10):
    """Quasi-Poisson log-link regression: E[y] = exp(A @ beta), y >= 0.

    Iteratively reweighted least squares (working response eta + (y-mu)/mu,
    weights mu), with step halving on the deviance and a tiny ridge so that
    an all-zero region (beta -> -inf there) stays finite. y is rescaled to
    mean 1 first; the scale goes back into the constant basis function, which
    must be column 0 (exponents() puts the all-zero exponent first).
    Returns (beta, n_iter)."""
    y = np.maximum(y, 0.0)
    s = y.mean()
    if s <= 0.0:
        raise ValueError('loglink_fit: all labels are zero')
    y = y / s
    pos = y > 0
    beta = np.linalg.lstsq(A, np.log(np.where(pos, y, 0.5 * y[pos].min())), rcond=None)[0]

    def dev(b):
        mu = np.exp(np.clip(A @ b, -ETA_MIN, 50.0))
        t = np.where(pos, y * np.log(np.where(pos, y, 1.0) / mu), 0.0)
        return 2.0 * np.sum(t - (y - mu))

    D = dev(beta)
    for it in range(1, max_iter + 1):
        eta = np.clip(A @ beta, -ETA_MIN, 50.0)
        mu = np.exp(eta)
        z = eta + (y - mu) / mu
        AW = A * mu[:, None]
        H = A.T @ AW
        H += ridge * np.trace(H) / len(H) * np.eye(len(H))
        new = np.linalg.solve(H, AW.T @ z)
        step = new - beta
        for _ in range(30):
            Dn = dev(beta + step)
            if Dn <= D:
                break
            step *= 0.5
        beta = beta + step
        done = abs(D - Dn) <= tol * max(abs(D), 1.0)
        D = Dn
        if done:
            break
    beta = beta.copy()
    beta[0] += np.log(s)
    return beta, it


def fit_pairs_v3(data, bounds, deg, lo, hi, min_pos=None):
    """Per pair: parents linear LSQ; bystanders log-link mass + bounded mean
    velocity + log thermal energy (see the block comment above). A bystander
    with fewer than `min_pos` positive labels (default 3x the basis size) is a
    structural zero."""
    G = len(bounds)
    out = {}
    for (b, c), d in data.items():
        nr = d['n_rep']
        y = d['y'][:len(d['y']) - nr]
        good = np.all(np.isfinite(y.reshape(len(y), -1)), axis=1)
        y = y[good]
        z = _z(b, c, d['vb'][:len(good)][good], d['vc'][:len(good)][good], lo, hi)
        E = exponents(z.shape[1], deg)
        A = design(z, E)
        mp = 3 * len(E) if min_pos is None else min_pos
        lin = np.zeros((len(E), G, 3))
        gain = np.zeros((len(E), G, 3))
        kind = np.zeros(G, np.int64)            # 0 parent-linear, 1 gain, 2 zero
        logmax = np.zeros(G)
        mrange = np.zeros((G, 2, 2))            # [u, log k] x [min, max]
        iters = np.zeros(G, np.int64)
        for a in range(G):
            if a in (b, c):
                lin[:, a, :] = np.linalg.lstsq(A, y[:, a, :], rcond=None)[0]
                continue
            n = y[:, a, 0]
            pos = n > 0
            if pos.sum() < mp:
                kind[a] = 2
                continue
            kind[a] = 1
            gain[:, a, 0], iters[a] = loglink_fit(A, n)
            logmax[a] = np.log(n[pos].max())
            u = y[pos, a, 1] / n[pos]
            k = np.maximum(y[pos, a, 2] / n[pos] - u * u, 1e-12)
            mrange[a, 0] = u.min(), u.max()
            mrange[a, 1] = np.log(k).min(), np.log(k).max()
            sw = np.sqrt(n[pos] / n[pos].max())[:, None]
            Ap = A[pos] * sw
            gain[:, a, 1] = np.linalg.lstsq(Ap, u * sw[:, 0], rcond=None)[0]
            gain[:, a, 2] = np.linalg.lstsq(Ap, np.log(k) * sw[:, 0], rcond=None)[0]
        out[(b, c)] = dict(lin=lin, gain=gain, kind=kind, logmax=logmax, mrange=mrange,
                           iters=iters)
    return dict(pairs=out, deg=deg, lo=lo, hi=hi, bounds=bounds, version=3)


def predict_pair_v3(m, A, b, c):
    """A (M, nf) design rows -> (M, G, 3) pair rates (unit density)."""
    G = len(m['kind'])
    y = np.einsum('mf,fgk->mgk', A, m['lin'])
    for a in range(G):
        if m['kind'][a] == 2:
            y[:, a, :] = 0.0
        if m['kind'][a] != 1:
            continue
        n = np.exp(np.minimum(A @ m['gain'][:, a, 0], m['logmax'][a]))
        u = np.clip(A @ m['gain'][:, a, 1], *m['mrange'][a, 0])
        k = np.exp(np.clip(A @ m['gain'][:, a, 2], *m['mrange'][a, 1]))
        y[:, a, 0] = n
        y[:, a, 1] = n * u
        y[:, a, 2] = n * (u * u + k)
    D = y.sum(axis=1)                          # conservation defect (M, 3)
    if b == c:
        y[:, b, :] -= D
    else:
        y[:, b, :] -= D / 2
        y[:, c, :] -= D / 2
    return y


# ------------------------------------------------------------------ data I/O

def save_data(path, data, lo, hi, bounds, **meta):
    """Training labels from generate() -> one .npz (pairs keyed 'b_c_<field>')."""
    flat = {}
    for (b, c), d in data.items():
        for f in ('vb', 'vc', 'y'):
            flat[f'{b}_{c}_{f}'] = d[f]
        flat[f'{b}_{c}_n_rep'] = np.array(d['n_rep'])
    np.savez_compressed(path, lo=lo, hi=hi, bounds=bounds, **flat,
                        **{f'meta_{k}': np.array(v) for k, v in meta.items()})


def load_data(path):
    """Inverse of save_data: (data, lo, hi, bounds, meta)."""
    z = np.load(path)
    data, meta = {}, {}
    for key in z.files:
        if key.startswith('meta_'):
            meta[key[5:]] = z[key].item() if z[key].ndim == 0 else z[key]
            continue
        parts = key.split('_', 2)
        if len(parts) == 3 and parts[0].isdigit() and parts[1].isdigit():
            pr = (int(parts[0]), int(parts[1]))
            v = z[key]
            data.setdefault(pr, {})[parts[2]] = int(v) if parts[2] == 'n_rep' else v
    return data, z['lo'], z['hi'], z['bounds'], meta


# ------------------------------------------------------------------ CLI

def main(argv=None):
    """Train the shock surrogate in two stages.

        # MC labels from U*/bounds* snapshots of runs on ONE partition
        python3 -m src.collision_table.shock_pair generate --runs DIR [DIR ...] \\
            --out results/shock_Ma3_7g_train.npz [--K 1500 --n-coll 100000 --n-jobs 64]
        # fit and save the model the shock driver loads (collision_model='surrogate')
        python3 -m src.collision_table.shock_pair fit --data results/shock_Ma3_7g_train.npz \\
            --out results/shock_Ma3_7g_pair_v3.npz [--version 3 --deg 3]
    """
    import argparse, os
    p = argparse.ArgumentParser(description=main.__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='stage', required=True)
    g = sub.add_parser('generate')
    g.add_argument('--runs', nargs='+', required=True)
    g.add_argument('--out', required=True)
    g.add_argument('--K', type=int, default=1500)
    g.add_argument('--n-coll', type=int, default=100000)
    g.add_argument('--n-jobs', type=int, default=os.cpu_count())
    g.add_argument('--t-min', type=int, default=100)
    g.add_argument('--seed', type=int, default=0)
    f = sub.add_parser('fit')
    f.add_argument('--data', required=True)
    f.add_argument('--out', required=True)
    f.add_argument('--version', type=int, default=3, choices=(2, 3))
    f.add_argument('--deg', type=int, default=3)
    a = p.parse_args(argv)

    if a.stage == 'generate':
        U, B = load_pool(a.runs, t_min=a.t_min)
        print(f'pool {U.shape} from {len(a.runs)} runs', flush=True)
        data, ok = generate(U, B, a.K, a.n_coll, n_rep=max(a.K // 5, 10), n_jobs=a.n_jobs,
                            seed=a.seed)
        lo, hi = var_ranges(U, ok)
        save_data(a.out, data, lo, hi, B, K=a.K, n_coll=a.n_coll, t_min=a.t_min,
                  seed=a.seed, runs=' '.join(a.runs), dom=np.array(DOM))
        print(f'wrote {a.out}')
        return

    from ..physics.collide_surrogate import save_model
    data, lo, hi, B, meta = load_data(a.data)
    if 'dom' in meta and not np.allclose(meta['dom'], DOM):
        raise ValueError(f"{a.data} was generated on velocity domain {meta['dom']}, "
                         f'this process has {DOM}')
    fit = fit_pairs_v3 if a.version == 3 else fit_pairs_v2
    model = fit(data, B, a.deg, lo, hi)
    if a.version == 2:
        model['version'] = 2
    save_model(a.out, model, dict(omega=OMEGA, alpha=ALPHA, sigma_hat=SIGMA_HAT, n_fine=N_FINE,
                                  n_sigma=N_SIGMA, K=meta.get('K', -1),
                                  n_coll_train=meta.get('n_coll', -1),
                                  train_data=os.path.basename(a.data),
                                  dom=np.asarray(meta.get('dom', DOM))))
    kinds = np.array([m['kind'] for m in model['pairs'].values()])
    print(f'wrote {a.out}: v{a.version} deg {a.deg}, receivers linear/gain/zero = '
          f'{[(kinds == k).sum() for k in range(3)]}')


if __name__ == '__main__':
    main()
