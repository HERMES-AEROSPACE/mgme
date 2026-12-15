"""Pair-frame TT-cross surrogate for slab-group collision rates.

    python -m src.collision_table.slab_pair_tt build --omega 1.0 --tag w1
    python -m src.collision_table.slab_pair_tt score --tag w1 --data w1_bench

Why a pair frame
----------------
In a cell's own frame, cold groups (sigma ~ 0.14) sit anywhere in a range of
about 20, and the pair gain is not low-rank under translation: probed rank
24 at 1e-3, growing with range/sigma. So each pair is mapped to its OWN frame
before the TT:

    shift  X0 = (mu_b + mu_c) / 2     (mu = the group's in-box mean of vx)
    scale  s  = sqrt(T_b + T_c)       (T = per-axis variance; sets how far
                                       the gain's edges are smeared)

In that frame a pair has exactly 6 coordinates (8 group numbers minus shift
and scale):

    D        = (mu_c - mu_b) / s >= 0     (pair ordered so that mu_b <= mu_c)
    lrho     = logit(T_b / (T_b + T_c))
    ya_g     = asinh(alpha_g / 1.5),  alpha = (lo - m)/sqrt(T)   (g = b, c)
    lw_g     = log(beta_g - alpha_g)                             (box width in sqrt(T))

where [lo, hi] is SlabGroup.window(). Every point of the coordinate box is a
valid group pair, so cross never asks for an impossible label.

Outputs (per unit densities, pair frame), one vector of length 3*NT + 6:
    gain cumulative G(x) at x = X(D) t_j, t_j Chebyshev-Lobatto (NT nodes),
    X(D) = D/2 + 6, for phi = (1, vx, |v|^2), then the per-particle loss
    totals l_b (3) and l_c (3).

TT-cross (teneva.cross) runs over the 6 coordinates on Chebyshev-Lobatto grids
plus the output index as a 7th mode. One oracle call (slab_labels kernel)
yields the whole output vector and is cached, so the output mode is free.

Cell rates
----------
For each pair the TT gives G and the losses; these go back to the cell frame
by the affine map of slab_sampler.to_physical (shift X0, scale s). The rate
into slab k is

    R_k = sum_pairs w_p [G_p(e_{k+1}) - G_p(e_k)] - Loss_k,
    w_p = n_b n_c (b < c),  n_b^2 / 2 (b = c),

with G_p(-inf) = 0 and G_p(+inf) := l_b + l_c set from the loss totals, so
sum_k R_k = 0 for all three moments exactly, whatever the TT error.
"""
import argparse
import json
import os
import time

import numpy as np

from .slab_labels import SlabGroup, _core, _rules

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, 'results')

# coordinate box: (name, lo, hi, n nodes)
# The TT grid uses u = (sqrt(D), lrho, ya_b, lw_b, ya_c, lw_c): sqrt(D) puts
# more nodes at small separation, where real pairs cluster (median D ~ 1.4).
COORDS = [('sqrtD', 0.0, np.sqrt(14.0), 25),
          ('lrho', -3.6, 3.6, 13),
          ('ya_b', np.arcsinh(-12.0 / 1.5), np.arcsinh(8.5 / 1.5), 21),
          ('lw_b', -3.8, 3.0, 17),
          ('ya_c', np.arcsinh(-12.0 / 1.5), np.arcsinh(8.5 / 1.5), 21),
          ('lw_c', -3.8, 3.0, 17)]
NT = 81
BIG = 1e3
VERSION = 2          # v2: sqrt(D) grid + output scaling (out_scale)


def to_u(Z):
    U = np.array(Z, dtype=float, copy=True)
    U[..., 0] = np.sqrt(np.maximum(U[..., 0], 0.0))
    return U


def from_u(U):
    Z = np.array(U, dtype=float, copy=True)
    Z[..., 0] = Z[..., 0] ** 2
    return Z


def out_scale(D, omega):
    """Analytic magnitude of each output entry at separation D (pair frame):
    phi = 1 -> 1, vx -> 1 + D/2, |v|^2 -> 1 + D^2/4, times the collision-rate
    factor (1 + D^2)^(1 - omega). The TT holds outputs / out_scale, so its
    entries are O(1) across the box. Without it, cross pivots chased the large
    outputs of widely separated pairs and left the close pairs that dominate
    real cells ~5% wrong (v1, 2026-12-10)."""
    D = np.asarray(D, dtype=float)[..., None]
    c = np.concatenate([np.ones_like(D), 1 + D / 2, 1 + D * D / 4], axis=-1) * (1 + D * D) ** (1 - omega)
    comp = np.concatenate([np.repeat(np.arange(3), NT), np.tile(np.arange(3), 2)])
    return c[..., comp]
N_OUT = 3 * NT + 6


def cheb_nodes(n):
    """Chebyshev-Lobatto nodes on [-1, 1], descending (t_0 = 1)."""
    return np.cos(np.pi * np.arange(n) / (n - 1))


T_NODES = cheb_nodes(NT)


def span(D):
    return 0.5 * D + 6.0


def grid_values():
    return [lo + (hi - lo) * (cheb_nodes(n) + 1) / 2 for _, lo, hi, n in COORDS]


# --------------------------------------------------------- coordinate maps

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
    the TT's (b, c) are the caller's (c, b)."""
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


# ------------------------------------------------------------------ oracle

def oracle(z, omega, n=16, n_lag=24):
    """Exact output vector (N_OUT,) at pair coordinates z."""
    gb, gc = groups_from_coords(z)
    glx, glw, lgx, lgw = _rules(n, n_lag)
    pb, pc = gb.params(), gc.params()
    xq = np.append(span(z[0]) * T_NODES, BIG)
    gain, loss_b = _core(pb, pc, float(omega), xq, glx, glw, lgx, lgw, True)
    _, loss_c = _core(pc, pb, float(omega), np.array([BIG]), glx, glw, lgx, lgw, False)
    return np.concatenate([gain[:, :-1].ravel(), loss_b[:, -1], loss_c[:, -1]])


def scaled_oracle(z, omega):
    return oracle(z, omega) / out_scale(z[0], omega)


# -------------------------------------------------------- TT construction

class CachedOracle:
    """f(I) for teneva.cross: one oracle call per distinct coordinate index,
    evaluated in parallel, cached; the output index (last column) is free."""

    def __init__(self, omega, n_jobs, cache=None):
        from joblib import Parallel
        self.omega = omega
        self.grid = grid_values()
        self.cache = dict(cache or {})
        self.pool = Parallel(n_jobs=n_jobs)
        self.calls = 0

    def __call__(self, I):
        from joblib import delayed
        I = np.asarray(I, dtype=int)
        keys = [tuple(r) for r in I[:, :-1]]
        new = sorted(set(k for k in keys if k not in self.cache))
        if new:
            zs = [from_u(np.array([self.grid[d][k[d]] for d in range(len(k))])) for k in new]
            vals = self.pool(delayed(scaled_oracle)(z, self.omega) for z in zs)
            self.cache.update(zip(new, vals))
            self.calls += len(new)
        return np.array([self.cache[k][j] for k, j in zip(keys, I[:, -1])])


def validation_set(f, data_tag, n_pairs=400, seed=11):
    """Real pairs from a dataset, snapped to the nearest grid node, with a
    random output index each: cross reports its error on these (e_vld), which
    is what matters, unlike its sweep-to-sweep change."""
    d = np.load(os.path.join(RES, f'slab_train_{data_tag}.npz'))
    rng = np.random.default_rng(seed)
    P = rng.choice(d['pair_b'].size, n_pairs, replace=False)
    g = lambda i: SlabGroup(d['grp_a'][i], d['grp_b'][i], d['grp_m'][i], d['grp_T'][i])
    U = to_u(np.array([coords_from_groups(g(d['pair_b'][p]), g(d['pair_c'][p]))[0] for p in P]))
    I = np.array([[int(np.argmin(np.abs(f.grid[k] - u[k]))) for k in range(len(COORDS))] for u in U])
    I = np.repeat(I, 8, axis=0)
    I = np.concatenate([I, rng.integers(0, N_OUT, (len(I), 1))], axis=1)
    return I, f(I)


def save_cache(f, path):
    keys = np.array(list(f.cache.keys()), dtype=np.int16)
    vals = np.array(list(f.cache.values()), dtype=np.float32)      # labels exact to ~1e-9; 1e-7 is plenty for reuse
    np.savez(path, keys=keys, vals=vals, omega=f.omega, version=VERSION,
             coords=json.dumps([list(map(str, c)) for c in COORDS]), nt=NT)


def load_cache(path, omega):
    d = np.load(path)
    if int(d['version']) != VERSION or float(d['omega']) != omega or int(d['nt']) != NT \
            or str(d['coords']) != json.dumps([list(map(str, c)) for c in COORDS]):
        raise ValueError(f'{path}: cache was built on a different grid/omega')
    return {tuple(int(i) for i in k): v for k, v in zip(d['keys'], d['vals'])}


def build(omega, nswp, r0, dr_max, m, n_jobs, seed=0, log=True, vld_data='w1_bench', cache=None):
    import teneva
    np.random.seed(seed)
    shape = [c[3] for c in COORDS] + [N_OUT]
    f = CachedOracle(omega, n_jobs, cache)
    I_vld, y_vld = validation_set(f, vld_data) if vld_data else (None, None)
    Y0 = teneva.rand(shape, r0)
    info = {}
    t = time.time()
    Y = teneva.cross(f, Y0, m=m, nswp=nswp, dr_min=1, dr_max=dr_max, info=info, log=log,
                     I_vld=I_vld, y_vld=y_vld)
    Y = teneva.truncate(Y, 1e-10)
    info = {k: (v if isinstance(v, (int, float, str)) else str(v)) for k, v in info.items()}
    info.update(oracle_calls=f.calls, seconds=time.time() - t, ranks=[int(G.shape[2]) for G in Y[:-1]])
    return Y, info, f


# --------------------------------------------------------------- evaluation

def _cheb_coeffs(core, axis=1):
    """Values on Chebyshev-Lobatto nodes (descending) -> Chebyshev coefficients
    along `axis` (DCT-I)."""
    v = np.moveaxis(core, axis, -1)
    n = v.shape[-1]
    k = np.arange(n)
    C = np.cos(np.pi * np.outer(k, k) / (n - 1))
    wts = np.ones(n)
    wts[0] = wts[-1] = 0.5
    c = (v * wts) @ C.T * (2.0 / (n - 1))
    c[..., 0] *= 0.5
    c[..., -1] *= 0.5
    return np.moveaxis(c, -1, axis)


def _cheb_T(t, n):
    t = np.clip(t, -1.0, 1.0)
    T = np.empty(t.shape + (n,))
    T[..., 0] = 1.0
    if n > 1:
        T[..., 1] = t
    for k in range(2, n):
        T[..., k] = 2 * t * T[..., k - 1] - T[..., k - 2]
    return T


class PairTT:
    def __init__(self, cores, omega):
        self.omega = omega
        self.coef = [_cheb_coeffs(G) for G in cores[:-1]]
        self.last = cores[-1][:, :, 0]                               # (r, N_OUT)
        self.gain_coef = None

    @classmethod
    def load(cls, tag):
        d = np.load(os.path.join(RES, f'slab_pair_tt_{tag}.npz'), allow_pickle=True)
        version = int(d['version']) if 'version' in d.files else 1
        if version != VERSION:
            raise ValueError(f'{tag}: built with grid/scaling version != {VERSION}')
        cores = [d[f'core{i}'] for i in range(int(d['n_cores']))]
        return cls(cores, float(d['omega']))

    def outputs(self, Z):
        """(P, N_OUT) outputs at pair coordinates Z (P, 6); coordinates are
        clamped to the box. Also returns the fraction of clamped rows."""
        Z = np.atleast_2d(Z)
        U = to_u(Z)
        v = np.ones((Z.shape[0], 1))
        clamped = np.zeros(Z.shape[0], bool)
        for d, ((_, lo, hi, n), C) in enumerate(zip(COORDS, self.coef)):
            t = 2 * (U[:, d] - lo) / (hi - lo) - 1
            clamped |= (t < -1 - 1e-9) | (t > 1 + 1e-9)
            v = np.einsum('pr,rks,pk->ps', v, C, _cheb_T(t, n))
        return (v @ self.last) * out_scale(Z[:, 0], self.omega), clamped

    def gain_at(self, out, D, t):
        """Gain cumulative (P, 3) at pair-frame t in [-1, 1] (clamped), by
        Chebyshev interpolation of the gain block of `out`."""
        G = out[:, :3 * NT].reshape(-1, 3, NT)
        c = _cheb_coeffs(G, axis=2)
        return np.einsum('pjk,pk->pj', c, _cheb_T(t, NT))


def to_cell(Q, X0, s, omega):
    """Pair-frame moment triple(s) (..., 3) -> cell frame."""
    f = s ** (2 - 2 * omega)
    q0, q1, q2 = Q[..., 0], Q[..., 1], Q[..., 2]
    return np.stack([f * q0, f * (X0 * q0 + s * q1), f * (X0 * X0 * q0 + 2 * X0 * s * q1 + s * s * q2)], axis=-1)


def cell_rates_tt(model, groups, n, edges_in, omega):
    """Per-slab rates (S, 3) of a cell (its normalized frame) from the pair TT.
    edges_in: interior edges (S - 1,). groups: kept groups; n: their densities."""
    S = edges_in.size + 1
    slab = np.searchsorted(edges_in, [0.5 * (g.a + g.b) for g in groups])
    pairs = [(b, c) for b in range(len(groups)) for c in range(b, len(groups))]
    zs, meta = [], []
    for b, c in pairs:
        z, X0, s, sw = coords_from_groups(groups[b], groups[c])
        zs.append(z)
        meta.append((X0, s, sw))
    out, clamped = model.outputs(np.array(zs))
    Rcum = np.zeros((S + 1, 3))          # cumulative at -inf, interior edges, +inf
    loss = np.zeros((S, 3))
    for p, ((b, c), (X0, s, sw)) in enumerate(zip(pairs, meta)):
        wgt = n[b] * n[c] * (0.5 if b == c else 1.0)
        z = zs[p]
        lb, lc = out[p, 3 * NT:3 * NT + 3], out[p, 3 * NT + 3:]
        if sw:
            lb, lc = lc, lb
        lb, lc = to_cell(lb, X0, s, omega), to_cell(lc, X0, s, omega)
        t = (edges_in - X0) / (s * span(z[0]))
        G = model.gain_at(np.repeat(out[p:p + 1], t.size, 0), None, t) if t.size else np.zeros((0, 3))
        G = to_cell(G, X0, s, omega)
        Rcum[1:S] += wgt * G
        Rcum[S] += wgt * (lb + lc)
        loss[slab[b]] += wgt * lb
        loss[slab[c]] += wgt * lc
    return np.diff(Rcum, axis=0) - loss, clamped.mean()


# ------------------------------------------------------------- scoring

def cell_rates_labels(d, i):
    """Per-slab rates (S, 3) of cell i from the stored exact pair labels."""
    p0, p1 = d['cell_p0'][i], d['cell_p0'][i + 1]
    g0 = d['cell_g0'][i]
    ne = d['cell_n_edges'][i]
    n = d['grp_n']
    Rcum = np.zeros((ne + 2, 3))
    tot = np.zeros(3)
    for p in range(p0, p1):
        b, c = d['pair_b'][p], d['pair_c'][p]
        wgt = n[b] * n[c] * (0.5 if b == c else 1.0)
        rows = d['lab'][d['lab_off'][p]:d['lab_off'][p] + ne]
        Rcum[1:ne + 1] += wgt * rows
        tot += wgt * d['pair_scale'][p]
    return np.diff(Rcum, axis=0), tot


def score(model, data_tag, max_cells=None):
    d = np.load(os.path.join(RES, f'slab_train_{data_tag}.npz'))
    N = d['cell_omega'].size if max_cells is None else min(max_cells, d['cell_omega'].size)
    errs, srcs, clamp = [], [], []
    for i in range(N):
        g0, g1 = d['cell_g0'][i], d['cell_g0'][i + 1]
        groups = [SlabGroup(*p) for p in zip(*(d['grp_' + k][g0:g1] for k in 'abmT'))]
        n = d['grp_n'][g0:g1]
        q0 = d['cell_q0'][i]
        edges_in = d['q_x'][q0:q0 + d['cell_n_edges'][i]]
        R, tot = cell_rates_labels(d, i)
        Rt, cf = cell_rates_tt(model, groups, n, edges_in, float(d['cell_omega'][i]))
        # Per-component scale. In the cell frame the bulk velocity is 0, so the
        # total momentum loss is ~0: use sqrt(mass total * energy total) for it.
        sc = np.array([abs(tot[0]), np.sqrt(abs(tot[0] * tot[2])), abs(tot[2])])
        errs.append(np.abs(Rt - R).max(axis=0) / sc)
        srcs.append(int(d['cell_src'][i]))
        clamp.append(cf)
    errs, srcs = np.array(errs), np.array(srcs)
    rep = {}
    for name, sel in (('all', slice(None)), ('shock', srcs == 0), ('mixture', srcs == 1)):
        e = errs[sel]
        if len(e) == 0:
            continue
        rep[name] = {'cells': int(len(e)), 'median': np.median(e, axis=0).tolist(),
                     'p90': np.quantile(e, 0.9, axis=0).tolist(), 'max': e.max(axis=0).tolist()}
    rep['clamped_pair_fraction'] = float(np.mean(clamp))
    return rep, errs


def score_pairs(model, data_tag, n_pairs=2000, seed=0, n_jobs=48):
    """TT vs oracle at the exact (off-grid) coordinates of real pairs drawn from
    a dataset's cells, in the pair frame, relative to each pair's loss scale.
    Returns per-pair errors (n, 2): [gain block, loss block]."""
    from joblib import Parallel, delayed
    d = np.load(os.path.join(RES, f'slab_train_{data_tag}.npz'))
    rng = np.random.default_rng(seed)
    P = rng.choice(d['pair_b'].size, min(n_pairs, d['pair_b'].size), replace=False)
    g = lambda i: SlabGroup(d['grp_a'][i], d['grp_b'][i], d['grp_m'][i], d['grp_T'][i])
    Z = np.array([coords_from_groups(g(d['pair_b'][p]), g(d['pair_c'][p]))[0] for p in P])
    ref = np.array(Parallel(n_jobs=n_jobs)(delayed(oracle)(z, model.omega) for z in Z))
    out, clamped = model.outputs(Z)
    sc = np.abs(ref[:, 3 * NT:]).reshape(-1, 2, 3).sum(axis=1).max(axis=1)      # loss scale
    eg = np.abs(out[:, :3 * NT] - ref[:, :3 * NT]).max(axis=1) / sc
    el = np.abs(out[:, 3 * NT:] - ref[:, 3 * NT:]).max(axis=1) / sc
    return np.stack([eg, el], axis=1), clamped


def _pair_refs(data_tag, omega, n_pairs=2000, seed=0, n_jobs=48):
    from joblib import Parallel, delayed
    d = np.load(os.path.join(RES, f'slab_train_{data_tag}.npz'))
    rng = np.random.default_rng(seed)
    P = rng.choice(d['pair_b'].size, min(n_pairs, d['pair_b'].size), replace=False)
    g = lambda i: SlabGroup(d['grp_a'][i], d['grp_b'][i], d['grp_m'][i], d['grp_T'][i])
    Z = np.array([coords_from_groups(g(d['pair_b'][p]), g(d['pair_c'][p]))[0] for p in P])
    ref = np.array(Parallel(n_jobs=n_jobs)(delayed(oracle)(z, omega) for z in Z))
    return Z, ref


def _pair_err(model, Z, ref):
    out, _ = model.outputs(Z)
    sc = np.abs(ref[:, 3 * NT:]).reshape(-1, 2, 3).sum(axis=1).max(axis=1)
    return np.stack([np.abs(out[:, :3 * NT] - ref[:, :3 * NT]).max(axis=1) / sc,
                     np.abs(out[:, 3 * NT:] - ref[:, 3 * NT:]).max(axis=1) / sc], axis=1)


def output_scales(cores, n_samples=20000, seed=0):
    """RMS magnitude of each output entry over random grid points of the TT."""
    import teneva
    rng = np.random.default_rng(seed)
    I = np.stack([rng.integers(0, G.shape[1], n_samples) for G in cores[:-1]], axis=1)
    v = np.ones((n_samples, 1))
    for k, G in enumerate(cores[:-1]):
        v = np.einsum('pr,prs->ps', v, G[:, I[:, k], :].transpose(1, 0, 2))
    out = v @ cores[-1][:, :, 0]
    rms = np.sqrt(np.mean(out ** 2, axis=0))
    # one scale per moment component, shared by its gain block and its losses
    comp = np.concatenate([np.repeat(np.arange(3), NT), np.tile(np.arange(3), 2)])
    sc = np.array([rms[comp == k].max() for k in range(3)])
    return sc[comp]


def truncation_study(tag, data_tag, eps_list, max_cells=None):
    import teneva
    d = np.load(os.path.join(RES, f'slab_pair_tt_{tag}.npz'), allow_pickle=True)
    cores = [d[f'core{i}'] for i in range(int(d['n_cores']))]
    omega = float(d['omega'])
    Z, ref = _pair_refs(data_tag, omega)
    scl = output_scales(cores)
    rows = []
    for mode in ('plain', 'scaled'):
        for eps in eps_list:
            Y = [G.copy() for G in cores]
            if mode == 'scaled':
                Y[-1] = Y[-1] / scl[None, :, None]
            Y = teneva.truncate(Y, eps)
            if mode == 'scaled':
                Y[-1] = Y[-1] * scl[None, :, None]
            model = PairTT(Y, omega)
            ranks = [int(G.shape[2]) for G in Y[:-1]]
            ep = _pair_err(model, Z, ref)
            rep, _ = score(model, data_tag, max_cells)
            row = {'mode': mode, 'eps': eps, 'ranks': ranks, 'max_rank': max(ranks),
                   'pair_gain_med': float(np.median(ep[:, 0])), 'pair_gain_p99': float(np.quantile(ep[:, 0], .99)),
                   'pair_loss_med': float(np.median(ep[:, 1])), 'pair_loss_p99': float(np.quantile(ep[:, 1], .99)),
                   'cell_med': rep['all']['median'], 'cell_p90': rep['all']['p90'], 'cell_max': rep['all']['max']}
            rows.append(row)
            print(f"{mode:6s} eps {eps:7.0e} ranks {ranks}  pair gain med/p99 {row['pair_gain_med']:.1e}/{row['pair_gain_p99']:.1e}"
                  f"  loss {row['pair_loss_med']:.1e}/{row['pair_loss_p99']:.1e}  cell med {np.max(row['cell_med']):.1e}"
                  f" p90 {np.max(row['cell_p90']):.1e} max {np.max(row['cell_max']):.1e}", flush=True)
    with open(os.path.join(RES, f'slab_pair_tt_{tag}_truncation_{data_tag}.json'), 'w') as fh:
        json.dump(rows, fh, indent=1)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    b = sub.add_parser('build')
    b.add_argument('--omega', type=float, default=1.0)
    b.add_argument('--nswp', type=int, default=6)
    b.add_argument('--r0', type=int, default=4)
    b.add_argument('--dr-max', type=int, default=4)
    b.add_argument('--m', type=int, default=None, help='max oracle requests (tensor entries)')
    b.add_argument('--n-jobs', type=int, default=48)
    b.add_argument('--tag', default='w1')
    b.add_argument('--cache-from', default=None, help='oracle cache npz from an earlier build on the same grid')
    s = sub.add_parser('score')
    s.add_argument('--tag', default='w1')
    s.add_argument('--data', default='w1_bench')
    s.add_argument('--max-cells', type=int, default=None)
    s.add_argument('--pairs', type=int, default=2000)
    t = sub.add_parser('truncate')
    t.add_argument('--tag', default='w1')
    t.add_argument('--data', default='w1_bench')
    t.add_argument('--eps', type=float, nargs='+', default=[1e-10, 3e-4, 1e-3, 3e-3, 1e-2])
    t.add_argument('--max-cells', type=int, default=None)
    a = ap.parse_args(argv)
    if a.cmd == 'truncate':
        truncation_study(a.tag, a.data, a.eps, a.max_cells)
    elif a.cmd == 'build':
        cache = load_cache(a.cache_from, a.omega) if a.cache_from else None
        Y, info, f = build(a.omega, a.nswp, a.r0, a.dr_max, a.m, a.n_jobs, cache=cache)
        path = os.path.join(RES, f'slab_pair_tt_{a.tag}.npz')
        np.savez(path, n_cores=len(Y), omega=a.omega, version=VERSION, info=json.dumps(info),
                 **{f'core{i}': G for i, G in enumerate(Y)})
        save_cache(f, os.path.join(RES, f'slab_pair_tt_{a.tag}_cache.npz'))
        print('wrote', path, json.dumps(info))
    else:
        model = PairTT.load(a.tag)
        ep, cl = score_pairs(model, a.data, a.pairs)
        print('pairs: (gain, loss) error / loss scale  median', np.median(ep, 0), ' p90', np.quantile(ep, .9, 0),
              ' p99', np.quantile(ep, .99, 0), ' max', ep.max(0), ' clamped', cl.mean())
        rep, _ = score(model, a.data, a.max_cells)
        rep['pairs'] = {'median': np.median(ep, 0).tolist(), 'p90': np.quantile(ep, .9, 0).tolist(),
                        'p99': np.quantile(ep, .99, 0).tolist(), 'max': ep.max(0).tolist(),
                        'clamped': float(cl.mean())}
        print(json.dumps(rep, indent=1))
        with open(os.path.join(RES, f'slab_pair_tt_{a.tag}_score_{a.data}.json'), 'w') as fh:
            json.dump(rep, fh, indent=1)


if __name__ == '__main__':
    main()
