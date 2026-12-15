"""Training cells for the universal slab collision surrogate.

    python -m src.collision_table.slab_sampler --n-shock 2000 --n-mix 2000 --tag v1

The unit is a CELL, not a pair: a vx partition (edges) with one maxent slab
group per slab. The bilinear model sums group features over a cell, and the
cell sets the normalization. Every pair (b <= c) of a cell's fitted groups
gets a label from slab_labels.pair_labels.

Normalized frame
----------------
Each cell is shifted and scaled so that its kept groups have bulk velocity 0
and per-axis variance 1:  v = u + s v',  s^2 = (E/n - u^2)/3.
Groups, edges, query points and labels are all stored in that frame. A
physical label follows from a normalized one C' (per unit densities) as

    C_0(u + s x') = s^(2-2w) C'_0(x')
    C_1(u + s x') = s^(2-2w) (u C'_0 + s C'_1)
    C_2(u + s x') = s^(2-2w) (u^2 C'_0 + 2 u s C'_1 + s^2 C'_2)

(to_physical). Note SlabGroup.T is the per-axis VARIANCE: the code's T
(e = u^2 + 3T/2) is twice it.

Cell sources
------------
shock   - cells of saved MGME shock runs (U*.npy + bounds*.npy), refit with a
          wide vy/vz box so the groups match the labels' unbounded transverse
          Gaussians. By default 70% are drawn from inside the shock
          (normalized density in [0.02, 0.98]).
mixture - 1-3 drifting Maxwellians projected onto a random partition of
          2-16 slabs (uniform, random or equal-mass edges), with an optional
          per-group temperature jitter that leaves the Maxwellian-mixture family.

Each cell gets omega ~ U[omega_lo, omega_hi] (or a fixed omega).

Output (npz, flat arrays plus CSR-style offsets)
------------------------------------------------
cell_*   per cell: omega, u, s (physical normalization), src (0 shock,
         1 mixture), g0/q0/p0 offsets (length N+1) into groups / queries / pairs,
         n_edges (interior edges come first in the cell's query list)
grp_*    a, b, m, T, n (normalized; n = density fraction of the cell)
q_x      query points
pair_b, pair_c   global group indices, b <= c (self pairs included; the cell
         rate uses 1/2 for them, see slab_labels)
lab      (sum over pairs of the cell's n_q, 3): net label C'(x) at the cell's
         queries, pair-major (pair p's rows start at lab_off[p])
pair_scale (P, 3): total loss of each phi, the label's natural scale
"""
import argparse
import glob
import json
import os
import time

import numpy as np
from scipy import special

from .slab_labels import SlabGroup, pair_labels

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
DEFAULT_DIRS = sorted(glob.glob(os.path.join(ROOT, 'simulation_data_7g', 'Ma*'))
                      + glob.glob(os.path.join(ROOT, 'simulation_data_12g', 'Ma*')))
X_GRID = np.linspace(-6.0, 6.0, 41)
BIG = 1e3          # "+infinity" query for the pair's totals


# ------------------------------------------------------------ cell builders

def maxwellian_slab_moments(u, var, edges):
    """(G, 5) moments of a unit-density drifting Maxwellian (drift along x,
    per-axis variance var) restricted to each slab [edges[g], edges[g+1]]."""
    s = np.sqrt(var)
    a, b = edges[:-1], edges[1:]
    al, be = (a - u) / s, (b - u) / s
    P = np.where(al > 0, special.ndtr(-al) - special.ndtr(-be), special.ndtr(be) - special.ndtr(al))
    pdf = lambda z: np.exp(-0.5 * z * z) / (np.sqrt(2 * np.pi) * s)
    pa, pb = pdf(al), pdf(be)
    M1 = u * P - var * (pb - pa)
    M2 = u * M1 + var * P - var * (b * pb - a * pa)
    U = np.zeros((len(a), 5))
    U[:, 0], U[:, 1], U[:, 4] = P, M1, M2 + 2 * var * P
    return U


def fit_groups(U, edges):
    """Maxent slab groups for a cell's moments; None where collide() would skip
    the group (density floor, unrealizable, failed fit)."""
    from ..config_1d import SIMULATION_PARAMS, THRESHOLDS
    from ..physics.maxent_batch import fit_cells_analytic
    G = len(U)
    n = np.maximum(U[:, 0], 1e-300)
    var = np.maximum((U[:, 4] / n - (U[:, 1] / n) ** 2) / 3.0, 1e-12)
    Y = 40.0 * np.sqrt(var.max()) + 40.0 * np.abs(U[:, 1] / n).max() + 10.0
    bounds = np.zeros((G, 6))
    bounds[:, 0], bounds[:, 1] = edges[:-1], edges[1:]
    bounds[:, 2], bounds[:, 3], bounds[:, 4], bounds[:, 5] = -Y, Y, -Y, Y
    lam, ok = fit_cells_analytic(np.ascontiguousarray(U[None]), np.zeros((1, G, 5)), bounds,
                                 THRESHOLDS['cell_rho_floor'] * U[:, 0].sum(),
                                 SIMULATION_PARAMS['n_sigma'])
    out = []
    for g in range(G):
        if ok[0, g] and lam[0, g, 4] < 0:
            out.append(SlabGroup.from_lam(lam[0, g], edges[g], edges[g + 1]))
        else:
            out.append(None)
    return out


def normalize(groups, ns, edges):
    """Shift/scale the kept groups to bulk 0, variance 1. Returns
    (u, s, normalized groups, normalized edges)."""
    mom = np.array([n * g.moments() for g, n in zip(groups, ns)]).sum(axis=0)
    u = mom[1] / mom[0]
    s = np.sqrt((mom[4] / mom[0] - u * u) / 3.0)
    gn = [SlabGroup((g.a - u) / s, (g.b - u) / s, (g.m - u) / s, g.T / s ** 2) for g in groups]
    return u, s, gn, (edges - u) / s


def to_physical(C, u, s, omega):
    """Normalized label C' (3, ...) -> physical C at x = u + s x'."""
    f = s ** (2 - 2 * omega)
    return f * np.stack([C[0], u * C[0] + s * C[1], u * u * C[0] + 2 * u * s * C[1] + s * s * C[2]])


class ShockPool:
    """Random cells from saved shock runs."""

    def __init__(self, dirs, t_min=500):
        self.snaps = []
        for d in dirs:
            for f in glob.glob(os.path.join(d, 'U*.npy')):
                t = int(os.path.basename(f)[1:-4])
                bf = os.path.join(d, f'bounds{t}.npy')
                if t >= t_min and os.path.exists(bf):
                    self.snaps.append((f, bf))
        self.snaps.sort()
        if not self.snaps:
            raise FileNotFoundError('no shock snapshots found')

    def draw(self, rng, shock_frac=0.7):
        f, bf = self.snaps[rng.integers(len(self.snaps))]
        U, bounds = np.load(f), np.load(bf)
        rho = U[:, :, 0].sum(axis=1)
        r = (rho - rho.min()) / max(rho.max() - rho.min(), 1e-300)
        inside = np.flatnonzero((r > 0.02) & (r < 0.98))
        if rng.random() < shock_frac and inside.size:
            i = rng.choice(inside)
        else:
            i = rng.integers(len(U))
        edges = np.append(bounds[:, 0], bounds[-1, 1])
        return edges, U[i], {'file': os.path.relpath(f, ROOT), 'cell': int(i)}


def mixture_cell(rng, jitter=0.15):
    K = rng.choice([1, 2, 3], p=[0.2, 0.5, 0.3])
    u = rng.uniform(-3.0, 3.0, K)
    var = np.exp(rng.uniform(np.log(0.05), np.log(2.0), K))
    w = rng.dirichlet(np.ones(K))
    lo, hi = (u - 5 * np.sqrt(var)).min(), (u + 5 * np.sqrt(var)).max()
    G = int(rng.integers(2, 17))
    how = rng.choice(['uniform', 'random', 'quantile'])
    for _ in range(100):
        if how == 'uniform':
            inner = np.linspace(lo, hi, G + 1)[1:-1]
        elif how == 'random':
            inner = np.sort(rng.uniform(lo, hi, G - 1))
        else:   # equal mass, jittered
            xs = np.linspace(lo, hi, 4001)
            cdf = sum(wk * special.ndtr((xs - uk) / np.sqrt(vk)) for wk, uk, vk in zip(w, u, var))
            q = (np.arange(1, G) + rng.uniform(-0.3, 0.3, G - 1)) / G
            inner = np.sort(np.interp(q, cdf, xs))
        edges = np.concatenate([[lo], inner, [hi]])
        if np.diff(edges).min() > 0.02 * np.sqrt(var.min()):
            break
    U = sum(wk * maxwellian_slab_moments(uk, vk, edges) for wk, uk, vk in zip(w, u, var))
    if jitter and rng.random() < 0.5:
        n = np.maximum(U[:, 0], 1e-300)
        kin = U[:, 1] ** 2 / n
        U[:, 4] = kin + (U[:, 4] - kin) * np.exp(rng.normal(0.0, jitter, len(U)))
    return edges, U, {'K': int(K), 'u': u.tolist(), 'var': var.tolist(), 'w': w.tolist(),
                      'edges': str(how), 'jitter': bool(jitter)}


def make_cell(edges, U, src, meta):
    """Fit, drop skipped groups, normalize. None if fewer than one group survives."""
    gs = fit_groups(U, edges)
    keep = [g for g in range(len(gs)) if gs[g] is not None]
    if not keep:
        return None
    ns = U[keep, 0] / U[keep, 0].sum()
    u, s, gn, en = normalize([gs[g] for g in keep], ns, edges)
    return {'groups': gn, 'n': ns, 'edges': en, 'u': u, 's': s, 'src': src, 'meta': meta}


# --------------------------------------------------------------- labelling

def label_cell(cell, omega, n=16, n_lag=24):
    inner = cell['edges'][1:-1]
    xq = np.concatenate([inner, X_GRID, [BIG]])
    gs = cell['groups']
    pairs, labs, scales = [], [], []
    for b in range(len(gs)):
        for c in range(b, len(gs)):
            L = pair_labels(gs[b], gs[c], omega, xq, n=n, n_lag=n_lag)
            pairs.append((b, c))
            labs.append(L['net'][:, :-1].T)
            scales.append(L['loss'][:, -1])
    return {'pairs': np.array(pairs, dtype=np.int64).reshape(-1, 2), 'lab': labs,
            'scale': np.array(scales).reshape(-1, 3), 'xq': xq[:-1], 'n_edges': inner.size}


def _label_job(cell, omega, n, n_lag):
    t = time.time()
    out = label_cell(cell, omega, n, n_lag)
    out['seconds'] = time.time() - t
    return out


def assemble(cells, omegas, results):
    N = len(cells)
    cg0, cq0, cp0 = [0], [0], [0]
    grp = {k: [] for k in ('a', 'b', 'm', 'T', 'n')}
    qx, pb, pc, lab, lab_off, scale = [], [], [], [], [0], []
    for cell, res in zip(cells, results):
        G0 = cg0[-1]
        for g, ng in zip(cell['groups'], cell['n']):
            for k in ('a', 'b', 'm', 'T'):
                grp[k].append(getattr(g, k))
            grp['n'].append(ng)
        cg0.append(G0 + len(cell['groups']))
        qx.append(res['xq'])
        cq0.append(cq0[-1] + res['xq'].size)
        for (b, c), L, sc in zip(res['pairs'], res['lab'], res['scale']):
            pb.append(G0 + b)
            pc.append(G0 + c)
            lab.append(L)
            lab_off.append(lab_off[-1] + L.shape[0])
            scale.append(sc)
        cp0.append(len(pb))
    return {
        'cell_omega': np.asarray(omegas, float), 'cell_u': np.array([c['u'] for c in cells]),
        'cell_s': np.array([c['s'] for c in cells]), 'cell_src': np.array([c['src'] for c in cells]),
        'cell_g0': np.array(cg0), 'cell_q0': np.array(cq0), 'cell_p0': np.array(cp0),
        'cell_n_edges': np.array([r['n_edges'] for r in results]),
        **{'grp_' + k: np.array(v) for k, v in grp.items()},
        'q_x': np.concatenate(qx), 'pair_b': np.array(pb), 'pair_c': np.array(pc),
        'lab': np.concatenate(lab), 'lab_off': np.array(lab_off), 'pair_scale': np.array(scale),
    }


def build(n_shock, n_mix, omega, seed=0, dirs=None, n_jobs=32, n=16, n_lag=24):
    from joblib import Parallel, delayed
    rng = np.random.default_rng(seed)
    cells = []
    pool = ShockPool(dirs or DEFAULT_DIRS) if n_shock else None
    while sum(c['src'] == 0 for c in cells) < n_shock:
        edges, U, meta = pool.draw(rng)
        c = make_cell(edges, U, 0, meta)
        if c is not None:
            cells.append(c)
    while sum(c['src'] == 1 for c in cells) < n_mix:
        e, U, meta = mixture_cell(rng)
        c = make_cell(e, U, 1, meta)
        if c is not None:
            cells.append(c)
    if np.isscalar(omega):
        omegas = np.full(len(cells), float(omega))
    else:
        omegas = rng.uniform(omega[0], omega[1], len(cells))
    # longest jobs first (pairs ~ G^2) so the pool drains evenly
    order = np.argsort([-len(c['groups']) for c in cells])
    res = Parallel(n_jobs=n_jobs)(delayed(_label_job)(cells[i], omegas[i], n, n_lag) for i in order)
    results = [None] * len(cells)
    for i, r in zip(order, res):
        results[i] = r
    return cells, omegas, results


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--n-shock', type=int, default=1000)
    ap.add_argument('--n-mix', type=int, default=1000)
    ap.add_argument('--omega', type=float, nargs='+', default=[0.5, 1.0],
                    help='one value (fixed) or lo hi (uniform per cell)')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--n-jobs', type=int, default=32)
    ap.add_argument('--tag', default='v1')
    a = ap.parse_args(argv)
    omega = a.omega[0] if len(a.omega) == 1 else tuple(a.omega)
    t = time.time()
    cells, omegas, results = build(a.n_shock, a.n_mix, omega, a.seed, n_jobs=a.n_jobs)
    data = assemble(cells, omegas, results)
    secs = np.array([r['seconds'] for r in results])
    meta = {'n_shock': a.n_shock, 'n_mix': a.n_mix, 'omega': a.omega, 'seed': a.seed,
            'dirs': [os.path.relpath(d, ROOT) for d in DEFAULT_DIRS], 'x_grid': X_GRID.tolist(),
            'label_cpu_seconds': float(secs.sum()), 'wall_seconds': time.time() - t}
    path = os.path.join(HERE, 'results', f'slab_train_{a.tag}.npz')
    np.savez_compressed(path, meta=json.dumps(meta), **data)
    G = np.diff(data['cell_g0'])
    print(f"wrote {os.path.relpath(path, ROOT)}: {len(cells)} cells, {data['pair_b'].size} pairs, "
          f"{data['lab'].shape[0]} label rows; groups/cell {G.min()}-{G.max()} (median {int(np.median(G))}); "
          f"label CPU {secs.sum():.0f} s, wall {time.time() - t:.0f} s")


if __name__ == '__main__':
    main()
