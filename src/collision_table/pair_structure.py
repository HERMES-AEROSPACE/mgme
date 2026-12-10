"""Where does the collision integral come from, and where does it land?

Equilibrium (Maxwellian, T = 1) split into G equal-width vx slabs, symmetric
about vx = 0. Per group pair (b <= c) the MC oracle gives the loss (pre-collision
groups b, c) and the gain (wherever the post-collision particles land) SEPARATELY,
so we can ask

  * which pairs carry the operator: share of sum_pairs ||net_bc|| by pair, and how
    many pairs reach 99 % of it (raw units, and per-group scaled units
    s_a = residual_scale(mu_a), which is the surrogate's own error metric);
  * where each pair deposits: how many destination groups hold 99 % of a pair's
    post-collision particles, and how far (in groups) from the nearest parent;
  * what a distance cutoff |b - c| <= k costs: ||sum of kept nets|| relative to the
    total loss ||sum of losses|| (at equilibrium the full sum is ~0, so this is the
    uncancelled fraction).

omega = 1, alpha = 1 (pseudo-Maxwell): the collision frequency of a pair does not
depend on the relative speed, so pair rates are exactly proportional to n_b n_c.

USAGE
    OMP_NUM_THREADS=1 python3 -m src.collision_table.pair_structure --G 4 8 16 32
"""
import argparse
import os
import time

import numpy as np
from numba import njit

from ..physics.maxent import residual_scale
from .mg_surrogate import (HI, LO, RESULTS_DIR, bounds_of, build_partition, f0_of, fit_all,
                           pairs_of)


@njit(cache=True)
def pair_loss_gain(xb, yb, zb, wb, xc, yc, zc, wc, b, c, bounds, G, n_coll,
                   CX_LB, CX_UB, CY_LB, CY_UB, CZ_LB, CZ_UB):
    """collide_pair for omega = alpha = 1, returning loss and gain separately.

    Both (5, G): rows n, px, py, pz, e. loss <= 0, gain >= 0. Same sampling,
    weights and isotropic scattering as pair_oracle.collide_pair.
    """
    loss = np.zeros((5, G))
    gain = np.zeros((5, G))
    nzb = np.where(wb > 1e-12)[0]
    nzc = np.where(wc > 1e-12)[0]
    if nzb.size == 0 or nzc.size == 0:
        return loss, gain
    Wb, Wc = wb[nzb].sum(), wc[nzc].sum()
    cdf_b = np.cumsum(wb[nzb]) / Wb
    cdf_c = np.cumsum(wc[nzc]) / Wc
    i1 = nzb[np.minimum(np.searchsorted(cdf_b, np.random.uniform(0.0, 1.0, n_coll)), nzb.size - 1)]
    i2 = nzc[np.minimum(np.searchsorted(cdf_c, np.random.uniform(0.0, 1.0, n_coll)), nzc.size - 1)]
    R2 = np.random.uniform(0.0, 1.0, n_coll)
    R1 = np.random.uniform(0.0, 1.0, n_coll)
    if b == c:
        keep = i1 != i2
        i1, i2, R1, R2 = i1[keep], i2[keep], R1[keep], R2[keep]
    n_act = i1.size
    if n_act == 0:
        return loss, gain
    C = (0.5 * Wb * Wb if b == c else Wb * Wc) / n_act
    for i in range(n_act):
        v1 = np.array([xb[i1[i]], yb[i1[i]], zb[i1[i]]])
        v2 = np.array([xc[i2[i]], yc[i2[i]], zc[i2[i]]])
        g = np.sqrt(((v2 - v1) ** 2).sum())
        phi = 2 * np.pi * R1[i]
        ct = 2 * R2[i] - 1
        st = np.sqrt(1 - ct * ct)
        V = 0.5 * (v1 + v2)
        gp = 0.5 * g * np.array([st * np.cos(phi), st * np.sin(phi), ct])
        p1 = V - gp
        p2 = V + gp
        for k in range(2):
            pre = v1 if k == 0 else v2
            post = p1 if k == 0 else p2
            gl = b if k == 0 else c
            vx = min(max(post[0], CX_LB), CX_UB)
            vy = min(max(post[1], CY_LB), CY_UB)
            vz = min(max(post[2], CZ_LB), CZ_UB)
            gd = 0
            for a in range(G):
                if bounds[a, 0] <= vx <= bounds[a, 1] and bounds[a, 2] <= vy <= bounds[a, 3] \
                        and bounds[a, 4] <= vz <= bounds[a, 5]:
                    gd = a
                    break
            loss[0, gl] -= C
            loss[1, gl] -= C * pre[0]
            loss[2, gl] -= C * pre[1]
            loss[3, gl] -= C * pre[2]
            loss[4, gl] -= C * (pre * pre).sum()
            gain[0, gd] += C
            gain[1, gd] += C * post[0]
            gain[2, gd] += C * post[1]
            gain[3, gd] += C * post[2]
            gain[4, gd] += C * (post * post).sum()
    return loss, gain


def n_for(share, frac=0.99):
    """Smallest count of the largest entries whose sum reaches `frac` of the total."""
    s = np.sort(np.asarray(share).ravel())[::-1]
    c = np.cumsum(s) / s.sum()
    return int(np.searchsorted(c, frac) + 1)


def analyze(G, args):
    f0 = f0_of(args)
    if args.partition == 'width':
        splits = list(np.linspace(LO[0], HI[0], G + 1)[1:-1])
    else:                                   # equal mass in the vx marginal of f0
        vx = np.linspace(LO[0], HI[0], 1201)
        vt = np.linspace(LO[1], HI[1], 61)
        X, Y, Z = np.meshgrid(vx, vt, vt, indexing='ij')
        m = f0(X, Y, Z).sum((1, 2))
        cm = np.cumsum(m) / m.sum()
        splits = [float(np.interp(q, cm, vx)) for q in np.arange(1, G) / G]
    edges = np.array([LO[0], *splits, HI[0]])
    spacing = min(args.spacing, np.diff(edges).min() / 6)
    print('   splits:', ' '.join(f'{v:.2f}' for v in splits))
    t0 = time.perf_counter()
    leaves = build_partition(f0, splits, spacing)
    assert leaves is not None, f'G={G}: partition failed'
    mu = np.array([l.mu for l in leaves])
    fits = fit_all(leaves, mu, [np.zeros(5)] * G)
    assert fits is not None, f'G={G}: fit failed'
    bounds = bounds_of(leaves)
    s = np.array([residual_scale(m) for m in mu])                          # (G, 5)
    P = pairs_of(G)
    net = np.zeros((len(P), G, 5))
    loss = np.zeros_like(net)
    gain = np.zeros_like(net)
    for p, (b, c) in enumerate(P):
        fb, fc = fits[b], fits[c]
        lo, ga = pair_loss_gain(fb[2], fb[3], fb[4], fb[0], fc[2], fc[3], fc[4], fc[0], b, c,
                                bounds, G, args.n_coll, LO[0], HI[0], LO[1], HI[1], LO[2], HI[2])
        loss[p], gain[p] = lo.T, ga.T
        net[p] = lo.T + ga.T
    print(f'G={G:3d}  spacing {spacing:.4f}  {len(P)} pairs  n_b = '
          f'{mu[0, 0]:.1e}..{mu[:, 0].max():.2f}  [{time.perf_counter() - t0:.0f} s]', flush=True)

    d = np.array([abs(b - c) for b, c in P])
    out = {'G': G, 'pairs': np.array(P), 'splits': splits, 'n': mu[:, 0], 's': s,
           'net': net, 'loss': loss, 'gain': gain}
    for name, scl in [('raw', np.ones((G, 5))), ('scaled', s)]:
        mag = np.sqrt(((net / scl) ** 2).sum((1, 2)))                       # (P,)
        out[f'mag_{name}'] = mag
        out[f'npairs99_{name}'] = n_for(mag)
        out[f'npairs90_{name}'] = n_for(mag, 0.90)
        # cutoff |b-c| <= k: uncancelled fraction of the total loss
        tot_loss = np.sqrt(((loss.sum(0) / scl) ** 2).sum())
        kerr = []
        for k in range(G):
            m = d <= k
            kerr.append(np.sqrt(((net[m].sum(0) / scl) ** 2).sum()) / tot_loss)
        out[f'cutoff_err_{name}'] = np.array(kerr)
        out[f'full_residual_{name}'] = kerr[-1]
    # destinations: gain particle count per pair per group (row n)
    dep = gain[:, :, 0]
    out['dep'] = dep
    dest99, dist99 = [], []
    for p, (b, c) in enumerate(P):
        w = dep[p]
        dest99.append(n_for(w))
        dist = np.minimum(abs(np.arange(G) - b), abs(np.arange(G) - c))
        order = np.argsort(dist, kind='stable')
        cw = np.cumsum(w[order]) / w.sum()
        dist99.append(dist[order][np.searchsorted(cw, 0.99)])
    out['dest99'], out['dist99'] = np.array(dest99), np.array(dist99)
    # destination share of the net (scaled): groups needed per pair for 99 % of ||net|| per group
    nd = []
    for p in range(len(P)):
        per_a = np.sqrt(((net[p] / s) ** 2).sum(1))
        nd.append(n_for(per_a))
    out['netdest99_scaled'] = np.array(nd)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--G', type=int, nargs='+', default=[4, 8, 16, 32])
    ap.add_argument('--ic', default='maxwellian')
    ap.add_argument('--ic-params', default='{}')
    ap.add_argument('--spacing', type=float, default=0.05)
    ap.add_argument('--n-coll', type=int, default=400000, help='collisions per pair')
    ap.add_argument('--partition', choices=['width', 'mass'], default='width')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args(argv)
    from ..physics.collide import seed_collide
    seed_collide(args.seed)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    for G in args.G:
        r = analyze(G, args)
        P = len(r['pairs'])
        print(f'   pairs for 99% of sum||net||: raw {r["npairs99_raw"]}/{P}  '
              f'scaled {r["npairs99_scaled"]}/{P}   | destinations for 99% of a pair\'s gain: '
              f'median {np.median(r["dest99"]):.0f} max {r["dest99"].max()} of {G}; '
              f'distance from nearest parent: median {np.median(r["dist99"]):.0f} '
              f'max {r["dist99"].max()}')
        print(f'   full-sum residual / total loss: raw {r["full_residual_raw"]:.2e}  '
              f'scaled {r["full_residual_scaled"]:.2e}')
        ks = sorted({0, 1, 2, 4, G // 4, G // 2})
        print('   cutoff |b-c|<=k  err/loss (scaled): ' +
              '  '.join(f'k={k}:{r["cutoff_err_scaled"][k]:.1e}' for k in ks if k < G))
        np.savez(os.path.join(RESULTS_DIR, f'pair_structure_{args.ic}_{args.partition}_G{G}.npz'), **r)


if __name__ == '__main__':
    main()
