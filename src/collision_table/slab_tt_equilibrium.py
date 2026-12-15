"""Equilibrium test for the slab pair TT: a Maxwellian split into vx slabs.

The exact collision rate of every slab is zero (detailed balance), so whatever
the TT returns is pure surrogate error. Two parts:

  static   rates at the partitioned Maxwellian, TT vs exact quadrature labels
           (the labels' own residual is the quadrature floor). Normalized
           like slab_pair_tt.score (per component, by the cell's total loss)
           and also per slab by that slab's own loss (what a light tail
           group feels).
  rollout  forward-Euler in the slab moments (n, px, e) with TT rates; each
           step every slab is refit to a truncated normal (m, T) on its box.
           Conservation is exact by construction, so the state cannot drift
           in (n, u, T); what it can do is relax to a wrong, non-Maxwellian
           fixed point. Reported: max relative moment drift per slab and the
           global tau_xx / p and q_x / (p sqrt(T)) the fixed point carries.

    python3 -m src.collision_table.slab_tt_equilibrium --tag w1s
"""
import argparse
import json
import os
import time

import numpy as np
from scipy import optimize, special

from .slab_labels import SlabGroup, pair_labels
from .slab_pair_tt import PairTT, RES, cell_rates_tt

V_OUT = 40.0      # outer slab edges stand in for +-inf (density there ~ e^-800)


def maxwellian_slabs(edges, u=0.0, T=1.0):
    """Unit-density Maxwellian(u, T) on slabs with interior edges `edges`."""
    e = np.concatenate([[u - V_OUT], edges, [u + V_OUT]])
    groups = [SlabGroup(e[k], e[k + 1], u, T) for k in range(len(e) - 1)]
    cdf = special.ndtr((e - u) / np.sqrt(T))
    return groups, np.diff(cdf)


def exact_rates(groups, n, edges, omega):
    """Per-slab rates (S, 3) and per-slab loss (S, 3) from the quadrature labels."""
    S = len(groups)
    xq = np.append(edges, groups[-1].b + 60.0)
    R = np.zeros((S + 1, 3))       # cumulative net at -inf (=0), edges, +inf
    L = np.zeros((S, 3))
    for b in range(S):
        for c in range(b, S):
            w = n[b] * n[c] * (0.5 if b == c else 1.0)
            lab = pair_labels(groups[b], groups[c], omega, xq)
            R[1:] += w * lab['net'].T
    return np.diff(R, axis=0), L


def slab_loss(model, groups, n, omega):
    """Per-slab loss (S, 3) from the TT (the loss block of each pair)."""
    from .slab_pair_tt import coords_from_groups, to_cell, NT
    S = len(groups)
    L = np.zeros((S, 3))
    for b in range(S):
        for c in range(b, S):
            z, X0, s, sw = coords_from_groups(groups[b], groups[c])
            out, _ = model.outputs(z[None])
            lb, lc = out[0, 3 * NT:3 * NT + 3], out[0, 3 * NT + 3:]
            if sw:
                lb, lc = lc, lb
            w = n[b] * n[c] * (0.5 if b == c else 1.0)
            L[b] += w * to_cell(lb, X0, s, omega)
            L[c] += w * to_cell(lc, X0, s, omega)
    return L


def slab_moments(g):
    """Per-particle (vx, |v|^2) of a slab group."""
    mu = g.moments()
    return mu[1], mu[4]


def refit(a, b, ux, e, guess):
    """(m, T) of the truncated normal on [a, b] with per-particle E[vx] = ux and
    E|v|^2 = e. Solved in (m, log T)."""
    def f(p):
        g = SlabGroup(a, b, p[0], np.exp(p[1]))
        m1, m2 = slab_moments(g)
        return [m1 - ux, m2 - e]
    sol = optimize.root(f, [guess[0], np.log(guess[1])], method='hybr', options={'xtol': 1e-13})
    # When m sits outside a narrow box, (m, T) trade off and hybr reports "not
    # making progress" after it has in fact converged: judge by the residual.
    if not sol.success and np.max(np.abs(sol.fun) / np.array([max(abs(ux), 1.0), max(e, 1.0)])) > 1e-10:
        raise RuntimeError(f'refit failed on [{a:.3g}, {b:.3g}]: {sol.message}')
    return sol.x[0], float(np.exp(sol.x[1]))


def stress_heat(groups, n):
    """Global tau_xx / p and q_x / (p sqrt(T)) of the slab mixture (by quadrature)."""
    N = n.sum()
    px = sum(nk * slab_moments(g)[0] for g, nk in zip(groups, n))
    u = px / N
    Pxx = Pyy = Q = 0.0
    for g, nk in zip(groups, n):
        lo, hi = g.window()
        x, w = np.polynomial.legendre.leggauss(200)
        v = 0.5 * (hi - lo) * x + 0.5 * (hi + lo)
        pw = 0.5 * (hi - lo) * w * g.pdf(v)
        pw /= pw.sum()
        c = v - u
        Pxx += nk * np.sum(pw * c * c)
        Pyy += nk * g.T
        Q += 0.5 * nk * np.sum(pw * (c ** 3 + 2 * g.T * c))
    p = (Pxx + 2 * Pyy) / 3
    T = p / N
    return (Pxx - p) / p, Q / (p * np.sqrt(T))


def static(model, edges, omega, u=0.0, T=1.0):
    groups, n = maxwellian_slabs(edges, u, T)
    t0 = time.perf_counter()
    R_tt, clamped = cell_rates_tt(model, groups, n, np.asarray(edges, float), omega)
    t_tt = time.perf_counter() - t0
    R_ex, _ = exact_rates(groups, n, edges, omega)
    L = slab_loss(model, groups, n, omega)
    tot = L.sum(0)
    sc = np.array([abs(tot[0]), np.sqrt(abs(tot[0] * tot[2])), abs(tot[2])])
    # per-slab own-loss scale; momentum uses sqrt(L0 * L2) for the same reason as sc
    own = np.stack([L[:, 0], np.sqrt(L[:, 0] * L[:, 2]), L[:, 2]], axis=1)
    return {'G': len(groups), 'u': u, 'T': T, 'tt_seconds': t_tt, 'clamped': float(clamped),
            'tt_cell': (np.abs(R_tt).max(0) / sc).tolist(),
            'exact_cell': (np.abs(R_ex).max(0) / sc).tolist(),
            'tt_own_max': (np.abs(R_tt) / own).max(0).tolist(),
            'lightest_slab_mass': float(n.min())}


def rollout(model, edges, omega, t_end, dt_nu=0.05, u=0.0, T=1.0):
    groups, n = maxwellian_slabs(edges, u, T)
    mom = np.array([[nk, nk * slab_moments(g)[0], nk * slab_moments(g)[1]] for g, nk in zip(groups, n)])
    mom0 = mom.copy()
    nu = slab_loss(model, groups, n, omega)[:, 0].sum() / n.sum()   # collision frequency
    dt = dt_nu / nu
    hist = []
    steps = int(np.ceil(t_end * nu / dt_nu))
    for k in range(steps + 1):
        if k % max(1, steps // 40) == 0 or k == steps:
            tau, q = stress_heat(groups, n)
            drift = np.abs(mom - mom0) / np.maximum(np.abs(mom0), mom0[:, :1] * np.sqrt(T))
            hist.append({'t_nu': k * dt_nu, 'tau_xx_p': tau, 'q_norm': q,
                         'max_rel_drift': drift.max(0).tolist(),
                         'cons': (np.abs(mom.sum(0) - mom0.sum(0))).tolist()})
        if k == steps:
            break
        R, _ = cell_rates_tt(model, groups, n, np.asarray(edges, float), omega)
        mom = mom + dt * R
        n = mom[:, 0]
        try:
            groups = [SlabGroup(g.a, g.b, *refit(g.a, g.b, mom[i, 1] / n[i], mom[i, 2] / n[i], (g.m, g.T)))
                      for i, g in enumerate(groups)]
        except RuntimeError as err:
            return {'G': len(groups), 'dt_nu': dt_nu, 'hist': hist, 'failed_t_nu': (k + 1) * dt_nu,
                    'failed': str(err), 'groups': groups, 'n': n}
    return {'G': len(groups), 'dt_nu': dt_nu, 'hist': hist, 'groups': groups, 'n': n}


PARTITIONS = {
    'G2': [0.0],
    'G4': [-1.0, 0.0, 1.0],
    'G7': list(np.linspace(-2.5, 2.5, 6)),
    'G12': list(np.linspace(-2.75, 2.75, 11)),
    'G7_offset': list(np.linspace(-2.5, 2.5, 6) + 0.37),     # edges not symmetric about u
}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', default='w1s')
    ap.add_argument('--eps', type=float, default=None, help='truncate the TT first (teneva.truncate)')
    ap.add_argument('--t-end', type=float, default=20.0, help='rollout length in collision times')
    ap.add_argument('--rollout', nargs='*', default=['G7', 'G12'])
    a = ap.parse_args(argv)
    model = PairTT.load(a.tag)
    if a.eps is not None:
        import teneva
        d = np.load(os.path.join(RES, f'slab_pair_tt_{a.tag}.npz'), allow_pickle=True)
        cores = teneva.truncate([d[f'core{i}'] for i in range(int(d['n_cores']))], a.eps)
        model = PairTT(cores, model.omega)
    omega = model.omega
    rep = {'tag': a.tag, 'eps': a.eps, 'static': {}, 'rollout': {}}
    for name, edges in PARTITIONS.items():
        r = static(model, edges, omega)
        rep['static'][name] = r
        print(f"static {name:10s} G={r['G']:2d}  TT cell |R|/scale {np.array(r['tt_cell'])}  "
              f"exact {np.array(r['exact_cell'])}  TT own-loss max {np.array(r['tt_own_max'])}  "
              f"lightest n {r['lightest_slab_mass']:.1e}  TT {1e3 * r['tt_seconds']:.1f} ms  clamped {r['clamped']:.2f}",
              flush=True)
    for name in a.rollout:
        r = rollout(model, PARTITIONS[name], omega, a.t_end)
        groups, n = r.pop('groups'), r.pop('n')
        if 'failed' in r:
            print(f"rollout {name:5s} FAILED at t*nu {r['failed_t_nu']:.2f}: {r['failed'][:60]}", flush=True)
        else:
            # at the TT's fixed point the exact rate should be the TT error with its sign flipped
            edges = np.asarray(PARTITIONS[name], float)
            R_tt, _ = cell_rates_tt(model, groups, n, edges, omega)
            R_ex, _ = exact_rates(groups, n, edges, omega)
            L = slab_loss(model, groups, n, omega)
            own = np.stack([L[:, 0], np.sqrt(L[:, 0] * L[:, 2]), L[:, 2]], axis=1)
            r['fixed_point'] = {'tt_own': (np.abs(R_tt) / own).max(0).tolist(),
                                'exact_own': (np.abs(R_ex) / own).max(0).tolist(),
                                'tt_plus_exact_own': (np.abs(R_tt - R_ex) / own).max(0).tolist()}
            print(f"fixed point {name}: |R_tt|/own {np.array(r['fixed_point']['tt_own'])}  "
                  f"|R_exact|/own {np.array(r['fixed_point']['exact_own'])}", flush=True)
        rep['rollout'][name] = r
        for h in r['hist'][::8] + [r['hist'][-1]]:
            print(f"rollout {name:5s} t*nu {h['t_nu']:6.2f}  tau_xx/p {h['tau_xx_p']:+.2e}  q {h['q_norm']:+.2e}  "
                  f"max rel drift (n,px,e) {np.array(h['max_rel_drift'])}  cons {np.array(h['cons'])}", flush=True)
    suffix = '' if a.eps is None else f'_eps{a.eps:g}'
    path = os.path.join(RES, f'slab_pair_tt_{a.tag}{suffix}_equilibrium.json')
    with open(path, 'w') as fh:
        json.dump(rep, fh, indent=1)
    print('wrote', path)


if __name__ == '__main__':
    main()
