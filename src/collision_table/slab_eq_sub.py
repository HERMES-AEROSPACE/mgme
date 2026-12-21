"""Equilibrium subtraction for the slab gain network.

    R_sub(f) = R_nn(f) - R_nn(M[f])

M[f] is the Maxwellian with the cell's (n, u, T), split on the SAME slab
edges. The exact rate at M[f] is 0, so this removes the network's error at
equilibrium: the fixed point becomes exact by construction, and what is left
is the network's error in the slope, times the distance from equilibrium.

Three tests, each scored against the exact node values run through the same
pipeline (slab_gain_nn.cell_rates(..., exact_nodes)):

  lin      partitioned Maxwellian + eps * random slab perturbation; the
           rate error relative to the exact rate as eps -> 0. Plain diverges
           like 1/eps (equilibrium error / O(eps) rate); subtracted stays flat
           at the Jacobian error.
  fixed    rollout from a slightly perturbed Maxwellian: where it settles
           (tau_xx/p, q, slab drift vs the true partitioned Maxwellian).
  relax    the slab_gain_nn.relax cells (strongly non-equilibrium):
           trajectory error of nn and nn_sub vs exact.

    python -m src.collision_table.slab_eq_sub --tag s192 [lin fixed relax]
"""
import argparse
import os
import time

import numpy as np
from scipy import special

from . import slab_gain_nn as G
from .slab_labels import SlabGroup
from .slab_tt_equilibrium import PARTITIONS, maxwellian_slabs, refit, slab_moments, stress_heat


def cell_state(groups, n):
    """(N, u, T_axis) of a slab cell."""
    mom = np.array([[nk, nk * slab_moments(g)[0], nk * slab_moments(g)[1]] for g, nk in zip(groups, n)])
    N, P, E = mom.sum(0)
    u = P / N
    return N, u, (E / N - u * u) / 3.0


def eq_slabs(groups, n):
    """The cell's Maxwellian on the same slab edges."""
    N, u, T = cell_state(groups, n)
    s = np.sqrt(T)
    # outer slabs open to +-40 sigma: the receivers' outermost bins are open
    # (cell_rates), so the zero-rate state is the UNtruncated Maxwellian; a
    # cell's finite outer edges (shock cells reach only ~3 sigma) would make
    # M[f] a non-equilibrium state with real, nonzero rates.
    e = np.array([u - 40 * s] + [g.b for g in groups[:-1]] + [u + 40 * s])
    eg = [SlabGroup(e[k], e[k + 1], u, T) for k in range(len(groups))]
    ne = N * np.diff(special.ndtr((e - u) / s))
    return eg, ne


DELTA = {'net': None}       # Delta model (slab_delta), set by --delta


def models():
    return ('exact', 'exact_sub', 'nn', 'sub') + (('delta',) if DELTA['net'] is not None else ())


def make_rates(which, net, omega):
    nn = lambda Z, OM: G.model_nodes(net, Z, OM)
    if which == 'delta':
        from .slab_delta import delta_rates
        return lambda g, n: delta_rates(g, n, omega, DELTA['net'])
    if which == 'exact':
        return lambda g, n: G.cell_rates(g, n, omega, G.exact_nodes)
    if which == 'nn':
        return lambda g, n: G.cell_rates(g, n, omega, nn)
    if which in ('sub', 'exact_sub'):
        nf = nn if which == 'sub' else G.exact_nodes
        def f(g, n):
            R, L = G.cell_rates(g, n, omega, nf)
            eg, ne = eq_slabs(g, n)
            Re, _ = G.cell_rates(eg, ne, omega, nf)
            return R - Re, L
        return f
    raise ValueError(which)


def perturbed(edges, eps, rng, u=0.0, T=1.0):
    """Partitioned Maxwellian with each slab's (n, m, T) nudged by O(eps)."""
    groups, n = maxwellian_slabs(edges, u, T)
    r = rng.standard_normal((len(groups), 3))
    out = []
    for g, (r0, r1, r2) in zip(groups, r):
        out.append(SlabGroup(g.a, g.b, g.m + eps * r1 * np.sqrt(T), g.T * np.exp(eps * r2)))
    return out, n * np.exp(eps * r[:, 0])


def lin(tag, omega, parts, eps_list=(1e-1, 3e-2, 1e-2, 3e-3, 1e-3), n_dir=3, seed=1):
    net = G.GainNet(os.path.join(G.RES, f'gain_nn_{tag}.npz'))
    F = {w: make_rates(w, net, omega) for w in models()}
    rng = np.random.default_rng(seed)
    print(f'\n[lin] |R_model - R_exact| / |R_exact|  (max over slabs & components, each scaled by own loss); '
          f'median over {n_dir} directions')
    print(f"{'part':10s} {'eps':>7s} {'nn':>9s} {'sub':>9s} {'delta':>9s}   |R_ex|/own")
    for name in parts:
        for eps in eps_list:
            e_nn, e_sub, e_d, mag = [], [], [], []
            for _ in range(n_dir):
                g, n = perturbed(PARTITIONS[name], eps, rng)
                Rex, L = F['exact_sub'](g, n)   # reference without its own equilibrium floor
                own = G.own_scale(L)
                ref = np.abs(Rex / own).max()
                e_nn.append(np.abs((F['nn'](g, n)[0] - Rex) / own).max() / ref)
                e_sub.append(np.abs((F['sub'](g, n)[0] - Rex) / own).max() / ref)
                e_d.append(np.abs((F['delta'](g, n)[0] - Rex) / own).max() / ref if 'delta' in F else np.nan)
                mag.append(ref)
            print(f'{name:10s} {eps:7.0e} {np.median(e_nn):9.2e} {np.median(e_sub):9.2e} {np.median(e_d):9.2e}   {np.median(mag):.1e}',
                  flush=True)


def rollout(groups, n, rates, omega, t_end, dt_nu, n_out=12):
    mom = np.array([[nk, nk * slab_moments(g)[0], nk * slab_moments(g)[1]] for g, nk in zip(groups, n)])
    _, L = G.cell_rates(groups, n, omega, G.exact_nodes)
    nu = L[:, 0].sum() / n.sum()
    dt = dt_nu / nu
    steps = int(np.ceil(t_end / dt_nu))
    hist = []
    for k in range(steps + 1):
        if k % max(1, steps // n_out) == 0 or k == steps:
            tau, q = stress_heat(groups, n)
            hist.append([k * dt_nu, tau, q, *n])
        if k == steps:
            break
        R, _ = rates(groups, n)
        mom = mom + dt * R
        n = mom[:, 0]
        groups = [SlabGroup(g.a, g.b, *refit(g.a, g.b, mom[i, 1] / n[i], mom[i, 2] / n[i], (g.m, g.T)))
                  for i, g in enumerate(groups)]
    return np.array(hist), groups, n


def fixed(tag, omega, parts, eps=3e-2, t_end=8.0, dt_nu=0.05, seed=2):
    net = G.GainNet(os.path.join(G.RES, f'gain_nn_{tag}.npz'))
    rng = np.random.default_rng(seed)
    print(f'\n[fixed] rollout from Maxwellian + {eps:g} perturbation to t*nu={t_end}: final state vs the '
          f'true partitioned Maxwellian of the same (n, u, T)')
    print(f"{'part':10s} {'model':9s} {'tau_xx/p':>10s} {'q':>10s} {'max dn/n':>9s}  sec")
    for name in parts:
        g0, n0 = perturbed(PARTITIONS[name], eps, rng)
        for w in models():
            t0 = time.perf_counter()
            h, g, n = rollout(g0, n0, make_rates(w, net, omega), omega, t_end, dt_nu)
            eg, ne = eq_slabs(g, n)
            dn = np.abs(n - ne) / ne
            print(f'{name:10s} {w:9s} {h[-1, 1]:+10.1e} {h[-1, 2]:+10.1e} {dn.max():9.1e}  {time.perf_counter() - t0:.0f}',
                  flush=True)


def relax(tag, omega, t_end=4.0, dt_nu=0.05):
    from joblib import Parallel, delayed
    cells = relax_cells()
    jobs = [(c, w) for c in cells for w in models()]
    dtag = DELTA.get('tag')
    out = Parallel(n_jobs=len(jobs))(delayed(_relax_job)(tag, omega, c, w, *cells[c], t_end, dt_nu, dtag) for c, w in jobs)
    R = {(c, w): h for c, w, h in out}
    print(f'\n[relax] omega={omega}, trajectory error vs exact over t*nu in [0, {t_end}] '
          f'(final value: error of the fixed point)')
    print(f"{'case':10s} {'model':9s} {'max|dtau|/|tau0|':>16s} {'final dtau':>10s} {'max|dq|':>9s} {'final dq':>9s} "
          f"{'max dn/n':>9s} {'final dn/n':>10s}")
    for c in cells:
        he = R[(c, 'exact')]
        if isinstance(he, str):
            print(f'{c:10s} exact FAILED {he[:60]}'); continue
        tau0 = abs(he[0, 1])
        for w in models()[1:]:
            h = R[(c, w)]
            if isinstance(h, str):
                print(f'{c:10s} {w:9s} FAILED {h[:60]}'); continue
            dtau = np.abs(h[:, 1] - he[:, 1]); dq = np.abs(h[:, 2] - he[:, 2])
            dn = np.abs(h[:, 3:] - he[:, 3:]) / np.maximum(he[:, 3:], 1e-300)
            print(f'{c:10s} {w:9s} {dtau.max() / tau0:16.1e} {dtau[-1]:10.1e} {dq.max():9.1e} {dq[-1]:9.1e} '
                  f'{dn.max():9.1e} {dn[-1].max():10.1e}', flush=True)
    np.savez(os.path.join(G.RES, f'gain_nn_{tag}{"_" + dtag if dtag else ""}_eqsub_relax_w{omega}.npz'),
             **{f'{c}_{w}': h for (c, w), h in R.items() if not isinstance(h, str)})


def relax_cells():
    """The constructed bimodal cells of slab_gain_nn.relax plus the 4 most
    anisotropic held-out shock cells."""
    D = np.load(os.path.join(G.RES, 'slab_train_w1_bench.npz')); D = {k: D[k] for k in D.files}
    g0 = D['cell_g0']
    aniso = []
    for ci in range(g0.size - 1):
        if D['cell_src'][ci] != 0:
            continue
        gs = [SlabGroup(D['grp_a'][g], D['grp_b'][g], D['grp_m'][g], D['grp_T'][g]) for g in range(g0[ci], g0[ci + 1])]
        nn_ = D['grp_n'][g0[ci]:g0[ci + 1]].copy()
        aniso.append((abs(stress_heat(gs, nn_)[0]), ci, gs, nn_))
    cells = {f'shock{a[1]}': (a[2], a[3]) for a in sorted(aniso, key=lambda a: -a[0])[:4]}
    cells['beams12'] = G._mix_slabs(np.linspace(-3, 3, 11), [(0.5, -1.5, 0.3), (0.5, 1.5, 0.3)])
    cells['ms7'] = G._mix_slabs(np.linspace(-2.5, 3.5, 6), [(0.5, 2.0, 0.25), (0.5, 0.0, 1.0)])
    return cells


def _relax_job(tag, omega, c, w, groups, n, t_end, dt_nu, dtag=None):
    net = G.GainNet(os.path.join(G.RES, f'gain_nn_{tag}.npz'))
    if dtag:
        set_delta(dtag)
    try:
        h, _, _ = rollout(groups, n, make_rates(w, net, omega), omega, t_end, dt_nu, n_out=40)
    except RuntimeError as e:
        h = str(e)
    return c, w, h


def set_delta(dtag):
    DELTA['net'] = G.GainNet(os.path.join(G.RES, f'gain_nn_{dtag}.npz'))
    DELTA['tag'] = dtag


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--delta', default=None, help='also test this slab_delta model (gain_nn_<tag>.npz)')
    ap.add_argument('tests', nargs='*', default=['lin', 'fixed', 'relax'])
    ap.add_argument('--tag', default='s192')
    ap.add_argument('--omega', type=float, default=0.7)
    ap.add_argument('--parts', default='G2,G4,G7,G12,G7_offset')
    a = ap.parse_args(argv)
    parts = a.parts.split(',')
    if a.delta:
        set_delta(a.delta)
    if 'lin' in a.tests:
        lin(a.tag, a.omega, parts)
    if 'fixed' in a.tests:
        fixed(a.tag, a.omega, parts)
    if 'relax' in a.tests:
        relax(a.tag, a.omega)


if __name__ == '__main__':
    main()
