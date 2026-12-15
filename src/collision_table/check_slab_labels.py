"""Validate slab_labels.pair_labels against independent oracles and collide().

    python -m src.collision_table.check_slab_labels [--quick]

A. omega = 1: the Bobylev Fourier oracle (gain) plus the closed-form loss.
B. omega in {0.5, 0.7, 0.81}: brute-force Monte Carlo of the definition.
C. Production gap: unit-density group pairs from a Ma3 7g shock snapshot
   (simulation_data_7g/Ma3), integrated into each target group of the
   partition, against collide_pair. collide_pair is the shock's collide()
   restricted to one pair: discrete n_fine^3 midpoint nodes, a finite vy/vz
   box and the velocity clamp. This is the gap between the continuous labels
   and what the code computes now, not a check of the labels.

Writes results/slab_labels_check.json.
"""
import argparse
import glob
import json
import os
import time

import numpy as np

from .slab_labels import SlabGroup, pair_labels
from .slab_oracles import bobylev_pair_labels, mc_pair_labels

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))

SYNTH = {
    'disjoint':      (SlabGroup(-1.0, 0.5, -0.3, 0.8), SlabGroup(0.5, 3.0, 1.8, 0.4)),
    'far_tails':     (SlabGroup(2.0, 3.0, -1.0, 0.3), SlabGroup(-3.0, -2.0, 1.0, 0.5)),
    'self':          (SlabGroup(-1.0, 1.0, 0.2, 1.0), SlabGroup(-1.0, 1.0, 0.2, 1.0)),
    'overlap_hot':   (SlabGroup(-2.0, 2.0, 0.0, 2.0), SlabGroup(-0.5, 0.5, 0.3, 0.2)),
}
XQ = np.linspace(-6.0, 7.0, 53)


def rel_err(a, b, scale):
    return (np.abs(a - b).max(axis=1) / scale).tolist()


def part_a(k_max):
    out = {}
    for name, (gb, gc) in SYNTH.items():
        t = time.time()
        L = pair_labels(gb, gc, 1.0, XQ)
        B = bobylev_pair_labels(gb, gc, XQ, k_max=k_max)
        sc = np.abs(L['loss']).max(axis=1)
        out[name] = {'gain': rel_err(L['gain'], B['gain'], sc), 'loss': rel_err(L['loss'], B['loss'], sc),
                     'seconds': time.time() - t}
        print(f"A {name:12s} rel err gain {np.max(out[name]['gain']):.1e}  loss {np.max(out[name]['loss']):.1e}")
    return out


def part_b(n_samples):
    out = {}
    for omega in (0.5, 0.7, 0.81):
        for name, (gb, gc) in SYNTH.items():
            L = pair_labels(gb, gc, omega, XQ)
            M = mc_pair_labels(gb, gc, omega, XQ, n_samples=n_samples, batch=10**6, seed=7)
            se = M['net_se']
            sc = np.abs(L['loss']).max(axis=1, keepdims=True)
            # Floor: where the net is ~0 by conservation (far right) or MC has
            # no samples (far left), its standard error is round-off, not noise.
            live = se > 1e-6 * sc
            z = (np.abs(L['net'] - M['net']) / np.maximum(se, 1e-6 * sc))[live]
            out[f'{name}_w{omega}'] = {'max_z': float(z.max()), 'rms_z': float(np.sqrt(np.mean(z ** 2))),
                                       'max_se_rel': float((se / sc).max())}
            print(f"B w={omega} {name:12s} |z| max {z.max():.2f} rms {np.sqrt(np.mean(z**2)):.2f}"
                  f"  (MC se/scale <= {(se / sc).max():.1e})")
    return out


def part_c(n_coll, n_pairs_max):
    from numba import njit  # noqa: F401  (collide_pair is compiled)
    from ..physics.maxent_batch import fit_cells_analytic
    from .pair_oracle import collide_pair
    from .shock_pair import DOM, N_FINE, N_SIGMA, OMEGA, RHO_FLOOR, SIGMA_HAT, ALPHA, KEEP
    from ..shock_helper import generate_regular_samples

    d = os.path.join(ROOT, 'simulation_data_7g', 'Ma3')
    f = sorted(glob.glob(os.path.join(d, 'U*.npy')), key=lambda p: int(p.split('U')[-1][:-4]))[-1]
    U = np.load(f)
    bounds = np.load(f.replace(os.sep + 'U', os.sep + 'bounds'))
    G = len(bounds)
    rho = U[:, :, 0].sum(axis=1)
    cell = int(np.argmin(np.abs((rho - rho.min()) / (rho.max() - rho.min()) - 0.5)))   # shock centre
    Uc = U[cell] / np.maximum(U[cell, :, 0:1], 1e-300)                                  # unit densities
    lam, ok = fit_cells_analytic(Uc[None], np.zeros((1, G, 5)), bounds, RHO_FLOOR, N_SIGMA)
    lam, ok = lam[0], ok[0]
    groups = {g: SlabGroup.from_lam(lam[g], bounds[g, 0], bounds[g, 1]) for g in range(G) if ok[g]}
    w, nv, _, x, y, z, off = generate_regular_samples(Uc, G, bounds, lam, ok, N_SIGMA, N_FINE)
    edges = np.concatenate([[-60.0], bounds[1:, 0], [60.0]])        # clamp sends outliers to the edge groups
    out = {'snapshot': os.path.relpath(f, ROOT), 'cell': cell, 'omega': OMEGA, 'n_coll': n_coll,
           'groups': {int(g): [gr.a, gr.b, gr.m, gr.T] for g, gr in groups.items()}, 'pairs': {}}
    print(f"C {out['snapshot']} cell {cell}, omega={OMEGA}, fitted groups {sorted(groups)}")
    for g, gr in groups.items():
        print(f"   g{g}: moments(cont) {np.round(gr.moments()[[1, 4]], 4)}  vs U {np.round(Uc[g, [1, 4]], 4)}")
    ids = sorted(groups)
    pairs = [(b, c) for i, b in enumerate(ids) for c in ids[i:]][:n_pairs_max]
    sl = lambda g: slice(off[g], off[g + 1])
    for b, c in pairs:
        r = collide_pair(x[sl(b)], y[sl(b)], z[sl(b)], w[sl(b)], x[sl(c)], y[sl(c)], z[sl(c)], w[sl(c)],
                         b, c, bounds, G, n_coll, *DOM, SIGMA_HAT, OMEGA, ALPHA).T[:, KEEP]   # (G, 3)
        L = pair_labels(groups[b], groups[c], OMEGA, edges)['net']                             # (3, G+1)
        pred = (SIGMA_HAT * (0.5 if b == c else 1.0) * np.diff(L, axis=1)).T                   # (G, 3)
        scale = np.abs(pred).max(axis=0)
        rel = (np.abs(pred - r).max(axis=0) / scale).tolist()
        out['pairs'][f'{b},{c}'] = {'rel_err_n_px_e': rel}
        print(f"   pair ({b},{c}): max |collide - label| / scale  n {rel[0]:.1e}  px {rel[1]:.1e}  e {rel[2]:.1e}")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--quick', action='store_true')
    a = ap.parse_args(argv)
    res = {'A_bobylev_w1': part_a(100.0 if a.quick else 200.0),
           'B_monte_carlo': part_b(2 * 10**6 if a.quick else 2 * 10**7),
           'C_collide_gap': part_c(4 * 10**5 if a.quick else 10**7, 4 if a.quick else 100)}
    path = os.path.join(HERE, 'results', 'slab_labels_check.json')
    with open(path, 'w') as fh:
        json.dump(res, fh, indent=1)
    print('wrote', os.path.relpath(path, ROOT))


if __name__ == '__main__':
    main()
