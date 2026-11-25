"""Time the Monte Carlo collision kernel against group count and n_coll.

QUESTION
--------
Would a tabulated group-group collision operator be FASTER than collide()?
The break-even is  n_coll_needed * cost_per_collision  vs
pairs_evaluated * cost_per_pair,  so the first number to pin down is the real
cost per collision, and how it scales with the number of groups G.

WHAT IS MEASURED
----------------
Uniform octree on the BKW initial condition, force-split to 8^L leaves
(L = 0..4 -> 1, 8, 64, 512, 4096 groups), at the shipped MASTER_GRID spacing.
Uniform trees rather than the KL ladder so group count is the only thing that
changes; the total sample-node count stays ~fixed because every leaf draws
midpoint nodes at the same spacing.

For each tree:
  * collide() at several n_coll -> time per collision, plus the fixed setup
    cost (np.where/cumsum over all nodes) measured at a tiny n_coll
  * collide_fast() (fast_lookup.py), identical except find_group is an O(1)
    cell-map lookup -> the difference is what the O(G) box scan costs.
    Checked to return the same moments under the same seed.
  * a few real relaxation steps, split into flatten / collide / refit, so
    collide's share of a whole step is on the table too -- a faster
    collision operator only matters if collisions dominate the step.

USAGE
-----
    python3 -m src.collision_table.time_collide
    python3 -m src.collision_table.time_collide --levels 0 1 2 --n-coll 20000 200000

Timings are wall clock on a possibly shared machine: medians over --repeats,
and the minimum is reported alongside as the least-contended estimate.
"""
import argparse
import csv
import os
import time

import numpy as np

from ..amr import fit_maxent_weights, mu_is_realizable
from ..config_0d import COLLISION_PARAMS
from ..physics import initial_conditions as IC
from ..physics.collide import collide, seed_collide
from ..scripts.validate_0d import DOMAIN, KEY_TYPE, build_tree
from .fast_lookup import build_cell_map, collide_fast

RESULTS_DIR = os.path.join(os.path.dirname(__file__), 'results')

OMEGA = COLLISION_PARAMS['omega']
ALPHA = COLLISION_PARAMS['alpha']
DT = COLLISION_PARAMS['dt']
LO = DOMAIN[:, 0]
HI = DOMAIN[:, 1]


def flatten(root):
    """The arrays the driver hands collide(): all-leaf bounds, active samples."""
    leaves = root.get_leaves()
    bounds_list = np.array([[l.xbounds[0], l.xbounds[1],
                             l.ybounds[0], l.ybounds[1],
                             l.zbounds[0], l.zbounds[1]] for l in leaves])
    active = [l for l in leaves if not l.is_empty]
    x = np.concatenate([l.x_s for l in active])
    y = np.concatenate([l.y_s for l in active])
    z = np.concatenate([l.z_s for l in active])
    w = np.concatenate([l.w for l in active])
    return leaves, bounds_list, x, y, z, w


def run_prod(state, n_coll):
    _, bounds_list, x, y, z, w = state
    return collide(x, y, z, w, len(w), bounds_list, len(bounds_list), n_coll,
                   LO[0], HI[0], LO[1], HI[1], LO[2], HI[2], KEY_TYPE, 1.0,
                   OMEGA, ALPHA)


def run_fast(state, cell_map, h, n_coll):
    _, bounds_list, x, y, z, w = state
    return collide_fast(x, y, z, w, len(w), cell_map, h, len(bounds_list), n_coll,
                        LO[0], HI[0], LO[1], HI[1], LO[2], HI[2], 1.0,
                        OMEGA, ALPHA)


def timed(fn, repeats):
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts)), float(np.min(ts))


def step_breakdown(root, n_coll, n_steps):
    """Real collide -> Euler -> refit steps (validate_0d.relax, minus bookkeeping)."""
    t_flat = t_coll = t_fit = 0.0
    for _ in range(n_steps):
        t0 = time.perf_counter()
        state = flatten(root)
        t1 = time.perf_counter()
        coll = np.array(run_prod(state, n_coll))
        t2 = time.perf_counter()
        leaves = state[0]
        for i, leaf in enumerate(leaves):
            leaf.mu = leaf.mu + DT * coll[:, i]
        for leaf in leaves:
            if leaf.is_empty:
                if leaf.mu[0] >= leaf.n_threshold:
                    leaf.reactivate(current_t=0)
                continue
            res = fit_maxent_weights(leaf.mu, leaf.xbounds, leaf.ybounds,
                                     leaf.zbounds, leaf.lam)
            if res is None:
                res = fit_maxent_weights(leaf.mu, leaf.xbounds, leaf.ybounds,
                                         leaf.zbounds, np.zeros(5))
            if res is None:
                if not mu_is_realizable(leaf.mu, leaf.n_threshold):
                    leaf.is_empty = True
                continue
            leaf.w, leaf.lam, leaf.x_s, leaf.y_s, leaf.z_s = res
        t3 = time.perf_counter()
        t_flat += t1 - t0
        t_coll += t2 - t1
        t_fit += t3 - t2
    return t_flat / n_steps, t_coll / n_steps, t_fit / n_steps


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--levels', type=int, nargs='+', default=[0, 1, 2, 3, 4],
                    help='octree force-split levels; G = 8**level')
    ap.add_argument('--n-coll', type=int, nargs='+', default=[20000, 200000, 1000000])
    ap.add_argument('--repeats', type=int, default=3)
    ap.add_argument('--steps', type=int, default=3,
                    help='real relaxation steps for the flatten/collide/refit split')
    args = ap.parse_args(argv)

    f0 = IC.get_initial_condition('bkw')

    # JIT both kernels once on a tiny tree so compile time never lands in a timing.
    warm = flatten(build_tree(f0, refine=False, force_levels=1))
    cmap, h = build_cell_map(warm[1], LO, HI)
    run_prod(warm, 100)
    run_fast(warm, cmap, h, 100)

    rows = []
    n_prod = COLLISION_PARAMS['n_coll']
    for level in args.levels:
        root = build_tree(f0, refine=False, force_levels=level)
        state = flatten(root)
        G = len(state[1])
        n_active = sum(not l.is_empty for l in state[0])
        N = len(state[5])
        cmap, h = build_cell_map(state[1], LO, HI)

        # Same seed -> same pairs and angles -> both kernels must agree.
        seed_collide(0)
        a = np.array(run_prod(state, 50000))
        seed_collide(0)
        b = np.array(run_fast(state, cmap, h, 50000))
        agree = float(np.max(np.abs(a - b)) / max(np.max(np.abs(a)), 1e-300))

        setup_med, _ = timed(lambda: run_prod(state, 10), args.repeats)
        print(f'\nG={G:5d}  active={n_active:5d}  nodes={N}  '
              f'setup={setup_med*1e3:.2f} ms  fast-vs-prod max rel diff={agree:.1e}')

        for n_coll in args.n_coll:
            p_med, p_min = timed(lambda: run_prod(state, n_coll), args.repeats)
            f_med, f_min = timed(lambda: run_fast(state, cmap, h, n_coll), args.repeats)
            per_p = (p_med - setup_med) / n_coll * 1e9
            per_f = (f_med - setup_med) / n_coll * 1e9
            print(f'  n_coll={n_coll:8d}  collide {p_med*1e3:9.1f} ms '
                  f'({per_p:7.1f} ns/coll)   fast {f_med*1e3:9.1f} ms '
                  f'({per_f:6.1f} ns/coll)   speedup {p_med/f_med:5.1f}x')
            rows.append(dict(G=G, active=n_active, nodes=N, n_coll=n_coll,
                             setup_ms=setup_med * 1e3,
                             collide_ms=p_med * 1e3, collide_min_ms=p_min * 1e3,
                             fast_ms=f_med * 1e3, fast_min_ms=f_min * 1e3,
                             ns_per_coll=per_p, ns_per_coll_fast=per_f,
                             agree=agree))

        t_flat, t_coll, t_fit = step_breakdown(root, n_prod, args.steps)
        tot = t_flat + t_coll + t_fit
        print(f'  step @ n_coll={n_prod}: flatten {t_flat*1e3:.1f} ms  '
              f'collide {t_coll*1e3:.1f} ms ({100*t_coll/tot:.0f}%)  '
              f'refit {t_fit*1e3:.1f} ms ({100*t_fit/tot:.0f}%)')
        for r in rows:
            if r['G'] == G:
                r.update(step_flatten_ms=t_flat * 1e3, step_collide_ms=t_coll * 1e3,
                         step_refit_ms=t_fit * 1e3)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, 'collide_timing.csv')
    with open(path, 'w', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f'\nwrote {path}')


if __name__ == '__main__':
    main()
