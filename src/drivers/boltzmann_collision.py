import os
import numpy as np
from ..config_0d import (
    VELOCITY_SPACE,
    MASTER_GRID,
    AMR,
    COLLISION_PARAMS,
    INITIAL_CONDITION,
    INITIAL_CONDITION_PARAMS,
)
from ..amr import (VelocityGroup, initial_refine, fit_maxent_weights,
                   mu_is_realizable)
from ..physics.grid import calculate_velocity_grid
from ..physics.collide import collide, seed_collide
from ..physics.initial_conditions import get_initial_condition
from ..banner import print_banner
from numba import types


DATA_DIR = 'simulation_data_0d'


def dump_leaves(root, t):
    """Per-step record for the cplot post-processor: each non-empty leaf
    contributes [xlo, xhi, ylo, yhi, zlo, zhi, mu0..mu4]. is_empty leaves
    are skipped — they're not used in the marginal/entropy reconstruction."""
    rows = []
    for leaf in root.get_leaves():
        if leaf.is_empty or leaf.mu[0] <= 0:
            continue
        rows.append([leaf.xbounds[0], leaf.xbounds[1],
                     leaf.ybounds[0], leaf.ybounds[1],
                     leaf.zbounds[0], leaf.zbounds[1],
                     leaf.mu[0], leaf.mu[1], leaf.mu[2], leaf.mu[3], leaf.mu[4]])
    np.save(os.path.join(DATA_DIR, f'leaves_{t:04d}.npy'),
            np.array(rows, dtype=np.float64))


def run_simulation():
    print_banner()
    key_type = types.UniTuple(types.int64, 2)
    
    # Velocity-space grid. Used ONLY to evaluate f0 during initial_refine and
    # to supply the clamp bounds below -- f itself is never stored on it. The
    # per-leaf sample spacing comes from MASTER_GRID, not from this grid.
    cx_vec, cy_vec, cz_vec, cx, cy, cz = calculate_velocity_grid(VELOCITY_SPACE)

    CX_LB = cx_vec[0];  CX_UB = cx_vec[-1]
    CY_LB = cy_vec[0];  CY_UB = cy_vec[-1]
    CZ_LB = cz_vec[0];  CZ_UB = cz_vec[-1]

    # collide() clamps post-collision velocities into [CX_LB, CX_UB] etc before
    # looking up the destination group, so these MUST be the same box the AMR
    # root covers. If VELOCITY_SPACE were the wider of the two, a clamped
    # velocity could land outside every leaf and find_group's fallback would
    # dump its moments into leaf 0.
    if not np.allclose([[CX_LB, CX_UB], [CY_LB, CY_UB], [CZ_LB, CZ_UB]],
                       np.array(MASTER_GRID['bounds'], dtype=float)):
        raise ValueError(
            'VELOCITY_SPACE ranges and MASTER_GRID bounds must describe the '
            f'same box: got {[(CX_LB, CX_UB), (CY_LB, CY_UB), (CZ_LB, CZ_UB)]} '
            f"vs {MASTER_GRID['bounds']}")

    n_coll = COLLISION_PARAMS['n_coll']
    omega = COLLISION_PARAMS['omega']
    alpha = COLLISION_PARAMS['alpha']
    # 0-D uses the σ_T * g = 1 simplification for BKW comparison.
    # The physical value would be: 1/gamma_omega * (1 / m_r)**(0.5 - omega).
    sigma_coeff_hat = 1.0

    # Seed collide()'s RNG before any collision is drawn. numba holds its own
    # random state, so this has to go through the njit seeder — see
    # physics.collide.seed_collide. None = leave nondeterministic.
    seed = COLLISION_PARAMS.get('seed')
    if seed is not None:
        seed_collide(seed)
        print(f'collide RNG seeded with {seed} (reproducible run)')
    else:
        print('collide RNG unseeded (nondeterministic run)')

    MAX_DEPTH = AMR['max_depth']       # 0 = no splitting, 1 = one split etc.
    KL_THRESHOLD = AMR['KL_threshold']
    KL_ACCUM_THRESHOLD = AMR['KL_accum_threshold']
    MIN_LIFETIME         = AMR['min_lifetime']    # minimum steps before coarsening allowed

    # Initial distribution function — selected by name in config_0d, not by
    # commenting lines in and out, so a run's IC is recoverable from its config
    # and the pytest suite / validate_0d.py can instantiate the same one.
    f0 = get_initial_condition(INITIAL_CONDITION, **INITIAL_CONDITION_PARAMS)
    print(f'initial condition: {INITIAL_CONDITION} {INITIAL_CONDITION_PARAMS or ""}')

    # Initialize the shared master sample grid before any leaves are built.
    VelocityGroup.set_master_grid(MASTER_GRID)

    # Create the root node of the AMR tree. Bounds come from MASTER_GRID rather
    # than a literal: the root box must coincide with the master sample grid's
    # extent, or leaves near the edge get sample nodes the grid never defined.
    root_bounds = np.array(MASTER_GRID['bounds'], dtype=float)
    root = VelocityGroup(bounds=root_bounds, depth=0,
                         max_depth=MAX_DEPTH, split_axes=AMR['split_axes'],
                         split_mode=AMR.get('split_mode', 'binary'))
    
    print('Running AMR to get initial groups...\n')
    # The alternative to initial_refine was a hand-specified partition read
    # from config_0d.GROUP_PARAMS (custom_groups). That helper no longer
    # exists and nothing live reads config_0d.GROUP_PARAMS any more, so the
    # only way to get a non-adaptive partition now is VelocityGroup.split /
    # split_at directly -- which is what validate_0d.build_tree(force_levels=)
    # does for the equilibrium case.
    initial_refine(root, f0, cx, cy, cz, cx_vec, cy_vec, cz_vec, KL_THRESHOLD, MAX_DEPTH+1)

    os.makedirs(DATA_DIR, exist_ok=True)

    # MAIN SIMULATION LOOP.
    for t in range(0, COLLISION_PARAMS['n_t']):
        # Snapshot the current tree for cplot post-processing. Done at the
        # *start* of step t so that step 0 captures the initial condition
        # and step n_t-1 captures the state going into the final collision.
        dump_leaves(root, t)

        # ------------------------- BEGIN COLLISION ROUTINE ----------------------------
        leaves   = root.get_leaves()
        n_groups = len(leaves)

        # bounds_list covers ALL leaves (including is_empty) so that
        # find_group() inside collide() can route post-collision velocities
        # into empty octants. If an empty leaf is omitted, its octant
        # becomes an absorption hole: find_group falls back to leaf 0 and
        # corrupts its moments within a few steps. Sample arrays are still
        # built only from non-empty leaves — empty leaves contribute zero
        # weight and never get picked as collision partners. After collide,
        # any post-collision gain landing in an empty leaf accumulates into
        # its mu and the existing reactivate() branch handles it once
        # mu[0] >= n_threshold.
        bounds_list = np.array([
            [leaf.xbounds[0], leaf.xbounds[1],
             leaf.ybounds[0], leaf.ybounds[1],
             leaf.zbounds[0], leaf.zbounds[1]]
            for leaf in leaves
        ])

        active_leaves = [leaf for leaf in leaves if not leaf.is_empty]
        n_total  = sum(len(leaf.x_s) for leaf in active_leaves)
        x_flat   = np.zeros(n_total)
        y_flat   = np.zeros(n_total)
        z_flat   = np.zeros(n_total)
        w_flat   = np.zeros(n_total)
        offset   = 0
        for leaf in active_leaves:
            n = len(leaf.x_s)
            x_flat[offset:offset + n] = leaf.x_s
            y_flat[offset:offset + n] = leaf.y_s
            z_flat[offset:offset + n] = leaf.z_s
            w_flat[offset:offset + n] = leaf.w
            offset += n

        if t % 10 == 0:
            print(f'Time step: {t}   groups: {n_groups}')

        # Run collision step.
        coll = collide(
            x_flat, y_flat, z_flat, w_flat,
            len(w_flat),
            bounds_list, n_groups, n_coll,
            CX_LB, CX_UB, CY_LB, CY_UB, CZ_LB, CZ_UB,
            key_type, sigma_coeff_hat, omega, alpha
        )

        # ── update moments, refit weights, update shadows ───────────────────
        coll_arr = np.array(coll)
        dt_step  = COLLISION_PARAMS['dt']
        # Global mu-norm is the denominator for every leaf's rate signal,
        # so the noise floor is uniform across leaves of any size. Computed
        # against pre-update moments since coll is the dt=0 RHS estimate.
        # Iterate over ALL leaves: bounds_list now covers the full domain,
        # so coll_arr[:, i] aligns with leaves[i] (not active_leaves[i]).
        # Empty leaves accumulate gain too — reactivation is handled below.
        mu_total_norm = np.linalg.norm(sum(leaf.mu for leaf in leaves))
        for i, leaf in enumerate(leaves):
            coll_vec = coll_arr[:, i]
            leaf.mu += dt_step * coll_vec
            leaf.update_rate(coll_vec, dt_step, mu_total_norm)

        for i, leaf in enumerate(leaves):
            if leaf.is_empty:
                if leaf.mu[0] >= leaf.n_threshold:
                    leaf.reactivate(current_t=t)
                continue  # skip fit/shadow/h2 until reactivated

            # Refit weights and update shadows.
            result = fit_maxent_weights(leaf.mu, leaf.xbounds, leaf.ybounds, leaf.zbounds, leaf.lam)
            if result is None:
                # Retry COLD before treating this as a failure. The warm start
                # is the leaf's own lam, which is normally the best guess, but
                # after a large move in the leaf's moments it can sit far from
                # the new optimum and Newton diverges from there while zeros
                # converge. merge_children warm-starts from zeros for exactly
                # this reason. Not retrying makes it self-sustaining, since the
                # stale lam is also next step's warm start — one leaf stuck
                # that way (mass 1.7e-4) put the reconstructed energy 8e-4
                # below the exactly-conserved sum(mu).
                result = fit_maxent_weights(leaf.mu, leaf.xbounds, leaf.ybounds,
                                            leaf.zbounds, np.zeros(5))
            if result is None:
                if not mu_is_realizable(leaf.mu, leaf.n_threshold):
                    # mu is outside the realizable set (starved tail leaf
                    # driven to negative mass or negative T by MC noise on
                    # the Euler update), so the fit can never succeed and
                    # the failure is PERMANENT. Freezing the previous w here
                    # leaves it counting mass mu no longer has, forever —
                    # see mu_is_realizable for the ~1% reconstructed-energy
                    # drift that caused. Mark empty instead: mu still carries
                    # the mass, bounds_list still covers the box for collide,
                    # and reactivate() picks the leaf back up if it refills.
                    leaf.is_empty = True
                    continue
                # Feasible mu, Newton just didn't converge — e.g. the mean
                # drifted near a wall. Transient: keep the previous w/lam so
                # the mass stays visible to the entropy/marginal sums, and
                # try again next step.
                continue

            leaf.w, leaf.lam, leaf.x_s, leaf.y_s, leaf.z_s = result

            # Drift signal for split decision
            leaf.accumulate_kl()

        # --- Refinement check ---
        # Octree: each split halves all 3 axes (1->8 children).
        # Binary: single axis per leaf, cycled by depth via split_axes —
        # adaptive axis pick only happens at initial_refine.
        for leaf in list(root.get_leaves()):
            if leaf.is_empty:
                continue

            if (leaf.kl_accum > KL_ACCUM_THRESHOLD and
                    leaf.rate_ema > AMR['rate_split_threshold']):
                if leaf.split_mode == 'octree':
                    if leaf.can_split():
                        print(f't={t}: octree-splitting depth={leaf.depth} '
                              f'bounds=(x={leaf.xbounds},y={leaf.ybounds},z={leaf.zbounds}), '
                              f'KL={leaf.kl_accum:.4f}, rate={leaf.rate_ema:.4f}')
                        leaf.split(t)
                    else:
                        print(f't={t}: cannot split depth={leaf.depth} '
                              f'KL={leaf.kl_accum:.4f}, '
                              f'reason={leaf.split_block_reason()}')
                else:
                    if leaf.can_split(leaf.split_dim):
                        print(f't={t}: splitting depth={leaf.depth} axis={leaf.split_dim} '
                              f'bounds=(x={leaf.xbounds},y={leaf.ybounds},z={leaf.zbounds}), '
                              f'KL={leaf.kl_accum:.4f}, rate={leaf.rate_ema:.4f}')
                        leaf.split(t)
                    else:
                        print(f't={t}: cannot split depth={leaf.depth} axis={leaf.split_dim} '
                              f'KL={leaf.kl_accum:.4f}, '
                              f'reason={leaf.split_block_reason(leaf.split_dim)}')

        # --- Coarsen check (rate-based + structure-based) ---
        # Merge a sibling group when ALL children's smoothed rate-of-change
        # has dropped below the coarsen threshold AND the resulting Maxent
        # entropy increase is below the structure threshold (i.e. the
        # children weren't capturing structure the parent box can't
        # represent — important during smooth but non-Maxwellian phases
        # like BKW relaxation, where the rate criterion alone would
        # prematurely coarsen and inflate the entropy display).
        rate_threshold = AMR['rate_coarsen_threshold']
        expected_children = 8 if AMR.get('split_mode', 'binary') == 'octree' else 2
        # From mu, so empty leaves still count: they hold mass, and a family's
        # share of the tree is what sets the moment cost of merging it.
        n_total = sum(float(l.mu[0]) for l in root.get_leaves()
                      if l.mu is not None)
        checked_parents = set()
        for leaf in list(root.get_leaves()):
            if leaf.parent is None:
                continue

            parent = leaf.parent
            if id(parent) in checked_parents:
                continue
            checked_parents.add(id(parent))

            if parent.is_leaf() or len(parent.children) != expected_children:
                continue

            children = parent.children
            if not all(c.is_leaf() for c in children):
                continue
            if not all(c.can_coarsen(t) for c in children):
                continue

            # Merge once all siblings are quiet, including is_empty ones —
            # they get update_rate every step (so rate_ema is meaningful)
            # and a stuck-empty corner (Maxent fit fails on its tiny box)
            # would otherwise block this group from ever coarsening. Their
            # mu still gets summed into the merged parent (mass conserved),
            # and the parent's larger box almost always fits cleanly.
            if all(c.rate_ema < rate_threshold for c in children):
                dS = parent.coarsen_info_loss()
                # One decision function, shared with validate_0d.coarsen_pass
                # so the tested criterion and the run criterion cannot drift.
                # Which quantity gets compared is AMR['coarsen_criterion'].
                allow, score, threshold = parent.coarsen_allowed(
                    dS, n_coll, n_total)
                if not allow:
                    # Structure veto: children captured non-Maxwellian
                    # detail that the parent box would lose. Wait.
                    continue
                rates_str = ', '.join(f'{c.rate_ema:.4f}' for c in children)
                print(f't={t}: coarsening {len(children)} children -> '
                      f'(x={parent.xbounds},y={parent.ybounds},z={parent.zbounds}), '
                      f'rates=[{rates_str}], dS={dS:.5f}, '
                      f'score={score:.3e} (thr {threshold:.3e})')
                      
                parent.merge_children(current_t=t)


if __name__ == '__main__':
    run_simulation()
