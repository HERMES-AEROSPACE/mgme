"""Smoke + invariant tests for the 0-D homogeneous relaxation path.

Covers what nothing else did: the 0-D driver's tree/collide/refit cycle,
the per-leaf midpoint sample grid, and RNG reproducibility. The shock tests
exercise VelocityGroup incidentally, but none of them touch initial_refine,
collide's conservation, or _axis_grid_for_leaf's midpoint contract.

The dynamics tests deliberately run on a COARSER master grid and a smaller
n_coll than config_0d ships, purely for speed — every invariant asserted
here (collision conservation, moment conservation, fit exactness) is exact
independent of resolution, so nothing is weakened by that.

NOTE: VelocityGroup.set_master_grid / set_amr_config set CLASS-level global
state. Every test here sets it explicitly rather than relying on import
order, because the shock tests set it to different values in the same
pytest session.
"""
import numpy as np
import pytest
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from numba import types

from src.config_0d import AMR, COLLISION_PARAMS, MASTER_GRID
from src.amr import VelocityGroup, fit_maxent_weights, initial_refine
from src.amr.group import _axis_grid_for_leaf
from src.physics.grid import calculate_velocity_grid
from src.physics.collide import collide, seed_collide

KEY_TYPE = types.UniTuple(types.int64, 2)
DOM = 3.0

# Coarse stand-ins for the shipped config, for test speed only.
TEST_MASTER_GRID = {
    'bounds': ((-DOM, DOM), (-DOM, DOM), (-DOM, DOM)),
    'spacing': (0.25, 0.25, 0.25),
    'min_points_per_axis': MASTER_GRID['min_points_per_axis'],
}
TEST_VELOCITY_SPACE = {
    'num_cx': 61, 'num_cy': 61, 'num_cz': 61,
    'cx_range': (-DOM, DOM), 'cy_range': (-DOM, DOM), 'cz_range': (-DOM, DOM),
}
N_COLL = 20000


def bkw(cx, cy, cz, K=0.6):
    """The BKW distribution the 0-D driver uses as its default f0."""
    v2 = cx**2 + cy**2 + cz**2
    return (1/(2*K*(np.pi*K)**1.5)) * (5*K - 3 + 2*(1-K)/K*v2) * np.exp(-v2/K)


def build_tree(master_grid=None):
    VelocityGroup.set_amr_config(AMR)
    VelocityGroup.set_master_grid(master_grid or TEST_MASTER_GRID)
    cx_vec, cy_vec, cz_vec, cx, cy, cz = calculate_velocity_grid(TEST_VELOCITY_SPACE)
    root = VelocityGroup(
        bounds=np.array([[-DOM, DOM], [-DOM, DOM], [-DOM, DOM]]),
        depth=0, max_depth=AMR['max_depth'],
        split_axes=AMR['split_axes'],
        split_mode=AMR.get('split_mode', 'binary'),
    )
    initial_refine(root, bkw, cx, cy, cz, cx_vec, cy_vec, cz_vec,
                   AMR['KL_threshold'], AMR['max_depth'] + 1)
    return root


def flatten(leaves):
    active = [l for l in leaves if not l.is_empty]
    return (np.concatenate([l.x_s for l in active]),
            np.concatenate([l.y_s for l in active]),
            np.concatenate([l.z_s for l in active]),
            np.concatenate([l.w for l in active]))


def run_collide(leaves, n_coll=N_COLL):
    bounds_list = np.array([[l.xbounds[0], l.xbounds[1],
                             l.ybounds[0], l.ybounds[1],
                             l.zbounds[0], l.zbounds[1]] for l in leaves])
    xf, yf, zf, wf = flatten(leaves)
    return np.array(collide(xf, yf, zf, wf, len(wf), bounds_list, len(leaves),
                            n_coll, -DOM, DOM, -DOM, DOM, -DOM, DOM,
                            KEY_TYPE, 1.0, COLLISION_PARAMS['omega'],
                            COLLISION_PARAMS['alpha']))


# ---------------------------------------------------------------- tree setup

def test_initial_refine_builds_a_partition():
    """Leaves must tile the domain exactly and carry all of f0's mass."""
    root = build_tree()
    leaves = root.get_leaves()
    assert len(leaves) > 1, 'BKW should trigger at least one refinement'

    volume = sum((l.xbounds[1]-l.xbounds[0]) * (l.ybounds[1]-l.ybounds[0])
                 * (l.zbounds[1]-l.zbounds[0]) for l in leaves)
    assert volume == pytest.approx((2*DOM)**3, rel=1e-12), 'leaves must tile the box'

    total_n = sum(l.mu[0] for l in leaves)
    assert total_n == pytest.approx(1.0, abs=1e-4), 'BKW is normalized to n=1'


def test_fit_reproduces_the_moments_it_was_given():
    """The sample-sum fit's whole contract: discrete moments equal mu.

    This is what makes collide's deposits consistent with the state the
    driver integrates (see SAMPLING_AND_FIT.md).
    """
    root = build_tree()
    for leaf in root.get_leaves():
        if leaf.is_empty:
            continue
        w, xs, ys, zs = leaf.w, leaf.x_s, leaf.y_s, leaf.z_s
        got = np.array([w.sum(), (w*xs).sum(), (w*ys).sum(), (w*zs).sum(),
                        (w*(xs**2 + ys**2 + zs**2)).sum()])
        assert np.allclose(got, leaf.mu, rtol=1e-8, atol=1e-12)


def test_residual_scale_is_relative_to_the_group():
    """residual_scale must track the group's own mass and speed, so the
    acceptance test means the same thing for a tail leaf as for a bulk one."""
    from src.physics.maxent import residual_scale

    # n=2, <v^2>=4 -> RMS speed c=2; momentum scale is n*c, energy scale U[4].
    got = residual_scale(np.array([2.0, 0.0, 0.0, 0.0, 8.0]))
    assert np.allclose(got, [2.0, 4.0, 4.0, 4.0, 8.0])

    # Scaling the whole moment vector by k scales every component by k: the
    # criterion max|g_j|/R_j is then invariant, which is the entire point.
    k = 1e-6
    assert np.allclose(residual_scale(k*np.array([2.0, 0.0, 0.0, 0.0, 8.0])),
                       k*got)

    # Degenerate groups yield None so callers fall back rather than divide by 0.
    assert residual_scale(np.array([0.0, 0.0, 0.0, 0.0, 1.0])) is None
    assert residual_scale(np.array([1.0, 0.0, 0.0, 0.0, 0.0])) is None


# ------------------------------------------------------- sample grid contract

def test_sample_grid_is_strictly_interior_midpoints():
    """Guards the tau_xx quadrature fix.

    Nodes must be cell CENTRES strictly inside (lo, hi) — never on a wall.
    Endpoint-inclusive nodes made the weight sum a rectangle rule (O(1/n))
    and put a spurious tau_xx on every split leaf.
    """
    for lo, hi, dx in [(-3.0, 3.0, 0.1), (-0.1875, 0.1875, 0.1),
                       (2.25, 3.0, 0.1), (0.0, 1.0, 0.33)]:
        g = _axis_grid_for_leaf(dx, lo, hi)
        assert g.size >= 1
        assert np.all(g > lo) and np.all(g < hi), 'nodes must be strictly interior'
        h = (hi - lo) / g.size
        assert np.allclose(g, lo + h*(np.arange(g.size) + 0.5)), 'must be midpoints'
        if g.size > 1:
            assert np.allclose(np.diff(g), h), 'uniform spacing'


def test_sibling_grids_are_disjoint():
    """Adjacent siblings must not share a node.

    collide.find_group is closed-closed and returns the FIRST match, so a
    node sitting exactly on a shared wall would route to the lower group
    regardless of which group's weights own it. Strict interiority buys
    this for free — the old code needed an explicit +/-1e-10 nudge.
    """
    dx, lo, mid, hi = 0.1, -1.0, 0.0, 1.0
    left = _axis_grid_for_leaf(dx, lo, mid)
    right = _axis_grid_for_leaf(dx, mid, hi)
    assert left.max() < mid < right.min()
    assert not set(np.round(left, 12)) & set(np.round(right, 12))


def test_split_gate_blocks_rank_deficient_children():
    """A 2-node axis makes the 5x5 Hessian singular, so the gate must deny.

    On two points v^2 is EXACTLY linear in v, so phi4 = a*phi1 + b*phi0 and
    the Maxent dual has no unique solution. min_points_per_axis is a
    mathematical requirement, not a comfort margin.
    """
    VelocityGroup.set_amr_config(AMR)
    VelocityGroup.set_master_grid(TEST_MASTER_GRID)
    dx = TEST_MASTER_GRID['spacing'][0]
    min_pts = TEST_MASTER_GRID['min_points_per_axis']

    # Wide leaf: children are well resolved -> allowed.
    wide = VelocityGroup([(-DOM, DOM)]*3, depth=0, max_depth=99)
    assert wide.has_split_density(0)

    # Leaf so narrow each child would fall under min_points_per_axis -> denied.
    half = dx * (min_pts - 0.6)          # child width < min_pts * dx
    narrow = VelocityGroup([(-half, half)]*3, depth=0, max_depth=99)
    assert not narrow.has_split_density(0)

    # And the singularity the gate exists to prevent is real.
    g = _axis_grid_for_leaf(1.0, 0.0, 2.0)          # 2 nodes on this axis
    assert g.size == 2
    xs, ys, zs = np.meshgrid(g, g, g, indexing='ij')
    xs, ys, zs = xs.ravel(), ys.ravel(), zs.ravel()
    phi = np.vstack([np.ones_like(xs), xs, ys, zs, xs**2 + ys**2 + zs**2])
    assert np.linalg.matrix_rank(phi) == 4, 'phi must be rank-deficient at n=2'


# ------------------------------------------------------------- collide + step

def test_collide_conserves_mass_momentum_energy():
    """Structural invariant: loss and gain are deposited in matched pairs and
    elastic scattering preserves V and |g|, so the collision RHS sums to zero
    over all groups REGARDLESS of the weights it was handed."""
    root = build_tree()
    seed_collide(12345)
    coll = run_collide(root.get_leaves())
    totals = coll.sum(axis=1)
    scale = max(abs(coll).max(), 1e-30)
    assert np.all(np.abs(totals) < 1e-10 * scale), f'collide leaked: {totals}'


def test_moments_conserved_over_several_steps():
    """Full driver cycle: collide -> Euler step -> refit. Totals must hold."""
    root = build_tree()
    seed_collide(2024)
    leaves = root.get_leaves()
    before = sum(l.mu for l in leaves).copy()

    for _ in range(3):
        leaves = root.get_leaves()
        coll = run_collide(leaves)
        for i, leaf in enumerate(leaves):
            leaf.mu = leaf.mu + COLLISION_PARAMS['dt'] * coll[:, i]
        for leaf in leaves:
            if leaf.is_empty:
                continue
            res = fit_maxent_weights(leaf.mu, leaf.xbounds, leaf.ybounds,
                                     leaf.zbounds, leaf.lam)
            if res is None:
                continue        # driver keeps the stale fit; so do we
            leaf.w, leaf.lam, leaf.x_s, leaf.y_s, leaf.z_s = res

    after = sum(l.mu for l in root.get_leaves())
    assert np.allclose(after, before, rtol=0, atol=1e-12), \
        f'moment drift {after - before}'


# ------------------------------------------------------------ reproducibility

def test_seed_makes_collide_reproducible():
    """np.random.seed() from Python does NOT reach numba's state — seeding
    has to go through the njit seed_collide. If this ever regresses, runs
    silently stop being reproducible."""
    root = build_tree()
    leaves = root.get_leaves()

    seed_collide(7)
    a = run_collide(leaves)
    seed_collide(7)
    b = run_collide(leaves)
    assert np.array_equal(a, b), 'same seed must give bit-identical results'

    seed_collide(8)
    c = run_collide(leaves)
    assert not np.array_equal(a, c), 'different seed must give different draws'


def test_numpy_seed_does_not_reach_numba():
    """Documents the trap the seeder exists for: this is what a naive
    np.random.seed() call buys you (nothing)."""
    root = build_tree()
    leaves = root.get_leaves()

    np.random.seed(3)
    a = run_collide(leaves)
    np.random.seed(3)
    b = run_collide(leaves)
    assert not np.array_equal(a, b), (
        'numpy seeding appears to control numba now — if numba changed, '
        'seed_collide and this test need revisiting')


def test_config_seed_is_wired():
    """The shipped config must actually carry a seed knob the driver reads."""
    assert 'seed' in COLLISION_PARAMS
    s = COLLISION_PARAMS['seed']
    assert s is None or isinstance(s, int)
