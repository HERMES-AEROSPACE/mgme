"""Physics tests for the 0-D homogeneous relaxation: does it get the RIGHT answer?

test_0d_smoke.py covers structural invariants -- conservation, the sample-grid
midpoint contract, reproducibility -- all of which hold no matter how wrong the
physics is. This file scores the physics against closed-form solutions.

WHERE THE ORACLES COME FROM
---------------------------
The 0-D config runs omega=1 with sigma_coeff_hat=1, i.e. sigma_T*g = 1: Maxwell
molecules, the one regime where the Boltzmann operator closes in the moments.
physics/initial_conditions derives the consequences; the three used here are

  a Maxwellian is a fixed point
  the stress deviator decays at exactly rate 1/2, for ANY u=0 IC
  <v^4>'s deficit below (5/3)m2^2 decays at exactly rate 1/3

These are EXACT, not fits to a reference code, so a failure is a real defect
rather than a disagreement between two approximations.

TOLERANCES ARE LOOSE ON PURPOSE
-------------------------------
Everything here is Monte-Carlo, and these run at n_coll far below production to
stay quick, so the bands are wide enough that seed choice cannot flip them.
They are regression guards on the physics being right to within tens of
percent, not measurements -- run scripts/validate_0d.py for numbers to quote.
The one exception is the group-count ORDERING test, which is exact in the sense
that matters: whatever the noise, more groups must not be worse.

Runtime is dominated by collide(); the module-scoped fixtures exist so the
expensive trees are built once and shared.
"""
import numpy as np
import pytest
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.physics import initial_conditions as IC
from src.scripts.validate_0d import (
    build_tree, relax, reconstruct, marginal_x, decay_rate, column,
)


# Cheap relative to config_0d's n_coll=2e5 / n_t=100. Every oracle below is
# resolution-independent, so this costs precision, not validity.
N_COLL = 40000
N_STEPS = 16

# KL threshold giving a tree fine enough for the closure to track BKW. The
# shipped 0.04 stops at 8 groups, where <v^4> is ~9.5% off and its relaxation
# runs ~2x too fast -- see the config comment and validate_0d.py.
KL_FINE = 0.01


# --------------------------------------------------------------- coarsening

def test_coarsen_info_loss_is_mass_scale_invariant():
    """The veto measures information lost PER PARTICLE, so scaling a group's
    mass must not change it.

    The old `coarsen_entropy_increase` returned the raw KL, which scales with
    mass — so the veto could never fire for a small group however much
    structure it held, and the tree eroded from the fine end.
    """
    root = build_tree(IC.bkw, kl_threshold=0.04)
    parent = root
    assert parent.children, 'need a split node to measure a merge against'

    base = parent.coarsen_info_loss()
    assert np.isfinite(base) and base > 0

    # Scale every child's mass by k, keeping the DISTRIBUTION SHAPE identical.
    # lam[0] must move with it: the Maxent solution for k*mu is the same shape
    # with amplitude scaled, i.e. lam[0] -> lam[0] + ln(k). Scaling mu alone
    # would leave each child's stored lam inconsistent with its own moments and
    # break the S = -lam.mu identity the measure is built on (it shifts the
    # answer by exactly -ln(k), which is a broken test, not a broken veto).
    k = 1e-3
    for child in parent.children:
        child.mu = child.mu * k
        child.lam = child.lam.copy()
        child.lam[0] += np.log(k)
        child.w = child.w * k
    scaled = parent.coarsen_info_loss()

    assert scaled == pytest.approx(base, rel=1e-6), (
        f'per-particle loss moved {base:.3e} -> {scaled:.3e} when only the '
        'mass changed — the veto is still mass-dependent')


def test_retired_absolute_threshold_key_raises():
    """A stale config must fail loudly, not be reinterpreted under a new unit.

    entropy_coarsen_threshold was absolute nats; info_loss_coarsen_threshold is
    nats per particle. For a group holding 1e-3 of the mass the same number is
    a factor-1000 change in strictness, so silently accepting the old key would
    quietly change refinement behaviour.
    """
    from src.amr import amr_info_loss_threshold

    assert amr_info_loss_threshold({'info_loss_coarsen_threshold': 2e-4}) == 2e-4
    assert amr_info_loss_threshold({}) == np.inf
    with pytest.raises(KeyError, match='info_loss_coarsen_threshold'):
        amr_info_loss_threshold({'entropy_coarsen_threshold': 0.005})


def test_equilibrium_still_coarsens_under_the_kl_criterion():
    """The must-coarsen side. A Maxwellian is exactly representable on any
    partition, so a forced 64-way split holds no information the parent lacks
    and the veto must let it collapse. Guards against over-correcting the
    threshold into a tree that can never merge.

    PINNED TO 'kl'. The shipped 'moment' criterion refuses this case, and
    deliberately: these 8 families each hold phi=0.125, and once collisions put
    the measured loss on its noise floor (7.4e-5 at this n_coll) that maps to
    2.5e-4 of predicted <v^4> error, 25x the tolerance. At t=0, before any
    collisions, it correctly sees the partition as lossless and allows the
    merge. Consequence: an already-coarse tree stops coarsening and its size is
    set by n_coll rather than by the physics.
    """
    from src.config_0d import AMR

    root = build_tree(IC.maxwellian, refine=False, force_levels=2)
    assert len(root.get_leaves()) == 64
    # Production n_coll deliberately, NOT the module's cheap N_COLL: the veto
    # signal's MC noise floor scales ~1/sqrt(n_coll) (1.6e-4 at n_coll=4e4 vs
    # 7.4e-5 at 2e5), so at test-scale n_coll the noise alone exceeds the
    # threshold and nothing would ever coarsen.
    relax(root, 15, n_coll=200000, coarsen=True,
          amr_cfg={**AMR, 'coarsen_criterion': 'kl'})
    assert len(root.get_leaves()) < 64, (
        'a partitioned Maxwellian never coarsened — the veto threshold is '
        'below the equilibrium noise floor of dS/n (~7e-5 at n_coll=2e5)')


def test_refined_bkw_does_not_erode():
    """The must-not-coarsen side, and the failure the normalization fixed.

    With the veto on an ABSOLUTE threshold, a 176-group BKW tree eroded to 57
    groups: every small leaf's raw KL was tiny simply because its mass was, so
    the structure veto never fired for it. Per-particle, those same leaves are
    correctly seen to carry structure.
    """
    root = build_tree(IC.bkw, kl_threshold=KL_FINE)
    n0 = len(root.get_leaves())
    assert n0 > 100, 'need a fine tree for this to mean anything'
    relax(root, 25, n_coll=N_COLL, coarsen=True)
    assert len(root.get_leaves()) == n0, (
        f'BKW partition eroded {n0} -> {len(root.get_leaves())} while the '
        'distribution is still materially non-Maxwellian')


# ------------------------------------------------------------------ oracles

def test_exact_rates_are_self_consistent():
    """The BKW solution must satisfy the general m4 equation, or one of the two
    derivations in initial_conditions is wrong. Pure arithmetic, no simulation:
    this is the guard on the oracles themselves."""
    t = np.linspace(0, 6, 61)
    m4 = IC.bkw_m4(t)
    # m2 is 3/2 for all t, so the equilibrium ceiling is (5/3)(3/2)^2 = 15/4.
    deficit = 3.75 - m4
    assert np.all(deficit > 0)
    rate = decay_rate(t, deficit)
    assert rate == pytest.approx(IC.M4_DEFICIT_DECAY_RATE, rel=1e-10)

    # dm4/dt = -m4/3 + (5/9) m2^2 evaluated directly against a numerical
    # derivative of the closed form. Interior points only: np.gradient falls
    # back to one-sided differences at the ends, which are ~1e-3 off here and
    # would set the tolerance rather than the physics doing so.
    dm4 = np.gradient(m4, t)
    rhs = -m4/3.0 + (5.0/9.0) * 1.5**2
    assert np.allclose(dm4[1:-1], rhs[1:-1], atol=1e-4)


def test_bkw_is_normalized_and_isotropic():
    """n=1, u=0, m2=3/2 for the whole BKW family -- the invariants the
    simulation is then required to preserve."""
    v = np.linspace(-8, 8, 401)
    X, Y, Z = np.meshgrid(v, v, v, indexing='ij')
    for K in (0.6, 0.8, 1.0):
        f = IC.bkw(X, Y, Z, K)
        assert np.all(f >= -1e-15), 'BKW must be non-negative for K >= 3/5'
        n = np.trapezoid(np.trapezoid(np.trapezoid(f, v), v), v)
        m2 = np.trapezoid(np.trapezoid(np.trapezoid(
            (X**2 + Y**2 + Z**2) * f, v), v), v)
        assert n == pytest.approx(1.0, abs=1e-6)
        assert m2 == pytest.approx(1.5, abs=1e-5)


def test_bkw_below_k_min_goes_negative():
    """Documents why the shipped f0 sits exactly at K=0.6: it is the boundary
    of the admissible family, so anyone lowering it is producing a negative f,
    not a 'more non-equilibrium' one."""
    assert np.min(IC.bkw(0.0, 0.0, 0.0, IC.BKW_K_MIN)) >= 0.0
    assert IC.bkw(0.0, 0.0, 0.0, 0.5) < 0.0


def test_bkw_marginal_matches_the_3d_form():
    """The analytic marginal used for shape comparison must be the actual
    marginal of the 3-D f, not an independently-guessed formula."""
    v = np.linspace(-8, 8, 321)
    Y, Z = np.meshgrid(v, v, indexing='ij')
    for K in (0.6, 1.0):
        t = 0.0 if K == 0.6 else 1e9   # bkw_K(inf) -> 1
        for vx in (0.0, 0.5, 1.3):
            num = np.trapezoid(np.trapezoid(
                IC.bkw(vx, Y, Z, K), v), v)
            assert num == pytest.approx(
                IC.bkw_marginal_x(np.array([vx]), t)[0], rel=1e-6)


def test_initial_condition_registry():
    f = IC.get_initial_condition('bimodal', u=2.0)
    assert f(2.0, 0.0, 0.0) > f(0.0, 0.0, 0.0), 'u override must take effect'
    assert IC.get_initial_condition('bkw') is IC.bkw
    with pytest.raises(KeyError):
        IC.get_initial_condition('not_a_real_ic')


# -------------------------------------------------------------- equilibrium

@pytest.fixture(scope='module')
def equilibrium_run():
    single = build_tree(IC.maxwellian, refine=False)
    multi = build_tree(IC.maxwellian, refine=False, force_levels=2)
    m4_single = reconstruct(single)['m4']
    hist = relax(multi, N_STEPS, n_coll=N_COLL)
    return m4_single, hist


def test_partitioning_a_maxwellian_is_lossless(equilibrium_run):
    """A Maxwellian restricted to a sub-box is still exactly a truncated
    Maxwellian, so 64 groups must reconstruct the SAME <v^4> as one group.

    This isolates the split machinery from the collision operator: any error
    here is the partition losing or duplicating mass, with no MC noise in it.
    """
    m4_single, hist = equilibrium_run
    assert hist[0]['n_groups'] == 64
    assert hist[0]['m4'] == pytest.approx(m4_single, rel=1e-9)


def test_equilibrium_is_a_fixed_point(equilibrium_run):
    """Nothing may move: n, m2 and m4 are all constants of the exact solution.

    The deviator bound is the one number here with real physical content --
    collisions inject an O(1/sqrt(n_coll)) shear noise floor, so it is checked
    as small rather than zero. See memory project_0d_shear_mc_floor.
    """
    _, hist = equilibrium_run
    n = column(hist, 'n')
    m2 = column(hist, 'm2')
    m4 = column(hist, 'm4')

    assert np.abs(n/n[0] - 1).max() < 1e-4
    assert np.abs(m2/m2[0] - 1).max() < 1e-4
    assert np.abs(m4/m4[0] - 1).max() < 5e-3
    assert np.abs(column(hist, 'dev')).max() < 5e-2, 'spurious anisotropy'
    # ux is the RECONSTRUCTED momentum (sum w*vx), not the transported mu[1]
    # that collide conserves identically, so it carries the per-leaf fit error
    # and picks up a jump whenever a leaf falls back on a stale fit. Observed
    # ~1e-5 against a thermal speed of 1, i.e. a spurious drift five orders
    # below the physical scale.
    assert np.abs(column(hist, 'ux')).max() < 1e-4, 'equilibrium must not drift'


def test_equilibrium_m4_is_the_maxwellian_value(equilibrium_run):
    """m4 = (5/3) m2^2 exactly for a Maxwellian.

    Compared against the run's own m2, not the analytic 15/4: the |v| < 3 box
    truncation removes ~7e-5 of the mass and ~0.2% of m4, which is a property
    of the domain rather than an error in the closure.
    """
    _, hist = equilibrium_run
    for row in (hist[0], hist[-1]):
        assert row['m4'] == pytest.approx((5.0/3.0) * row['m2']**2, rel=5e-3)


# ------------------------------------------------------------------ bimodal

@pytest.fixture(scope='module')
def bimodal_hist():
    root = build_tree(IC.bimodal)
    return relax(root, N_STEPS, n_coll=N_COLL)


def test_bimodal_deviator_decays_at_the_exact_rate(bimodal_hist):
    """The sharpest available check on the collision kernel itself.

    rate 1/2 follows from the Maxwell-molecule operator with no assumption
    about f, so it does not care how well the groups represent the (strongly
    anisotropic) bimodal shape. A wrong sigma coefficient, a wrong g exponent,
    a mis-normalized pair weight or a wrong dt all show up here as a wrong
    slope -- which is why this is the test to look at first when the 0-D
    results move for no obvious reason.
    """
    t = column(bimodal_hist, 't')
    dev = column(bimodal_hist, 'dev')
    assert dev[0] > 0.5, 'bimodal must start strongly anisotropic'
    assert dev[-1] < dev[0], 'anisotropy must decay'

    rate = decay_rate(t, dev)
    assert rate == pytest.approx(IC.DEVIATOR_DECAY_RATE, rel=0.15), (
        f'deviator rate {rate:.4f} vs exact {IC.DEVIATOR_DECAY_RATE}')


def test_bimodal_relaxes_toward_isotropy_monotonically(bimodal_hist):
    """Exponential decay is monotone; MC noise is not, so this allows small
    upticks but forbids a sustained rise (which would mean the operator is
    pumping anisotropy in rather than draining it)."""
    dev = column(bimodal_hist, 'dev')
    rises = np.diff(dev) > 0
    assert rises.sum() <= 2, f'deviator rose on {rises.sum()} steps'


def test_bimodal_conserves_invariants(bimodal_hist):
    """Collision invariants, on the hardest IC in the suite."""
    for key, tol in (('n', 1e-8), ('m2', 1e-8)):
        col = column(bimodal_hist, key)
        assert np.abs(col/col[0] - 1).max() < tol, f'{key} drifted'


# ---------------------------------------------------------------------- BKW

@pytest.fixture(scope='module')
def bkw_hist():
    root = build_tree(IC.bkw, kl_threshold=KL_FINE)
    return root, relax(root, N_STEPS, n_coll=N_COLL)


def test_bkw_tracks_the_exact_fourth_moment(bkw_hist):
    """<v^4> is NOT one of the five transported moments, so agreement with the
    exact BKW value is a genuine prediction of the multi-group closure."""
    _, hist = bkw_hist
    t = column(hist, 't')
    m4 = column(hist, 'm4')
    err = np.abs(m4 / IC.bkw_m4(t) - 1.0)
    assert err.max() < 0.03, f'max <v^4> error {100*err.max():.2f}%'


def test_bkw_deficit_decays_at_the_exact_rate(bkw_hist):
    """Rate 1/3, measured against the run's own equilibrium ceiling.

    Using (5/3)m2^2 rather than the analytic 15/4 keeps box truncation out of
    the measurement. The band is wide because forward Euler alone biases this
    +1.7% at dt=0.1 and the closure adds ~4 points at this group count.
    """
    _, hist = bkw_hist
    t = column(hist, 't')
    deficit = (5.0/3.0) * column(hist, 'm2')**2 - column(hist, 'm4')
    assert np.all(deficit > 0), 'BKW must sit below its Maxwellian ceiling'

    rate = decay_rate(t, deficit)
    assert rate == pytest.approx(IC.M4_DEFICIT_DECAY_RATE, rel=0.30), (
        f'm4-deficit rate {rate:.4f} vs exact {IC.M4_DEFICIT_DECAY_RATE:.4f}')


def test_accepted_fits_match_their_moments_relatively(bkw_hist):
    """A fit reported as successful must match its group's moments RELATIVE to
    that group's own scale.

    This is the invariant a real bug violated for months. solve_group_newton
    accepted a fit when ||sum(phi w) - mu|| fell below an ABSOLUTE 1e-4, so a
    group holding mu[0]~5e-6 was accepted with a residual NINE TIMES its own
    mass — success=True while carrying weights summing to 6% of its moments.
    The fallout was the reconstruction's entropy DECLINING at steady state.

    Why it survived: test_0d_smoke asserts the same contract but only at t=0,
    where every leaf is well populated. The bug needs low-mass leaves, which
    only appear once collisions have thinned the tail — hence the explicit
    regime guard below.

    Why the check is on the SOLVER and not on the leaves' stored weights: when
    a fit is rejected the driver deliberately keeps the previous w (stale but
    valid), so a leaf's stored w legitimately may not match its current mu.
    Rejection is the safe outcome; the defect is *silent acceptance*. Asserting
    on stored weights would conflate the two and flag correct behaviour.

    Also deliberately not asserted: sum(mu). collide conserves the transported
    moments structurally (1e-15 over 180 steps) even when every fit in the tree
    is garbage, so watching it would never have caught this.
    """
    from src.physics.maxent import solve_group_newton, residual_scale

    root, _ = bkw_hist
    leaves = [l for l in root.get_leaves()
              if not l.is_empty and l.w is not None and l.mu[0] > 0]
    assert leaves

    # The tree must actually contain the regime the bug lives in, or this test
    # would silently degrade into a no-op the way the t=0 one did.
    assert min(l.mu[0] for l in leaves) < 1e-4, (
        'no low-mass leaves present — this test can no longer detect '
        'mass-relative fit failures; re-tune KL_FINE or N_STEPS')

    worst_rel, worst_mass, n_ok, n_unrealizable = 0.0, None, 0, 0
    for leaf in leaves:
        scale = residual_scale(leaf.mu)
        if scale is None:
            # mu[4] <= 0: MC noise transiently drove a near-empty leaf to
            # non-positive energy. No Maxent fit exists; the solver must
            # reject, never accept via some absolute fallback.
            n_unrealizable += 1
            _, _, ok, _ = solve_group_newton(leaf.x_s, leaf.y_s, leaf.z_s,
                                             leaf.mu, leaf.lam.copy())
            assert not ok, (
                f'solver ACCEPTED a fit for an unrealizable group '
                f'(mu[0]={leaf.mu[0]:.2e}, mu[4]={leaf.mu[4]:.2e})')
            continue
        _, _, ok, g = solve_group_newton(leaf.x_s, leaf.y_s, leaf.z_s,
                                         leaf.mu, leaf.lam.copy())
        if not ok:
            continue                      # honest rejection is fine
        n_ok += 1
        rel = float(np.max(np.abs(g) / scale))
        if rel > worst_rel:
            worst_rel, worst_mass = rel, leaf.mu[0]

    assert n_ok > 0, 'no fit succeeded at all — the tree is unusable'
    assert worst_rel < 1e-4, (
        f'a fit was ACCEPTED with relative residual {worst_rel:.2e} on a group '
        f'of mass {worst_mass:.2e} — acceptance is not scaled to the group')
    assert n_unrealizable <= 0.1 * len(leaves), (
        f'{n_unrealizable}/{len(leaves)} leaves have non-positive energy — '
        'that is a collide/threshold problem, not a fitting one')


def test_bkw_conserves_invariants(bkw_hist):
    _, hist = bkw_hist
    assert np.abs(column(hist, 'n')/hist[0]['n'] - 1).max() < 1e-4
    assert np.abs(column(hist, 'm2')/hist[0]['m2'] - 1).max() < 1e-4
    # Reconstructed, not transported -- same 1e-5 fit-error floor as the
    # equilibrium case; see test_equilibrium_is_a_fixed_point.
    assert np.abs(column(hist, 'ux')).max() < 1e-4, 'BKW is isotropic'


def test_bkw_stays_isotropic(bkw_hist):
    """BKW has no preferred direction at any time, so a deviator here is pure
    numerical artefact -- and unlike the bimodal case there is no real signal
    for it to hide behind."""
    _, hist = bkw_hist
    assert np.abs(column(hist, 'dev')).max() < 5e-2


def test_bkw_marginal_matches_the_analytic_shape(bkw_hist):
    """Moments can agree while the mass sits in the wrong place.

    The reconstruction is piecewise across group boxes and genuinely jumps at
    the walls, so this checks integrated agreement (L1 over the marginal) plus
    normalization, not a pointwise bound.
    """
    root, hist = bkw_hist
    v = np.linspace(-3, 3, 601)
    got = marginal_x(root, v)
    # `root` is mutated in place by relax(), so it holds the FINAL state --
    # compare against the exact marginal at that time, not at t=0.
    exact = IC.bkw_marginal_x(v, hist[-1]['t'])

    assert np.trapezoid(got, v) == pytest.approx(1.0, abs=0.02)
    l1 = np.trapezoid(np.abs(got - exact), v)
    assert l1 < 0.10, f'marginal L1 error {l1:.3f}'


def test_marginal_includes_inverted_leaves():
    """Guards a bug that made the reconstructed f(vx) core ~40% low.

    On a bounded box the Maxent fit legitimately returns lam[4] >= 0 -- density
    rising toward the walls -- and that is exactly how MGME represents BKW's
    hole at v = 0. A reconstruction that assumes lam[4] < 0 (as the analytic
    erf-moment solver in physics.maxent does) drops those leaves silently.
    """
    root = build_tree(IC.bkw, kl_threshold=KL_FINE)
    leaves = [l for l in root.get_leaves() if not l.is_empty]
    inverted = [l for l in leaves if l.lam[4] >= 0]
    assert inverted, 'expected BKW to produce inverted leaves at this threshold'

    mass_inverted = sum(l.mu[0] for l in inverted)
    assert mass_inverted > 0.1, 'inverted leaves carry a real share of the mass'

    v = np.linspace(-3, 3, 601)
    total = np.trapezoid(marginal_x(root, v), v)
    assert total == pytest.approx(1.0, abs=0.02), (
        f'marginal lost mass ({total:.4f}); inverted leaves likely skipped')


# ------------------------------------------------------- closure convergence

def test_more_groups_track_bkw_better():
    """The central claim of the method: refining the velocity partition must
    improve the moments the closure does not transport.

    Asserted as an ORDERING rather than a threshold, which is what makes it
    meaningful under MC noise -- the coarse tree's error is ~9.5% and the fine
    tree's ~0.3%, so no plausible seed reorders them.
    """
    coarse = build_tree(IC.bkw, kl_threshold=0.04)
    fine = build_tree(IC.bkw, kl_threshold=KL_FINE)
    assert len(fine.get_leaves()) > len(coarse.get_leaves())

    m4_exact = IC.bkw_m4(0.0)
    e_coarse = abs(reconstruct(coarse)['m4'] / m4_exact - 1)
    e_fine = abs(reconstruct(fine)['m4'] / m4_exact - 1)

    assert e_fine < e_coarse / 3.0, (
        f'refinement did not improve <v^4>: {100*e_coarse:.2f}% -> '
        f'{100*e_fine:.2f}%')


def test_shipped_kl_threshold_underrefines_bkw():
    """Pins the config caveat so it cannot rot.

    KL_threshold=0.04 halts BKW refinement at 8 groups, and -- importantly --
    max_depth is NOT what stops it, so raising max_depth alone changes nothing.
    If someone lowers the shipped threshold, this test should fail and the
    comment in config_0d should be updated with it.
    """
    from src.config_0d import AMR
    shipped = build_tree(IC.bkw, kl_threshold=AMR['KL_threshold'], max_depth=2)
    deeper = build_tree(IC.bkw, kl_threshold=AMR['KL_threshold'], max_depth=4)
    assert len(shipped.get_leaves()) == len(deeper.get_leaves()), (
        'KL gate, not max_depth, is what stops refinement at this threshold')
