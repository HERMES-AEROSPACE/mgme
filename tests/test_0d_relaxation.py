"""Physics tests for the 0-D homogeneous relaxation: does it get the RIGHT answer?

test_0d_smoke.py covers structural invariants -- conservation, the sample-grid
midpoint contract, reproducibility -- all of which hold no matter how wrong the
physics is. This file scores the physics against closed-form solutions.

WHERE THE ORACLES COME FROM
---------------------------
The 0-D config runs omega=1 with sigma_coeff_hat=1, i.e. sigma_T*g = 1, and
alpha=1, i.e. isotropic scattering: the PSEUDO-Maxwell model, not the
inverse-fifth-power potential. sigma_T*g = const is what closes the Boltzmann
operator in the moments; the isotropic kernel fixes the particular constants.
physics/initial_conditions derives the consequences; the four used here are

  a Maxwellian is a fixed point
  the stress deviator decays at exactly rate 1/2, for ANY u=0 IC
  <v^4>'s deficit below (5/3)m2^2 decays at exactly rate 1/3, for an
    ISOTROPIC IC only (bkw) -- anisotropy adds a tau:tau forcing term
  the heat flux Q_i = <v_i v^2> decays at exactly rate 1/3, for ANY u=0 IC

The last two share a rate by coincidence of the flat angular kernel; the second
and fourth together fix Pr = 2/3, which is the one oracle here the closure gets
BADLY wrong at low group count and is therefore the sharpest group-count test.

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
    build_tree, relax, reconstruct, marginal_x, slice_x, decay_rate, column,
    case_prandtl, euler_correct,
)


# Cheap relative to config_0d's n_coll=2e5 / n_t=100. Every oracle below is
# resolution-independent, so this costs precision, not validity.
N_COLL = 40000
N_STEPS = 16

# KL threshold giving a tree fine enough for the closure to track BKW. The
# shipped 0.04 stops at 8 groups, where <v^4> is ~9.5% off and its relaxation
# runs ~2x too fast -- see the config comment and validate_0d.py.
KL_FINE = 0.01

# Fine point for the Prandtl test specifically. NOT KL_FINE: at 0.01 (148
# groups) the measured deviator rate runs +8% high -- a non-monotone excursion
# that settles back to +0.3% by 232 groups -- and lambda_tau is Pr's
# DENOMINATOR, so pinning the test there would rest a closure claim on the one
# group count where the denominator is least trustworthy.
KL_PR_FINE = 0.005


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


def test_coarsen_floor_reproduces_its_calibration():
    """The bias + noise model must return the numbers it was fit to.

    Both terms were measured, not chosen (AMR_CRITERION_DESIGN.md): bias on an
    exactly-mergeable family where KL_true = 0 identically, noise on quiet
    equilibrium trees at three (group count, n_coll) settings. This pins the
    model to those measurements so a later edit to the coefficients has to
    argue with the data.

    Bands are per-point: the h^4 bias form is exact at n=8 by construction and
    drifts ~20% at the ends, and the noise constant itself was two independent
    estimates 6% apart.
    """
    from src.amr import coarsen_error_floor

    # Bias alone: enormous n_coll makes the noise term vanish.
    for nodes, measured in ((4, 9.24e-3), (8, 4.98e-4), (15, 3.33e-5),
                            (30, 1.95e-6), (60, 1.22e-7)):
        got = coarsen_error_floor(1.0, 8, nodes, 1e15, margin=1.0)
        assert got == pytest.approx(measured, rel=0.30), (
            f'bias at {nodes} nodes/axis: {got:.2e} vs measured {measured:.2e}')

    # Noise: measured totals, so the bias term at that resolution is included.
    # 64 groups is depth 2 (1.5-wide leaves, spacing 0.1 -> 15 nodes/axis);
    # 4096 is depth 4 at spacing 0.05 -> 8 nodes/axis.
    for merged_n, nodes, n_coll, measured in (
            (8 * 1.6e-2, 15, 2e5, 7.4e-5),
            (8 * 2.4e-4, 8, 2e5, 4.95e-3),
            (8 * 2.4e-4, 8, 8e5, 1.91e-3)):
        got = coarsen_error_floor(merged_n, 8, nodes, n_coll, margin=1.0)
        assert got == pytest.approx(measured, rel=0.55), (
            f'floor at mass {merged_n:.1e}, n_coll {n_coll:g}: {got:.2e} vs '
            f'measured {measured:.2e}')


def test_coarsen_floor_scaling_laws():
    """The shape of the model, independent of its constants.

    A criterion that did not scale this way is what stalled the tree: a
    constant threshold vetoes hardest exactly where the noise is largest.
    """
    from src.amr import coarsen_error_floor

    base = coarsen_error_floor(1e-3, 8, 8, 2e5)
    # Noise ~ 1/(mass * n_coll): both halve the floor's noise part when doubled.
    assert (coarsen_error_floor(2e-3, 8, 8, 2e5)
            < base), 'floor must fall with mass'
    assert (coarsen_error_floor(1e-3, 8, 8, 4e5)
            < base), 'floor must fall with n_coll'
    # Bias ~ h^4: doubling the nodes per axis cuts it 16x.
    b8 = coarsen_error_floor(1.0, 8, 8, 1e15, margin=1.0)
    b16 = coarsen_error_floor(1.0, 8, 16, 1e15, margin=1.0)
    assert b8 / b16 == pytest.approx(16.0, rel=1e-9)
    # Perfect measurement leaves only the structural budget.
    assert coarsen_error_floor(1.0, 8, 10**6, 1e18) == pytest.approx(0, abs=1e-12)


def test_coarsen_veto_threshold_reduces_to_the_structural_budget():
    """The per-family threshold is thr_struct plus a floor that can only add.

    Also guards the shock path: a config with no info_loss_coarsen_threshold
    key must stay at +inf (coarsening effectively off) rather than picking up a
    finite value from the error model.
    """
    from src.config_0d import AMR as AMR0D

    on = {**AMR0D, 'coarsen_noise_aware': True}
    root = build_tree(IC.bkw, kl_threshold=0.04)
    assert root.children, 'need a family to threshold'

    thr = root.coarsen_veto_threshold(200000, on)
    assert thr > AMR0D['info_loss_coarsen_threshold']
    # Same family, perfect sampling -> the noise term vanishes and only the
    # resolution bias of these (large, depth-1) leaves is left.
    assert root.coarsen_veto_threshold(1e15, on) < thr

    cfg = {k: v for k, v in on.items() if k != 'info_loss_coarsen_threshold'}
    assert root.coarsen_veto_threshold(200000, cfg) == np.inf


def test_moment_criterion_scales_with_mass_and_loss():
    """The 'moment' veto's shape, which is what separates it from the KL one.

    y = c*phi*sqrt(dS/n). The mass factor is the whole point: a family holding
    a thousandth of the mass cannot move a tree-level moment much however
    badly its shape is approximated, while a family holding a tenth can do so
    on a much smaller loss. A criterion without phi in it (any constant nats
    budget) cannot express that, and the two errors it makes are exactly the
    stall at the fine end and the collapse at the coarse end.
    """
    from src.config_0d import AMR

    root = build_tree(IC.bkw, kl_threshold=0.04)
    assert root.children
    n_total = sum(float(c.mu[0]) for c in root.children)
    cfg = {**AMR, 'coarsen_criterion': 'moment', 'coarsen_m4_tolerance': 1e-4,
           'coarsen_moment_coeff': 0.23}

    # Whole tree in one family: phi = 1, so even a small loss is vetoed.
    allow, score, tol = root.coarsen_allowed(1e-6, 200000, n_total, cfg)
    assert tol == 1e-4
    assert score == pytest.approx(0.23 * 1.0 * np.sqrt(1e-6))
    assert not allow, 'a family holding ALL the mass merged at dS/n = 1e-6'

    # Same loss, but the family is a thousandth of the tree: cost is bounded by
    # its mass, so it may merge. This is the case a constant nats budget gets
    # wrong, and it is why the fine end used to stall.
    allow, _, _ = root.coarsen_allowed(1e-6, 200000, n_total * 1000.0, cfg)
    assert allow

    # sqrt in the loss, linear in the mass fraction.
    _, s1, _ = root.coarsen_allowed(1e-6, 200000, n_total, cfg)
    _, s4, _ = root.coarsen_allowed(4e-6, 200000, n_total, cfg)
    assert s4 / s1 == pytest.approx(2.0)
    _, s_half, _ = root.coarsen_allowed(1e-6, 200000, 2 * n_total, cfg)
    assert s_half / s1 == pytest.approx(0.5)

    # An unfittable parent (inf loss) must never merge.
    allow, _, _ = root.coarsen_allowed(np.inf, 200000, n_total, cfg)
    assert not allow


def test_moment_criterion_holds_a_right_sized_tree():
    """Must not erode a partition that is already the right size.

    The 176-group BKW tree at production sampling is the case where every
    criterion tested agrees to leave things alone; if the moment veto starts
    merging here, its tolerance is loose enough to be eating real structure.
    Measured on the 4096-group tree, the same setting merges it down to ~1000
    leaves while <v^4> stays at the coarsening-off level, so this is a
    boundary check, not a no-op.
    """
    from src.config_0d import AMR

    root = build_tree(IC.bkw, kl_threshold=KL_FINE)
    n0 = len(root.get_leaves())
    relax(root, 25, n_coll=200000, coarsen=True,
          amr_cfg={**AMR, 'coarsen_criterion': 'moment',
                   'coarsen_m4_tolerance': 1e-4})
    assert len(root.get_leaves()) == n0, (
        f'moment criterion eroded a right-sized tree {n0} -> '
        f'{len(root.get_leaves())}')


def test_equilibrium_still_coarsens_under_the_kl_criterion():
    """The must-coarsen side. A Maxwellian is exactly representable on any
    partition, so a forced 64-way split holds no information the parent lacks
    and the veto must let it collapse. Guards against over-correcting the
    threshold into a tree that can never merge.

    Pinned to 'kl' because the shipped 'moment' criterion deliberately refuses
    this case — see test_high_mass_families_are_refused_on_unmeasurable_loss.

    Production n_coll deliberately, NOT the module's cheap N_COLL: the veto
    signal's MC noise floor scales ~1/sqrt(n_coll) (1.6e-4 at n_coll=4e4 vs
    7.4e-5 at 2e5), so at test-scale n_coll the noise alone exceeds the
    threshold and nothing would ever coarsen.
    """
    from src.config_0d import AMR

    root = build_tree(IC.maxwellian, refine=False, force_levels=2)
    assert len(root.get_leaves()) == 64
    relax(root, 15, n_coll=200000, coarsen=True,
          amr_cfg={**AMR, 'coarsen_criterion': 'kl'})
    assert len(root.get_leaves()) < 64, (
        'a partitioned Maxwellian never coarsened — the veto threshold is '
        'below the equilibrium noise floor of dS/n (~7e-5 at n_coll=2e5)')


def test_high_mass_families_are_refused_on_unmeasurable_loss():
    """Pins the cost of the 'moment' criterion, which is real and deliberate.

    A high-mass family cannot merge once its measured loss is at the MC noise
    floor, even when the TRUE loss is zero. The arithmetic, for the 8 symmetric
    phi=0.125 families of a forced 64-way split of a Maxwellian:

        t=0, no collisions yet:  dS/n = 2.3e-12  ->  y = 4.3e-8   merge
        after collisions:        dS/n ~ 7.4e-5   ->  y = 2.5e-4   REFUSED

    Nothing is wrong with either number. The criterion uses the raw, noise
    inflated dS/n on purpose (it is an upper bound on the true loss, so the
    predicted cost is an upper bound too), and at phi=0.125 that noise maps to
    25x the tolerance. Subtracting a modelled floor does not rescue it: the
    floor is only known to ~50%, and at this mass fraction the residual still
    maps above tolerance.

    The consequence to know about: an already-coarse tree stops coarsening,
    and the equilibrium tree size is set by n_coll and the tolerance rather
    than by the physics. Fine trees are unaffected — that is where phi is small
    and the whole cost is bounded by mass (4096 -> 1807 leaves on BKW).
    """
    from src.config_0d import AMR

    root = build_tree(IC.maxwellian, refine=False, force_levels=2)
    n_total = sum(float(l.mu[0]) for l in root.get_leaves())
    family = root.children[0]

    # Before any collisions the partition is recognized as lossless.
    dS0 = family.coarsen_info_loss()
    assert dS0 < 1e-9, f'a partitioned Maxwellian should lose nothing, got {dS0:.2e}'
    allow, y0, tol = family.coarsen_allowed(dS0, 200000, n_total)
    assert allow and y0 < tol

    # At the noise floor the same family is refused, by ~25x.
    allow, y_noise, tol = family.coarsen_allowed(7.4e-5, 200000, n_total)
    assert not allow
    assert y_noise / tol > 10, (
        f'noise-mapped cost {y_noise:.2e} is only {y_noise/tol:.1f}x the '
        f'tolerance — if this has narrowed, the documented limitation has '
        'changed and the config comment needs re-measuring')

    # And end to end: the tree holds at 64 under the shipped criterion.
    relax(root, 15, n_coll=200000, coarsen=True)
    assert len(root.get_leaves()) == 64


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


def test_noise_aware_floor_is_off_by_default():
    """Pins a decision that a one-line config edit would silently reverse.

    The noise-aware floor is implemented, calibrated, and correct about what it
    measures. It is off because turning it on costs 3-5x on <v^4> against a
    coarsening-off control at equal time (0.31% -> 1.49% on the 4096-group BKW
    tree) — the KL budget it enforces is not in units of moment error. NOTE the
    leaf count is NOT the reason: BKW relaxes to equilibrium, so the correct
    partition coarsens anyway, and the criterion stays finer than refining the
    exact solution would ask for. If this default flips, the table in config_0d
    has to be re-run, not just re-read.
    """
    from src.config_0d import AMR

    assert AMR.get('coarsen_noise_aware') is False

    root = build_tree(IC.bkw, kl_threshold=0.04)
    assert root.children
    # With it off the threshold is the bare structural budget, whatever the
    # sampling: no n_coll dependence at all.
    for n_coll in (1e3, 2e5, 1e9):
        assert root.coarsen_veto_threshold(n_coll) == pytest.approx(
            AMR['info_loss_coarsen_threshold'])


def test_noise_aware_floor_merges_what_the_constant_threshold_vetoes():
    """The behaviour change the floor was built for, on the tree that stalled.

    A BKW tree relaxed at cheap n_coll is exactly the regime the constant
    threshold cannot serve: the per-particle noise floor is ~1/(mass*n_coll),
    so at N_COLL=4e4 it sits well above 2e-4 and every low-mass family is
    vetoed on measurement error. With the floor modelled, those families merge.

    Asserted as a DIRECTION rather than a leaf count -- the count depends on
    seed and step budget, but "strictly more merging, and only merging" is
    structural. The physics cost of those extra merges is the separate
    question the config table answers; here the point is only that the switch
    does what it claims.
    """
    from src.config_0d import AMR

    counts = {}
    for noise_aware in (False, True):
        root = build_tree(IC.bkw, kl_threshold=KL_FINE)
        # Pinned to 'kl': this is a test of the KL variant's floor, and the
        # shipped criterion is 'moment', which ignores coarsen_noise_aware.
        relax(root, 25, n_coll=N_COLL, coarsen=True,
              amr_cfg={**AMR, 'coarsen_criterion': 'kl',
                       'coarsen_noise_aware': noise_aware})
        counts[noise_aware] = len(root.get_leaves())

    assert counts[False] == 176, 'constant threshold should hold this tree'
    assert counts[True] < counts[False], (
        f'noise-aware floor merged nothing the constant threshold vetoed '
        f'({counts[True]} vs {counts[False]} leaves) — the criterion is not '
        'reaching the coarsen decision at all')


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


def test_beam_marginals_match_their_3d_forms():
    """Same guard as above for the two anisotropic ICs' marginals.

    heat_flux is the one that can go wrong quietly: its beams carry different
    betas, so the marginal is NOT the slice rescaled and a copied formula would
    still integrate to 1 while weighting the two beams as (beta/pi)^1.5 instead
    of sqrt(beta/pi).
    """
    v = np.linspace(-8, 8, 321)
    Y, Z = np.meshgrid(v, v, indexing='ij')
    for f3, fm in ((IC.bimodal, IC.bimodal_marginal_x),
                   (IC.heat_flux, IC.heat_flux_marginal_x)):
        for vx in (0.0, 0.5, -1.3):
            num = np.trapezoid(np.trapezoid(f3(vx, Y, Z), v), v)
            assert num == pytest.approx(fm(np.array([vx]))[0], rel=1e-6)


def test_initial_condition_registry():
    f = IC.get_initial_condition('bimodal', u=2.0)
    assert f(2.0, 0.0, 0.0) > f(0.0, 0.0, 0.0), 'u override must take effect'
    assert IC.get_initial_condition('bkw') is IC.bkw
    assert IC.get_initial_condition('heat_flux') is IC.heat_flux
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

    rate 1/2 follows from the pseudo-Maxwell operator (omega=1, isotropic
    scattering) with no assumption about f, so it does not care how well the
    groups represent the (strongly anisotropic) bimodal shape. A wrong sigma coefficient, a wrong g exponent,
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


def test_bkw_m6_matches_direct_integration():
    """The closed form <v^6> = (105/8) K^2 (3-2K) against quadrature on f.

    Derived by hand from the isotropic integral, so it gets checked against the
    distribution it claims to be a moment of rather than against itself.
    """
    from scipy.integrate import quad
    for K in (0.6, 0.75, 0.9, 1.0):
        num = quad(lambda v: 4*np.pi * v**8 * IC.bkw(v, 0.0, 0.0, K=K),
                   0, 40)[0]
        closed = (105.0 / 8.0) * K**2 * (3.0 - 2.0 * K)
        assert num == pytest.approx(closed, rel=1e-10), f'K={K}'

    # At equilibrium m6 must hit the Maxwellian value for m2 = 3/2.
    assert IC.bkw_m6(1e6) == pytest.approx(105.0 / 8.0, rel=1e-9)


def test_m6_deficit_is_not_a_pure_exponential():
    """Pins why the fitted-rate annotation stays on m4 only.

    m4's deficit is (15/4)(1-K)^2 -- exactly exp(-t/3). m6's is
    (105/8)(3 eps^2 - 2 eps^3) with eps = 1-K, whose log-derivative is
    (1-eps)/(3-2eps): 0.273 at the eps = 0.4 the run starts from, rising to
    1/3 as eps -> 0. So it approaches the asymptotic rate FROM BELOW, and a
    single exponential fitted over the run reports something slower than 1/3.
    Quoting that against 1/3 would report the cubic term as a rate error,
    which is what this test exists to prevent.
    """
    t = np.linspace(0.0, 3.0, 61)
    d4 = 3.75 - IC.bkw_m4(t)
    d6 = 105.0 / 8.0 - IC.bkw_m6(t)

    assert decay_rate(t, d4) == pytest.approx(IC.M4_DEFICIT_DECAY_RATE,
                                              rel=1e-6)
    r6 = decay_rate(t, d6)
    assert r6 < IC.M4_DEFICIT_DECAY_RATE * 0.98, (
        f'expected m6 deficit to decay slower than 1/3 over this window, '
        f'got {r6:.4f}')
    # The instantaneous rate at t=0 is the closed form above; the fit over the
    # window sits between it and 1/3.
    eps0 = 1.0 - IC.BKW_K_MIN
    assert (1 - eps0) / (3 - 2 * eps0) < r6 < IC.M4_DEFICIT_DECAY_RATE

    # ...but asymptotically it is 1/3: measure it late, where eps is small.
    late = np.linspace(20.0, 26.0, 61)
    r6_late = decay_rate(late, 105.0 / 8.0 - IC.bkw_m6(late))
    assert r6_late == pytest.approx(IC.M4_DEFICIT_DECAY_RATE, rel=0.02)


def test_reconstruct_reports_m6_at_the_maxwellian_value():
    """A partitioned Maxwellian's m6 must be the analytic 105/8.

    Same role the m4 check plays for the equilibrium case: it catches a bad
    v^6 weighting or a leaf-sum that drops groups, independently of any BKW
    machinery.
    """
    root = build_tree(IC.maxwellian, kl_threshold=np.inf, force_levels=2)
    got = reconstruct(root)
    assert got['n'] == pytest.approx(1.0, abs=2e-3)
    assert got['m6'] == pytest.approx(105.0 / 8.0, rel=0.02), (
        f"m6 {got['m6']:.4f} vs Maxwellian 13.125")


def test_slice_reproduces_an_exact_maxwellian():
    """Pins slice_x's normalization against a case with a closed form.

    slice_x evaluates f on a LINE through the origin, which needs the full 3-D
    box normalizer rather than the single-axis one marginal_x gets away with.
    That normalizer is built as a PRODUCT of three 1-D quadratures, valid
    because exp(lam.phi) factorizes across axes (lam[4] multiplies
    v^2 = vx^2+vy^2+vz^2). A Maxwellian is the right check: it is represented
    exactly by the maxent form, so any error here is the normalizer's, not the
    closure's -- get the product wrong and this is off by a whole factor.
    """
    root = build_tree(IC.maxwellian, kl_threshold=np.inf, force_levels=2)
    assert len(root.get_leaves()) == 64, 'expected two forced octree levels'

    v = np.linspace(-2.0, 2.0, 41)
    got = slice_x(root, v)
    exact = IC.maxwellian(v, 0.0, 0.0)
    rel = np.max(np.abs(got / exact - 1))
    assert rel < 0.02, f'slice_x off the analytic Maxwellian by {100*rel:.2f}%'


def test_slice_shows_the_hole_the_marginal_cannot():
    """The two shape estimators are not interchangeable, and this says why.

    BKW at K = 3/5 vanishes at v = 0. That hole is a 3-D feature: integrating
    over vy,vz fills it COMPLETELY, so the exact marginal peaks at vx = 0 with
    no dip at all. Any figure claiming to show the hole must therefore use the
    slice, and this pins both halves of that claim so the docstring in
    plot_bkw_closure cannot rot into a false one.
    """
    v = np.linspace(-2.5, 2.5, 401)
    i0 = np.argmin(np.abs(v))

    marg = IC.bkw_marginal_x(v, 0.0)
    assert marg[i0] == pytest.approx(marg.max(), rel=1e-6), \
        'exact marginal should peak at vx=0 -- the hole is not visible in it'

    line = IC.bkw(v, 0.0, 0.0)
    assert line[i0] == pytest.approx(0.0, abs=1e-12)
    assert line.max() > 0.05, 'slice should have real shoulders either side'

    # The reconstruction only partly fills the hole: within a leaf the maxent
    # form cannot vanish at the leaf's own edge, so this is a floor set by the
    # partition, not by MC noise. Asserted as a band -- it must be well below
    # the shoulders (the hole is represented) but non-zero (it is not exact).
    root = build_tree(IC.bkw, kl_threshold=KL_FINE)
    got = slice_x(root, v)
    frac = got[i0] / line.max()
    assert 0.01 < frac < 0.5, (
        f'reconstructed f(0,0,0) is {100*frac:.1f}% of the exact peak; '
        'expected a partly-filled hole')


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


# --------------------------------------------------------------- Prandtl

def test_heat_flux_ic_has_its_documented_moments():
    """The Pr oracle rests on this IC being exactly what its docstring claims.

    Two of these are load-bearing rather than decorative. u = 0 is the
    precondition for BOTH exact rates, so a drift here would silently invalidate
    the oracle rather than fail loudly. And the IC has to carry a heat flux AND
    a deviator at once, which is what lets a single run supply both the
    numerator and the denominator of Pr.
    """
    v = np.linspace(-6.0, 6.0, 161)
    dv = v[1] - v[0]
    X, Y, Z = np.meshgrid(v, v, v, indexing='ij')
    w = IC.heat_flux(X, Y, Z) * dv**3
    v2 = X*X + Y*Y + Z*Z

    assert w.sum() == pytest.approx(1.0, rel=1e-6)
    assert (w*X).sum() == pytest.approx(0.0, abs=1e-9)
    assert (w*v2).sum() == pytest.approx(1.5, rel=1e-6)
    assert (w*X*v2).sum() == pytest.approx(0.58925565, rel=1e-5)
    assert (w*X*X).sum() - (w*Y*Y).sum() == pytest.approx(0.5, rel=1e-5)


def test_euler_correct_inverts_forward_euler():
    """Pure arithmetic guard on the integrator correction Pr is formed from.

    Forward Euler on y' = -ry gives y_n = (1 - r dt)^n, whose log-linear slope
    is -ln(1 - r dt)/dt, not r. The correction has to be exact, because at
    dt = 0.1 the two rates in Pr are inflated by different amounts (+2.6% and
    +1.7%) and the difference does not cancel in the ratio.
    """
    dt = 0.1
    r = IC.HEAT_FLUX_DECAY_RATE
    t = dt * np.arange(30)
    measured = decay_rate(t, (1.0 - r*dt) ** np.arange(30))
    assert measured > r, 'forward Euler must read high'
    assert euler_correct(measured, dt) == pytest.approx(r, rel=1e-12)


def test_more_groups_give_a_better_prandtl():
    """The closure's Pr must converge toward 2/3 as the partition refines.

    This is the sharpest group-count test in the file. Every group is
    re-Maxwellianized each step, so a coarse tree has no within-group freedom
    left to carry heat flux: Q is over-damped, and Pr rises toward the BGK
    value of 1. Only between-group structure can carry it, so the error is a
    direct readout of how much of f the partition actually resolves.

    Asserted as an ordering plus a factor, in the style of the BKW test -- the
    coarse error is ~0.36 in Pr and the fine one several times smaller, so
    seed choice cannot reorder them.

    The deviator rate is checked at BOTH counts on purpose. It is Pr's
    denominator and it is IC-independent, so if it were drifting with group
    count it could manufacture a convergence in the ratio that the heat flux
    had not earned.
    """
    coarse = case_prandtl(n_coll=N_COLL, n_t=20, kl_threshold=0.04,
                          spacing=0.025)
    fine = case_prandtl(n_coll=N_COLL, n_t=20, kl_threshold=KL_PR_FINE,
                        spacing=0.025)
    assert fine['n_groups'] > coarse['n_groups']

    for r in (coarse, fine):
        assert r['rate_tau'] == pytest.approx(IC.DEVIATOR_DECAY_RATE, rel=0.12), (
            f"deviator rate off at {r['n_groups']} groups: {r['rate_tau']:.4f}")

    e_coarse = abs(coarse['pr'] - IC.PRANDTL)
    e_fine = abs(fine['pr'] - IC.PRANDTL)
    assert e_fine < e_coarse / 2.0, (
        f"refinement did not improve Pr: {coarse['pr']:.3f} "
        f"({coarse['n_groups']}g) -> {fine['pr']:.3f} ({fine['n_groups']}g)")


def test_coarse_prandtl_is_bgk_like():
    """Pins the diagnosis, not just the symptom.

    At the shipped KL threshold the closure does not merely have a Pr error --
    it lands near the BGK value of 1, which is the signature of a single
    relaxation rate serving both stress and heat flux. Guarding the direction
    (Pr > 1 rather than < 2/3) keeps the interpretation in the suite: the
    closure OVER-damps heat flux, it does not under-damp it.
    """
    r = case_prandtl(n_coll=N_COLL, n_t=20, kl_threshold=0.04, spacing=0.025)
    assert r['pr'] > 0.85, f"expected BGK-like Pr near 1, got {r['pr']:.3f}"
    assert r['rate_q'] > 1.4 * IC.HEAT_FLUX_DECAY_RATE, (
        'the error must be an over-damped heat flux, not a slow deviator')
