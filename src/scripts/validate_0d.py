"""Validate the 0-D homogeneous relaxation against exact pseudo-Maxwell results.

WHAT THIS SCORES
----------------
The 0-D driver runs omega=1 with sigma_coeff_hat=1, i.e. sigma_T*g = 1, and
alpha=1, i.e. isotropic scattering: the PSEUDO-Maxwell (isotropic Maxwell)
model, not the inverse-fifth-power potential. sigma_T*g = const is the property
that closes the Boltzmann collision operator in the moments; the isotropic
kernel is what fixes the particular constants below. That gives three exact
oracles (derived in physics/initial_conditions, which also owns the rate
constants; full derivation and literature map in
docs/maxwell_molecule_rates.tex):

  equilibrium  a Maxwellian is a fixed point -- nothing may move but MC noise
  bimodal      the stress deviator decays at exactly rate 1/2, for ANY u=0 IC
  bkw          <v^4>'s deficit below 15/4 decays at exactly rate 1/3, and the
               full f(vx) is known analytically at every t

The bimodal case is the sharpest test of the COLLISION KERNEL and the time
normalization: rate 1/2 follows from the operator alone, so a wrong sigma
coefficient, a wrong dt, or a bad pair-sampling weight shows up directly as a
wrong slope. The BKW case is the sharpest test of the multi-group CLOSURE: m4
is not one of the five moments the solver transports, so reproducing its
relaxation is a genuine prediction, and its error is a function of group count.

Both are reported as an exponential rate fitted over the run, not as a
pointwise error, because a rate is insensitive to the initial representation
error -- an 8-group tree starts with m4 already 9.5% high, and comparing raw
values would conflate that static error with the dynamic one.

FIXED PARTITION BY DESIGN
-------------------------
relax() does NOT run the driver's split/coarsen logic. The point is to score
the closure at a KNOWN group count; with runtime AMR active the group count
moves during the run and "error at N groups" stops meaning anything. Use the
driver itself to exercise the adaptive path.

USAGE
-----
    python -m src.scripts.validate_0d                      # all cases, table
    python -m src.scripts.validate_0d --case bkw --plot
    python -m src.scripts.validate_0d --convergence --plot # group-count study
"""
import argparse
import os
import sys

import numpy as np
from numba import types

from ..config_0d import AMR, COLLISION_PARAMS, MASTER_GRID, VELOCITY_SPACE
from ..amr import (VelocityGroup, fit_maxent_weights, initial_refine,
                   mu_is_realizable)
from ..amr.group import _axis_grid_for_leaf
from ..physics.grid import calculate_velocity_grid
from ..physics.collide import collide, seed_collide
from ..physics import initial_conditions as IC

KEY_TYPE = types.UniTuple(types.int64, 2)
DOMAIN = np.array(MASTER_GRID['bounds'], dtype=float)

PLOT_DIR = 'plots'

# Palette (see memory project_figure_palette -- validated with the dataviz
# skill's checker, do not re-pick by eye). Two colour jobs here:
#   * the exact solution is the REFERENCE, not a peer series -> neutral ink
#   * group count is an ORDINAL ladder (8 -> 176 -> 680 ...) -> one hue stepped
#     light->dark, so the reader sees the refinement order in the colour
# Endpoints are the validated violet ramp; intermediate steps are interpolated
# between them, which keeps lightness monotone by construction.
INK = '#0b0b0b'
RAMP_LIGHT = '#9085e9'
RAMP_MID = '#6d5fc8'
RAMP_DARK = '#4a3aa7'


def ordinal_ramp(n):
    """n colours light->dark along the validated violet ramp (coarse->fine)."""
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list('mgme', [RAMP_LIGHT, RAMP_DARK])
    if n == 1:
        return [RAMP_DARK]
    return [cmap(i / (n - 1)) for i in range(n)]


# ----------------------------------------------------------------- harness

def build_tree(f0, kl_threshold=None, max_depth=4, spacing=None,
               force_levels=0, refine=True):
    """Build and initially refine a velocity-space tree on f0.

    force_levels > 0 splits every leaf that many times unconditionally AFTER
    initial_refine. That exists for the equilibrium case: a Maxwellian has
    KL(f0 || Maxent) = 0 identically, so initial_refine correctly never splits
    it and would leave a single group -- which is a trivially exact fixed point
    and tests nothing about the group machinery. Forcing the split is what
    makes "does a partitioned Maxwellian stay put?" a real question.
    """
    VelocityGroup.set_amr_config(AMR)
    grid = dict(MASTER_GRID)
    if spacing is not None:
        grid['spacing'] = (spacing,) * 3
    VelocityGroup.set_master_grid(grid)

    cx_vec, cy_vec, cz_vec, cx, cy, cz = calculate_velocity_grid(VELOCITY_SPACE)
    root = VelocityGroup(bounds=DOMAIN, depth=0, max_depth=max_depth,
                         split_axes=AMR['split_axes'], split_mode='octree')

    kl = AMR['KL_threshold'] if kl_threshold is None else kl_threshold
    if refine:
        initial_refine(root, f0, cx, cy, cz, cx_vec, cy_vec, cz_vec,
                       kl, max_depth + 1)
    else:
        # Still need moments + a fit on the single root leaf.
        initial_refine(root, f0, cx, cy, cz, cx_vec, cy_vec, cz_vec,
                       np.inf, 1)

    for _ in range(force_levels):
        for leaf in list(root.get_leaves()):
            if not leaf.is_empty:
                leaf.split(0)

    return root


def reconstruct(root):
    """Moments of the reconstructed f, by sample sum over every leaf.

    Sample sums rather than the analytic erf moments of each leaf's lam: these
    are the weights collide() actually draws from, so this is the state the
    simulation is really carrying. (The two differ by the leaf-level quadrature
    error, which is the same quantity the midpoint-node fix bounded.)

    n / ux / m2 are collision invariants; Pij, m4 and m6 are the closure's
    predictions for moments it does not transport. m6 is the more demanding of
    the two scalars -- further from the transported five, and weighted toward
    the tails, where a leaf's maxent shape is least constrained by its own
    moments.

    A leaf with no valid fit (is_empty, or never fitted) contributes through
    its mu instead of through samples it does not have. For n / ux / m2 that
    is not an approximation -- mu IS those moments, exactly, and collide plus
    the Euler step conserve their sum to 1e-15 -- so counting them here is
    what keeps the reconstruction from silently shedding the mass such leaves
    still hold. Pij and m4 need a SHAPE inside the box, which an unfitted leaf
    has no claim to, so they get nothing; at the ~1e-6 masses involved that is
    far better than crediting them a stale one.
    """
    out = dict(n=0.0, ux=0.0, m2=0.0, Pxx=0.0, Pyy=0.0, Pzz=0.0,
               Pxy=0.0, qx=0.0, m4=0.0, m6=0.0)
    for leaf in root.get_leaves():
        if leaf.is_empty or leaf.w is None:
            if leaf.mu is not None:
                out['n'] += leaf.mu[0]
                out['ux'] += leaf.mu[1]
                out['m2'] += leaf.mu[4]
            continue
        w, x, y, z = leaf.w, leaf.x_s, leaf.y_s, leaf.z_s
        v2 = x*x + y*y + z*z
        out['n'] += w.sum()
        out['ux'] += (w * x).sum()
        out['m2'] += (w * v2).sum()
        out['Pxx'] += (w * x * x).sum()
        out['Pyy'] += (w * y * y).sum()
        out['Pzz'] += (w * z * z).sum()
        out['Pxy'] += (w * x * y).sum()
        # Q_x = <v_x v^2>: the heat flux at u = 0, and like Pij and m4 a moment
        # the solver does not transport. Its exact 1/3 decay is the numerator
        # of the Prandtl oracle (case_prandtl).
        out['qx'] += (w * x * v2).sum()
        out['m4'] += (w * v2 * v2).sum()
        out['m6'] += (w * v2 * v2 * v2).sum()
    # Deviator component actually compared against exp(-t/2). Using
    # Pxx - Pyy rather than Pxx - m2/3 keeps it independent of any drift in the
    # trace, so a conservation defect cannot masquerade as a rate error.
    out['dev'] = out['Pxx'] - out['Pyy']
    return out


def entropy(root):
    """S = -int f ln f d^3v over the whole tree, on the fit's own quadrature.

    The weights w are MASSES at the leaf's midpoint nodes (sum w = leaf n), not
    densities, so the density at a node is w/dV and

        S = -sum_i w_i ln(w_i / dV)

    with dV the node cell volume of that leaf. Getting that dV from anywhere
    but _axis_grid_for_leaf would be the lam[0]-grid-desync bug in another
    costume: w is only normalized against the nodes THAT function generates, so
    a locally re-derived spacing that disagrees puts a constant n*ln(ratio)
    offset into every leaf. Hence the import rather than (hi-lo)/round(...)
    inlined here.

    Equivalently -lam.mu + n ln dV, since w = exp(lam.phi) after a successful
    fit; the sample form is used because it also holds for a leaf whose lam is
    stale, and because it is the same sum reconstruct() takes its moments from.

    This is the entropy of the RECONSTRUCTION, which is what the multi-group
    state actually is. Maxent maximizes entropy at fixed moments, so it is an
    upper bound on the entropy of any f with the same per-leaf moments -- the
    curve should sit ABOVE the exact one and come down toward it as the
    partition refines. A coarse partition is not a small perturbation of this:
    one group is a single Maxwellian, whose entropy is the ceiling BKW_S_EQ
    from t = 0.

    Leaves with no valid fit are SKIPPED rather than credited from mu, on the
    same grounds as reconstruct()'s Pij and m4: entropy needs a shape inside
    the box, and an unfitted leaf has no claim to one. Measured on a 176-leaf
    BKW run, that is 1 leaf holding 3e-7 of the mass at n_coll = 5e4 -- far
    below anything read off this -- though it grows to 8 leaves and 2.5e-4 at
    n_coll = 500, where the fits fail far more often.

    The bound is worth stating carefully because MC noise breaks it: S is
    CONCAVE in mu, so noisy moments cost entropy in the mean, and a cheap run
    can put the reconstruction BELOW the true entropy. The effect scales
    ~1/n_coll (-0.022 nats at n_coll = 500, -0.002 at 5e3, +0.001 at 5e4 on the
    same tree), so it is a sampling artefact, not a closure statement.
    """
    S = 0.0
    for leaf in root.get_leaves():
        if leaf.is_empty or leaf.w is None:
            continue
        dV = 1.0
        for dx, (lo, hi) in ((VelocityGroup._dx_master, leaf.xbounds),
                             (VelocityGroup._dy_master, leaf.ybounds),
                             (VelocityGroup._dz_master, leaf.zbounds)):
            dV *= (hi - lo) / len(_axis_grid_for_leaf(dx, lo, hi))
        w = leaf.w
        pos = w > 0.0
        S -= float(np.sum(w[pos] * np.log(w[pos] / dV)))
    return S


def marginal_x(root, vx):
    """Reconstructed f(vx) = int f dvy dvz, evaluated analytically per leaf.

    Do NOT do this by histogramming leaf sample weight onto a shared vx grid.
    Every leaf carries its OWN midpoint node spacing, so the point masses are
    not uniformly spread in vx: bins that catch nodes from several leaves come
    out too high and bins that catch none come out empty. That produced a
    marginal roughly 2x too tall with holes in it.

    Each leaf's reconstruction is w = exp(lam.phi) with
    phi = [1, vx, vy, vz, v^2], which factorizes across axes, so the vy and vz
    integrals are constants that cancel against the leaf's own normalization:

        f_leaf(vx) = mu[0] * e^(lam1 vx + lam4 vx^2) / Int_box e^(lam1 u + lam4 u^2) du

    DO NOT assume lam[4] < 0 here. On a bounded box the maxent fit is free to
    come back INVERTED (lam[4] > 0, density rising toward the walls), and for
    BKW that is not an edge case: it is how the method represents the hole at
    v = 0. In the 176-group tree, 64 leaves carrying 28% of the mass fit with
    lam[4] >= 0. An earlier version of this function guarded on beta > 0 and
    silently skipped every one of them, which made the marginal's core come out
    ~40% low while its tails matched perfectly. So the normalizing integral is
    done by quadrature, valid for either sign, instead of via the erf form.
    (Same reason maxent.solve_group_newton_analytic, which hard-requires
    beta > 0, is not applicable to the 0-D path.)

    Scaling by the leaf's own mu[0] rather than by exp(lam[0]) is deliberate:
    lam[0] is calibrated against the SAMPLE sum on the leaf's grid, not against
    the continuous integral, so using it directly would reintroduce a per-leaf
    quadrature offset.
    """
    vx = np.asarray(vx, float)
    out = np.zeros_like(vx)
    for leaf in root.get_leaves():
        if leaf.is_empty or leaf.w is None or leaf.mu is None:
            continue
        lam = leaf.lam
        if not np.all(np.isfinite(lam)) or leaf.mu[0] <= 0:
            continue
        lo, hi = leaf.xbounds
        u = np.linspace(lo, hi, 257)
        e_u = lam[1]*u + lam[4]*u*u
        shift = e_u.max()          # factor out the peak so exp cannot overflow
        norm = np.trapezoid(np.exp(e_u - shift), u)
        if not (norm > 0):
            continue
        inside = (vx >= lo) & (vx <= hi)
        if not np.any(inside):
            continue
        e_v = lam[1]*vx[inside] + lam[4]*vx[inside]**2 - shift
        out[inside] += leaf.mu[0] * np.exp(e_v) / norm
    return out


def _axis_log_norm(lam1, lam4, lo, hi, n=257):
    """log Int_lo^hi exp(lam1 u + lam4 u^2) du, by quadrature.

    Quadrature rather than the erf closed form for the same reason marginal_x
    uses it: on a bounded box the maxent fit may come back with lam4 >= 0, for
    which the erf form is not valid. The peak is factored out before exp so a
    steep leaf cannot overflow.
    """
    u = np.linspace(lo, hi, n)
    e_u = lam1 * u + lam4 * u * u
    shift = e_u.max()
    q = np.trapezoid(np.exp(e_u - shift), u)
    return (shift + np.log(q)) if q > 0 else -np.inf


def slice_x(root, vx):
    """Reconstructed f(vx, 0, 0): a LINE through the origin, not a marginal.

    Why this and not marginal_x: BKW's defining feature at K = 3/5 is that f
    VANISHES at v = 0 (see initial_conditions.BKW_K_MIN). That hole is a 3-D
    feature and integrating it out kills it completely -- the exact marginal
    f(vx) peaks at vx = 0 with no dip whatsoever, so a marginal cannot show
    whether the closure represents the hole at all. This slice can: the exact
    value at the origin is 0 and rises to a shell maximum away from it.

    The reconstruction w = exp(lam.phi) with phi = [1, vx, vy, vz, v^2]
    factorizes across axes, since lam[4] multiplies v^2 = vx^2+vy^2+vz^2:

        w(vx,vy,vz) = e^lam0 * g(vx;lam1) * g(vy;lam2) * g(vz;lam3),
        g(u;a) = exp(a u + lam4 u^2)

    so the box integral is a PRODUCT of three 1-D integrals and
    f(vx,0,0) = mu[0] * g(vx;lam1) / (Gx Gy Gz), using g(0)=1. Scaling by the
    leaf's mu[0] rather than exp(lam[0]) is deliberate -- lam[0] is calibrated
    against the sample sum on the leaf's own grid, not the continuous integral
    (memory project_lam0_grid_convention).

    ON THE SEAM: only leaves whose y AND z boxes contain 0 contribute, and with
    a domain centred on the origin, 0 is itself a split boundary. The half-open
    [lo, hi) convention below therefore takes a ONE-SIDED limit at that seam,
    where the piecewise reconstruction need not be continuous. That is the
    honest value of this estimator, not an artifact to be smoothed away, but it
    does mean small jumps here are representation error rather than noise.
    """
    vx = np.asarray(vx, float)
    out = np.zeros_like(vx)
    for leaf in root.get_leaves():
        if leaf.is_empty or leaf.w is None or leaf.mu is None:
            continue
        lam = leaf.lam
        if not np.all(np.isfinite(lam)) or leaf.mu[0] <= 0:
            continue
        ylo, yhi = leaf.ybounds
        zlo, zhi = leaf.zbounds
        if not (ylo <= 0.0 < yhi and zlo <= 0.0 < zhi):
            continue
        lo, hi = leaf.xbounds
        log_norm = (_axis_log_norm(lam[1], lam[4], lo, hi)
                    + _axis_log_norm(lam[2], lam[4], ylo, yhi)
                    + _axis_log_norm(lam[3], lam[4], zlo, zhi))
        if not np.isfinite(log_norm):
            continue
        inside = (vx >= lo) & (vx < hi)
        if not np.any(inside):
            continue
        e_v = lam[1]*vx[inside] + lam[4]*vx[inside]**2
        out[inside] += leaf.mu[0] * np.exp(e_v - log_norm)
    return out


def family_m46(leaves):
    """(m4, m6) contributed by `leaves`, counted exactly as reconstruct() does.

    Unfitted leaves contribute NOTHING, on reconstruct()'s own grounds: m4 and
    m6 need a shape inside the box and an unfitted leaf has no claim to one.
    That is not a rounding choice here -- it is why a merge that revives frozen
    children reads as a moment GAIN rather than a loss, and so why a coarsening
    run can score better on m4 than the coarsening-off control.
    """
    m4 = m6 = 0.0
    for l in leaves:
        if l.is_empty or l.w is None:
            continue
        v2 = l.x_s * l.x_s + l.y_s * l.y_s + l.z_s * l.z_s
        m4 += float(np.sum(l.w * v2 * v2))
        m6 += float(np.sum(l.w * v2 * v2 * v2))
    return m4, m6


def _decision_row(t, parent, children, n_total, gate):
    """The part of a decision record that every gate can fill in."""
    merged_n = sum(float(c.mu[0]) for c in children if c.mu is not None)
    return {'t': float(t), 'gate': gate, 'depth': float(parent.depth),
            'merged_n': merged_n,
            'phi': merged_n / n_total if n_total > 0 else 0.0,
            'n_children': float(len(children)),
            'n_unfitted': float(sum(1 for c in children
                                    if c.is_empty or c.w is None))}


def coarsen_pass(root, t, amr_cfg=None, n_coll=None, on_decision=None):
    """One coarsening sweep, mirroring the driver's (boltzmann_collision.py).

    Kept here so the coarsening tests exercise the same decision logic the
    driver uses rather than a re-implementation that could drift from it.
    Returns the number of merges applied.

    n_coll must be the value the caller is actually colliding with: the veto
    threshold carries an MC-noise term that scales as 1/n_coll, so passing the
    config default while relaxing at a cheaper setting would apply a criterion
    stricter than the run deserves and nothing would merge.

    `on_decision`, when given, is called once per candidate family with a dict:
    which gate it died at, and for families reaching the criterion the mass
    fraction, measured loss, predicted cost, verdict, and -- for merges
    actually applied -- the m4/m6 change that merge really caused. Purely
    diagnostic. The decision path is IDENTICAL with and without it; only the
    moment bookkeeping is skipped when it is off, since it costs a pass over
    the family's samples per candidate. Consumed by plot_coarsen_metric.py.
    """
    cfg = AMR if amr_cfg is None else amr_cfg
    rate_threshold = cfg['rate_coarsen_threshold']
    n_coll = COLLISION_PARAMS['n_coll'] if n_coll is None else n_coll
    expected = 8 if cfg.get('split_mode', 'binary') == 'octree' else 2
    # Total mass, for the mass fraction the 'moment' criterion needs. Taken
    # from mu (not from the fits) so empty leaves still count -- they hold
    # mass, and a family's share of the tree is what sets its moment cost.
    n_total = sum(float(l.mu[0]) for l in root.get_leaves()
                  if l.mu is not None)

    # Normalizers for the per-merge moment deltas, taken ONCE per sweep rather
    # than per candidate: the families merged in one sweep are disjoint and the
    # global m4/m6 barely move across it, while re-summing every leaf per
    # candidate would cost more than the sweep.
    m4_tot, m6_tot = family_m46(root.get_leaves()) if on_decision else (0., 0.)

    merges, seen = 0, set()
    for leaf in list(root.get_leaves()):
        parent = leaf.parent
        if parent is None or id(parent) in seen:
            continue
        seen.add(id(parent))
        children = parent.children
        if parent.is_leaf() or len(children) != expected:
            continue
        if not all(c.is_leaf() for c in children):
            continue
        if not all(c.can_coarsen(t) for c in children):
            if on_decision is not None:
                on_decision(_decision_row(t, parent, children, n_total,
                                          'lifetime'))
            continue
        if not all(c.rate_ema < rate_threshold for c in children):
            if on_decision is not None:
                on_decision(_decision_row(t, parent, children, n_total,
                                          'rate'))
            continue
        # Split off the loss from the verdict only so the diagnostic can see
        # it; coarsen_allowed receives exactly what it received before.
        dS = parent.coarsen_info_loss()
        allow, score, thr = parent.coarsen_allowed(dS, n_coll, n_total, cfg)
        rec = None
        if on_decision is not None:
            rec = _decision_row(t, parent, children, n_total, 'metric')
            rec.update(dS=float(dS), score=float(score), thr=float(thr),
                       allow=float(bool(allow)), applied=0.0,
                       dm4=np.nan, dm6=np.nan)
        if not allow:
            if rec is not None:
                on_decision(rec)
            continue                      # structure veto
        pre4, pre6 = family_m46(children) if rec is not None else (0., 0.)
        applied = parent.merge_children(current_t=t)
        if applied:
            merges += 1
        if rec is not None:
            rec['applied'] = float(bool(applied))
            if applied:
                # Relative to the WHOLE tree's m4/m6: y_hat predicts the error
                # the merge introduces globally, so the measurement it is
                # scored against has to be global too.
                post4, post6 = family_m46([parent])
                rec['dm4'] = (post4 - pre4) / m4_tot if m4_tot else np.nan
                rec['dm6'] = (post6 - pre6) / m6_tot if m6_tot else np.nan
            on_decision(rec)
    return merges


def relax(root, n_t, dt=None, n_coll=None, seed=0, record=None, coarsen=False,
          amr_cfg=None, on_decision=None):
    """Run the collide -> Euler -> refit cycle on a fixed partition.

    `coarsen=True` additionally runs the driver's coarsen sweep each step, and
    with it the AMR signal updates (update_rate / accumulate_kl) the sweep's
    gates read. Default stays False: scoring "error at N groups" needs N to
    hold still. Splitting is never run here either way, so a coarsening run
    measures the merge criterion in ISOLATION -- which is the right unit for
    judging that criterion, but note the driver's split pass cannot rescue a
    tree this over-coarsens either: its gates sit far above anything 0-D
    relaxation produces (see AMR['coarsen_noise_aware'] in config_0d).

    `amr_cfg` overrides the config the coarsen sweep reads, for tests that need
    a criterion variant without mutating the shipped AMR dict.

    `on_decision` is forwarded to coarsen_pass; it is inert unless coarsen is
    True, since there are no merge decisions to report otherwise.

    Mirrors the driver's inner loop (same collide call, same forward Euler on
    mu, same stale-fit-on-failure fallback, same empty-leaf reactivation) minus
    the AMR split and coarsen passes -- see the module docstring for why.

    The reactivation branch matters more than it looks. bounds_list is handed
    to collide covering EVERY leaf including empty ones, precisely so that
    post-collision velocities landing in an empty octant deposit there instead
    of falling back onto leaf 0. That mass is then invisible to reconstruct()
    until the leaf is refitted, so skipping reactivation shows up as a
    conservation defect that is really just unaccounted mass -- and it is not
    a corner case: a BKW tree at KL=0.002 is 512 empty leaves out of 680.
    """
    dt = COLLISION_PARAMS['dt'] if dt is None else dt
    n_coll = COLLISION_PARAMS['n_coll'] if n_coll is None else n_coll

    seed_collide(seed)
    hist = []
    n_fit_failures = 0

    for step in range(n_t):
        leaves = root.get_leaves()
        row = {'t': step * dt, 'n_groups': len(leaves), **reconstruct(root)}
        if record is not None:
            record(step, root, row)
        hist.append(row)

        bounds_list = np.array([[l.xbounds[0], l.xbounds[1],
                                 l.ybounds[0], l.ybounds[1],
                                 l.zbounds[0], l.zbounds[1]] for l in leaves])
        active = [l for l in leaves if not l.is_empty]
        x_f = np.concatenate([l.x_s for l in active])
        y_f = np.concatenate([l.y_s for l in active])
        z_f = np.concatenate([l.z_s for l in active])
        w_f = np.concatenate([l.w for l in active])

        coll = np.array(collide(
            x_f, y_f, z_f, w_f, len(w_f), bounds_list, len(leaves), n_coll,
            DOMAIN[0, 0], DOMAIN[0, 1], DOMAIN[1, 0], DOMAIN[1, 1],
            DOMAIN[2, 0], DOMAIN[2, 1], KEY_TYPE, 1.0,
            COLLISION_PARAMS['omega'], COLLISION_PARAMS['alpha']))

        mu_total_norm = np.linalg.norm(sum(l.mu for l in leaves))
        for i, leaf in enumerate(leaves):
            leaf.mu = leaf.mu + dt * coll[:, i]
            if coarsen:
                leaf.update_rate(coll[:, i], dt, mu_total_norm)

        for leaf in leaves:
            if leaf.is_empty:
                if leaf.mu[0] >= leaf.n_threshold:
                    leaf.reactivate(current_t=step)
                continue
            res = fit_maxent_weights(leaf.mu, leaf.xbounds, leaf.ybounds,
                                     leaf.zbounds, leaf.lam)
            if res is None:
                # Retry COLD before giving up. The warm start is the leaf's own
                # lam, which is usually the best guess and usually converges
                # faster -- but when the leaf's moments have moved a long way
                # (a merge, or a big collision deposit) it can sit far from the
                # new optimum and Newton fails from there while zeros converge
                # fine. merge_children already warm-starts from zeros for this
                # exact reason; this is the same hazard on the per-step refit.
                # Left unretried it is not a transient: the stale lam is also
                # the next step's warm start, so the leaf can stay stuck
                # indefinitely, and reconstruct() keeps summing a shape that no
                # longer matches its mu. One such leaf holding 1.7e-4 of the
                # mass put the reconstructed energy 8e-4 below the (exactly
                # conserved) sum(mu) on a 127-leaf bimodal run.
                res = fit_maxent_weights(leaf.mu, leaf.xbounds, leaf.ybounds,
                                         leaf.zbounds, np.zeros(5))
            if res is None:
                n_fit_failures += 1
                # Same split as the driver: unrealizable mu -> empty (the
                # failure is permanent, and a frozen w would keep counting
                # mass mu has lost); feasible mu -> keep the stale fit and
                # retry next step.
                if not mu_is_realizable(leaf.mu, leaf.n_threshold):
                    leaf.is_empty = True
                continue
            leaf.w, leaf.lam, leaf.x_s, leaf.y_s, leaf.z_s = res
            if coarsen:
                leaf.accumulate_kl()

        if coarsen:
            coarsen_pass(root, step, amr_cfg=amr_cfg, n_coll=n_coll,
                         on_decision=on_decision)

    hist.append({'t': n_t * dt, 'n_groups': len(root.get_leaves()),
                 **reconstruct(root)})
    for row in hist:
        row['n_fit_failures'] = n_fit_failures
    return hist


def decay_rate(t, y):
    """Least-squares exponential decay rate from a log-linear fit of y(t).

    Returns +inf if y ever changes sign or hits zero, which is the honest
    answer for a signal that has fallen into the noise floor rather than a
    fitted rate through it.
    """
    t = np.asarray(t, float)
    y = np.asarray(y, float)
    if np.any(y <= 0) or y.size < 3:
        return np.inf
    slope = np.polyfit(t, np.log(y), 1)[0]
    return -slope


def column(hist, key):
    return np.array([h[key] for h in hist])


def euler_correct(rate, dt):
    """Undo forward Euler's inflation of a measured exponential decay rate.

    Stepping y' = -r y with forward Euler gives y_{n+1} = y_n (1 - r dt), so a
    log-linear fit reports -ln(1 - r dt)/dt, not r. Inverting,

        r = (1 - exp(-r_measured dt)) / dt

    At dt = 0.1 that is +2.6% on the deviator's 1/2 and +1.7% on the heat
    flux's 1/3. Both biases are small, but they do NOT cancel in the ratio --
    they push Pr about 0.9% low -- which is the same order as the closure error
    that remains at the fine end of the group sweep. Hence correcting each rate
    before forming Pr, and reporting the raw ratio alongside so the correction
    is auditable rather than load-bearing.
    """
    return (1.0 - np.exp(-rate * dt)) / dt


# ------------------------------------------------------------------- cases

def case_equilibrium(n_coll=100000, n_t=20, force_levels=2, dt=None, **kw):
    """A partitioned Maxwellian must be a fixed point.

    Two forced octree levels = 64 groups, all carved out of one Maxwellian.
    Checks (a) the partition itself is lossless -- the 64-group m4 must equal
    the 1-group value, since a Maxwellian restricted to a sub-box is still
    exactly representable by that box's Maxent fit -- and (b) nothing drifts
    once collisions run.
    """
    f0 = IC.maxwellian
    single = build_tree(f0, refine=False, force_levels=0, **kw)
    multi = build_tree(f0, refine=False, force_levels=force_levels, **kw)

    m4_single = reconstruct(single)['m4']
    m4_multi = reconstruct(multi)['m4']

    hist = relax(multi, n_t, dt=dt, n_coll=n_coll)
    n0, m2_0 = hist[0]['n'], hist[0]['m2']
    dn = np.abs(column(hist, 'n') - n0).max() / n0
    dm2 = np.abs(column(hist, 'm2') - m2_0).max() / m2_0
    dev = np.abs(column(hist, 'dev')).max()
    dm4 = np.abs(column(hist, 'm4') / hist[0]['m4'] - 1).max()

    return {
        'case': 'equilibrium',
        'n_groups': hist[0]['n_groups'],
        'partition_exactness': abs(m4_multi - m4_single) / m4_single,
        'drift_n': dn, 'drift_m2': dm2, 'drift_m4': dm4,
        'max_deviator': dev,
        'hist': hist,
    }


def case_bimodal(n_coll=100000, n_t=25, kl_threshold=None, dt=None, **kw):
    """Stress deviator must decay at exactly rate 1/2 (pseudo-Maxwell)."""
    f0 = IC.bimodal
    root = build_tree(f0, kl_threshold=kl_threshold, **kw)
    hist = relax(root, n_t, dt=dt, n_coll=n_coll)
    dt = COLLISION_PARAMS['dt'] if dt is None else dt

    t = column(hist, 't')
    dev = column(hist, 'dev')
    raw = decay_rate(t, dev)
    # Reported in continuous time, like case_prandtl's, so that rows measured
    # at different dt are comparable and the residual is a property of the
    # collision routine rather than of the integrator. The deviator is a clean
    # single exponential, which is what makes euler_correct exact here.
    rate = euler_correct(raw, dt)
    exact = IC.DEVIATOR_DECAY_RATE

    return {
        'case': 'bimodal',
        'n_groups': hist[0]['n_groups'],
        'rate': rate, 'rate_exact': exact, 'rate_raw': raw,
        'rate_error': rate / exact - 1.0,
        'drift_n': np.abs(column(hist, 'n') / hist[0]['n'] - 1).max(),
        'drift_m2': np.abs(column(hist, 'm2') / hist[0]['m2'] - 1).max(),
        'hist': hist,
    }


def case_bkw(n_coll=100000, n_t=20, kl_threshold=None, K0=IC.BKW_K_MIN,
             dt=None, **kw):
    """<v^4> must track the exact BKW solution, deficit decaying at rate 1/3.

    Two separate errors are reported and they mean different things:
      m4_error_t0   how well N groups REPRESENT the BKW f0 at all (static)
      rate_error    how well the closure REPRODUCES its relaxation (dynamic)
    A single group gets the second trivially right and the first badly wrong, so
    quoting only one of them flatters the method.

    rate is the CONTINUOUS-TIME rate: the driver steps mu with explicit Euler,
    so a scheme decaying at the exact r reports -ln(1 - r*dt)/dt from a
    log-linear fit (+1.7% at r = 1/3, dt = 0.1), and euler_correct inverts
    that before rate_error is formed. rate_error is therefore closure error
    alone -- what used to be a +1.7 point floor on it at dt=0.1 is gone, and
    the raw fit is kept as rate_raw for auditing. Historically the uncorrected
    +5.5% at 176 groups split as ~1.7 points Euler and ~3.8 points closure;
    that ~3.8 is what rate_error now reports directly. Use --dt to confirm the
    correction by checking that rate_error barely moves with dt.
    """
    f0 = IC.bkw if K0 == IC.BKW_K_MIN else (lambda a, b, c: IC.bkw(a, b, c, K0))
    root = build_tree(f0, kl_threshold=kl_threshold, **kw)
    hist = relax(root, n_t, dt=dt, n_coll=n_coll)

    t = column(hist, 't')
    m4 = column(hist, 'm4')
    m6 = column(hist, 'm6')
    m4_exact = IC.bkw_m4(t, K0)
    m6_exact = IC.bkw_m6(t, K0)

    # Scored against the BOX-truncated exact solution as well as the all-space
    # one. The simulation only holds |v_i| < 3, so part of any deficit against
    # the closed form is the domain rather than the closure -- and it GROWS as
    # f spreads, reaching -0.05% (m4) and -0.17% (m6) by t = 3. That is noise
    # beside a coarse tree's error and a real fraction of a fine tree's, so the
    # box-referenced columns are the ones to quote at high group count.
    box = np.array([IC.bkw_moments_box(ti, half_width=DOMAIN[0, 1], K0=K0)
                    for ti in t])
    m4_box, m6_box = box[:, 2], box[:, 3]

    # Deficits below the Maxwellian ceiling, which is what decays cleanly.
    # Uses each run's OWN equilibrium ceiling (5/3)m2^2 rather than the
    # analytic 15/4, so the |v|<3 box truncation (which costs m2 ~5e-5 and m4
    # ~0.2%) does not leak into the measured rate.
    ceiling = (5.0 / 3.0) * column(hist, 'm2')**2
    raw = decay_rate(t, ceiling - m4)
    # Corrected back to continuous time before it is scored against 1/3, so
    # rate_error is closure error only. Valid because this deficit IS a single
    # exponential; rate6 below is not one, so it is left uncorrected.
    rate = euler_correct(raw, COLLISION_PARAMS['dt'] if dt is None else dt)
    exact = IC.M4_DEFICIT_DECAY_RATE

    # The m6 deficit below its own Maxwellian ceiling (35/9) m2^3 relaxes too,
    # but NOT as a pure exponential -- see IC.bkw_m6. With eps = 1 - K it goes
    # as 3 eps^2 - 2 eps^3, whose log-derivative (1 - eps)/(3 - 2 eps) rises
    # from 0.273 at the eps = 0.4 this IC starts from to 1/3 only as eps -> 0.
    # So 1/3 is the ASYMPTOTIC rate, not what a fit over a finite window
    # returns, and comparing a fitted rate against it would charge the eps^3
    # term to the closure. The reference here is instead the same log-linear
    # fit applied to the EXACT deficit on the SAME time grid, which is why it
    # is computed per run rather than tabulated as a constant: unlike the m4
    # rate's 1/3, it depends on n_t and dt (0.2891 over t = 0..3).
    eps = 1.0 - IC.bkw_K(t, K0)
    ceiling6 = (35.0 / 9.0) * column(hist, 'm2')**3
    rate6 = decay_rate(t, ceiling6 - m6)
    exact6 = decay_rate(t, (105.0 / 8.0) * (3 * eps**2 - 2 * eps**3))

    return {
        'case': 'bkw',
        'n_groups': hist[0]['n_groups'],
        'm4_error_t0': m4[0] / m4_exact[0] - 1.0,
        'm4_error_max': np.abs(m4 / m4_exact - 1.0).max(),
        'm6_error_t0': m6[0] / m6_exact[0] - 1.0,
        'm6_error_max': np.abs(m6 / m6_exact - 1.0).max(),
        'm4_error_t0_box': m4[0] / m4_box[0] - 1.0,
        'm4_error_max_box': np.abs(m4 / m4_box - 1.0).max(),
        'm6_error_t0_box': m6[0] / m6_box[0] - 1.0,
        'm6_error_max_box': np.abs(m6 / m6_box - 1.0).max(),
        'rate': rate, 'rate_exact': exact, 'rate_error': rate / exact - 1.0,
        'rate_raw': raw,
        'rate6': rate6, 'rate6_exact': exact6,
        'rate6_error': rate6 / exact6 - 1.0,
        'drift_n': np.abs(column(hist, 'n') / hist[0]['n'] - 1).max(),
        'drift_m2': np.abs(column(hist, 'm2') / hist[0]['m2'] - 1).max(),
        't': t, 'm4': m4, 'm4_exact': m4_exact,
        'm6': m6, 'm6_exact': m6_exact,
        'm4_box': m4_box, 'm6_box': m6_box,
        'root': root, 'K0': K0,
        'hist': hist,
    }


def case_prandtl(n_coll=100000, n_t=30, kl_threshold=None, dt=None, **kw):
    """Effective Prandtl number of the closure, Pr = lambda_q / lambda_tau.

    Both rates come from ONE run of the `heat_flux` IC, which carries a stress
    deviator and a heat flux simultaneously. That is deliberate: Pr is a ratio,
    so a shared tree and a shared Monte-Carlo noise realization cancel in part
    between numerator and denominator, and two separate runs would only add
    variance. It is legitimate because dQ/dt has no tau coupling (module
    docstring), so Q stays a clean single exponential with tau present --
    which scripts/particle_reference_0d.py confirms, closure-free, to 1.6e-3
    in log Q with tau_xx = 0.2 present.

    The collision operator's own Pr is exactly 2/3 for any Maxwell-type kernel.
    What this measures is what the multi-GROUP closure delivers, which is a
    function of group count: each group is re-Maxwellianized every step, so at
    low group count there is no within-group degree of freedom left to carry
    heat flux, Q is over-damped, and Pr rises toward the BGK value of 1.
    """
    root = build_tree(IC.heat_flux, kl_threshold=kl_threshold, **kw)
    hist = relax(root, n_t, dt=dt, n_coll=n_coll)
    dt = COLLISION_PARAMS['dt'] if dt is None else dt

    t = column(hist, 't')
    raw_tau = decay_rate(t, column(hist, 'dev'))
    raw_q = decay_rate(t, column(hist, 'qx'))
    r_tau = euler_correct(raw_tau, dt)
    r_q = euler_correct(raw_q, dt)
    pr = r_q / r_tau

    return {
        'case': 'prandtl',
        'n_groups': hist[0]['n_groups'],
        'rate_tau': r_tau, 'rate_tau_exact': IC.DEVIATOR_DECAY_RATE,
        'rate_q': r_q, 'rate_q_exact': IC.HEAT_FLUX_DECAY_RATE,
        'rate_tau_raw': raw_tau, 'rate_q_raw': raw_q,
        'pr': pr, 'pr_raw': raw_q / raw_tau, 'pr_exact': IC.PRANDTL,
        'pr_error': pr / IC.PRANDTL - 1.0,
        'drift_n': np.abs(column(hist, 'n') / hist[0]['n'] - 1).max(),
        'drift_m2': np.abs(column(hist, 'm2') / hist[0]['m2'] - 1).max(),
        'hist': hist,
    }


# ------------------------------------------------------------------ report

def _pct(x):
    return f'{100*x:+.2f}%'


def report(res):
    c = res['case']
    print(f"\n--- {c}  ({res['n_groups']} groups, "
          f"{res['hist'][0]['n_fit_failures']} fit failures) ---")
    if c == 'equilibrium':
        print(f"  partition exactness (64g m4 vs 1g)  {res['partition_exactness']:.2e}")
        print(f"  drift  n {res['drift_n']:.2e}   m2 {res['drift_m2']:.2e}"
              f"   m4 {res['drift_m4']:.2e}")
        print(f"  max spurious deviator               {res['max_deviator']:.2e}")
    elif c == 'bimodal':
        print(f"  deviator decay rate  {res['rate']:.4f}  "
              f"(exact {res['rate_exact']:.4f}, {_pct(res['rate_error'])})")
        print(f"  drift  n {res['drift_n']:.2e}   m2 {res['drift_m2']:.2e}")
    elif c == 'prandtl':
        print(f"  deviator rate        {res['rate_tau']:.4f}  "
              f"(exact {res['rate_tau_exact']:.4f}, "
              f"{_pct(res['rate_tau']/res['rate_tau_exact'] - 1)})")
        print(f"  heat-flux rate       {res['rate_q']:.4f}  "
              f"(exact {res['rate_q_exact']:.4f}, "
              f"{_pct(res['rate_q']/res['rate_q_exact'] - 1)})")
        print(f"  Prandtl number       {res['pr']:.4f}  "
              f"(exact {res['pr_exact']:.4f}, {_pct(res['pr_error'])})"
              f"   [raw {res['pr_raw']:.4f}]")
        print(f"  drift  n {res['drift_n']:.2e}   m2 {res['drift_m2']:.2e}")
    elif c == 'bkw':
        print(f"  m4 error at t=0      {_pct(res['m4_error_t0'])}"
              f"   (max over run {_pct(res['m4_error_max'])})"
              f"   [vs box {_pct(res['m4_error_t0_box'])}]")
        print(f"  m6 error at t=0      {_pct(res['m6_error_t0'])}"
              f"   (max over run {_pct(res['m6_error_max'])})"
              f"   [vs box {_pct(res['m6_error_t0_box'])}]")
        print(f"  m4-deficit rate      {res['rate']:.4f}  "
              f"(exact {res['rate_exact']:.4f}, {_pct(res['rate_error'])})")
        print(f"  m6-deficit rate      {res['rate6']:.4f}  "
              f"(window-matched exact {res['rate6_exact']:.4f}, "
              f"{_pct(res['rate6_error'])})")
        print(f"  drift  n {res['drift_n']:.2e}   m2 {res['drift_m2']:.2e}")


# ------------------------------------------------------------------- plots

def _style():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        'font.family': 'serif', 'mathtext.fontset': 'cm',
        'font.size': 9, 'axes.labelsize': 11, 'legend.fontsize': 8.5,
        'axes.linewidth': 0.7, 'lines.linewidth': 1.4,
    })
    return plt


def plot_bkw(results, path):
    """m4(t) vs exact, one violet step per group count; plus relative error."""
    plt = _style()
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(8.4, 3.4))
    colors = ordinal_ramp(len(results))

    t = results[0]['t']
    ax.plot(t, results[0]['m4_exact'], color=INK, lw=1.6, zorder=1,
            label='BKW exact')
    for r, c in zip(results, colors):
        ax.plot(r['t'], r['m4'], 'o', ms=3.4, mfc='none', mew=1.0, color=c,
                zorder=2, label=f"{r['n_groups']} groups")
        ax2.plot(r['t'], 100*(r['m4']/r['m4_exact'] - 1), '-o', ms=3.0,
                 mfc='none', mew=0.9, color=c, label=f"{r['n_groups']} groups")

    ax.set_xlabel('$t$'), ax.set_ylabel(r'$\langle v^4 \rangle$')
    ax2.axhline(0, color=INK, lw=0.8)
    ax2.set_xlabel('$t$'), ax2.set_ylabel(r'error in $\langle v^4\rangle$ (%)')
    for a in (ax, ax2):
        a.minorticks_on()
        a.legend(frameon=False, loc='best')
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    print(f'wrote {path}')


def plot_bkw_marginal(res, path, times=(0.0, 1.0, 2.0)):
    """Reconstructed f(vx) against the analytic BKW marginal.

    Moments can agree while the mass sits in the wrong place, so this checks
    the shape directly -- in particular the v=0 dip that makes BKW at K=0.6 so
    strongly non-Maxwellian.
    """
    plt = _style()
    dt = COLLISION_PARAMS['dt']
    vx = np.linspace(DOMAIN[0, 0], DOMAIN[0, 1], 121)
    vxc = 0.5 * (vx[1:] + vx[:-1])

    snaps = {}
    steps = sorted({int(round(tt/dt)) for tt in times})

    def rec(step, root, row):
        if step in steps:
            snaps[step*dt] = marginal_x(root, vxc)

    root = build_tree(IC.bkw, kl_threshold=res['kl_threshold'])
    relax(root, max(steps) + 1, n_coll=res['n_coll'], record=rec)

    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    colors = ordinal_ramp(len(snaps))
    for (tt, fx), c in zip(sorted(snaps.items()), colors):
        ax.plot(vxc, IC.bkw_marginal_x(vxc, tt), color=INK, lw=1.3,
                zorder=1, label='BKW exact' if tt == min(snaps) else None)
        ax.plot(vxc[::3], fx[::3], 'o', ms=3.2, mfc='none', mew=1.0, color=c,
                zorder=2, label=f'MGME $t={tt:g}$')
    ax.set_xlabel('$v_x$'), ax.set_ylabel('$f(v_x)$')
    ax.set_xlim(-2.6, 2.6)
    ax.minorticks_on()
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    print(f'wrote {path}')


def plot_bimodal(res, path):
    """Deviator on a log axis: the exact result is a straight line of slope
    -1/2, so any rate error is visible as a divergence rather than needing the
    fitted number to be trusted."""
    plt = _style()
    hist = res['hist']
    t, dev = column(hist, 't'), column(hist, 'dev')
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    ax.semilogy(t, dev[0]*np.exp(-IC.DEVIATOR_DECAY_RATE*t), color=INK,
                lw=1.6, label=r'exact $e^{-t/2}$')
    ax.semilogy(t, dev, 'o', ms=3.6, mfc='none', mew=1.1, color=RAMP_DARK,
                label=f"MGME {res['n_groups']} groups")
    ax.set_xlabel('$t$')
    ax.set_ylabel(r'$P_{xx} - P_{yy}$')
    ax.minorticks_on()
    ax.legend(frameon=False)
    ax.text(0.04, 0.06, f"fitted rate {res['rate']:.3f} vs 0.500",
            transform=ax.transAxes, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    print(f'wrote {path}')


def plot_convergence(results, path, dt=None):
    """Both BKW errors against group count, on log-log.

    The forward-Euler floor is drawn because without it the dynamic curve is
    misread: it is not converging to zero, it is converging to the time
    integrator's own error, and points at or below that line mean the closure
    error has run out rather than that something is wrong.
    """
    plt = _style()
    g = np.array([r['n_groups'] for r in results], float)
    # Box-referenced: at the fine end the all-space deficit is partly domain
    # size, not closure error, and this figure's whole point is the fine end.
    e_static = np.abs([r['m4_error_t0_box'] for r in results]) * 100
    e_static6 = np.abs([r['m6_error_t0_box'] for r in results]) * 100
    e_rate = np.abs([r['rate_error'] for r in results]) * 100

    dt = COLLISION_PARAMS['dt'] if dt is None else dt
    r_exact = IC.M4_DEFICIT_DECAY_RATE
    euler_floor = 100 * ((-np.log(1 - r_exact*dt)/dt) / r_exact - 1)

    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    ax.axhline(euler_floor, color=INK, lw=1.0, ls='--')
    ax.text(g[0], euler_floor*1.30, f'forward-Euler floor ($dt={dt:g}$)',
            color=INK, fontsize=7.5, va='bottom')
    ax.loglog(g, e_static, '-o', ms=4.5, mfc='none', mew=1.2,
              color=RAMP_LIGHT, label=r'$\langle v^4\rangle$ at $t=0$ (static)')
    ax.loglog(g, e_static6, '-^', ms=4.5, mfc='none', mew=1.2,
              color=RAMP_MID, label=r'$\langle v^6\rangle$ at $t=0$ (static)')
    ax.loglog(g, e_rate, '-s', ms=4.5, mfc='none', mew=1.2,
              color=RAMP_DARK, label='deficit decay rate (dynamic)')
    ax.set_xlabel('groups'), ax.set_ylabel('|error| (%)')
    ax.minorticks_on()
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    print(f'wrote {path}')


def plot_prandtl(results, path):
    """Pr against group count, converging on the exact 2/3.

    Linear y on a log x: the story is a value approaching a constant, and a log
    y-axis would compress exactly the part of the range the reader is being
    asked to read. Two reference lines, because the interesting claim is which
    one the coarse end sits on -- 2/3 is the exact answer for any Maxwell-type
    kernel, 1 is BGK, and the curve leaving the second for the first is the
    statement that the closure recovers a real two-rate collision operator once
    it has enough groups to carry heat flux between them.
    """
    plt = _style()
    g = np.array([r['n_groups'] for r in results], float)
    pr = np.array([r['pr'] for r in results], float)

    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    # Labels sit ABOVE their lines in the right-hand margin: va='center' puts
    # the reference line straight through the text, and the margin keeps them
    # clear of the curve, which ends at g[-1].
    ax.axhline(1.0, color=INK, lw=1.0, ls=':')
    ax.text(g[-1]*1.25, 1.0, 'BGK', color=INK, fontsize=7.5,
            va='bottom', ha='left')
    ax.axhline(IC.PRANDTL, color=INK, lw=1.4)
    ax.text(g[-1]*1.25, IC.PRANDTL, 'exact, $2/3$', color=INK, fontsize=7.5,
            va='bottom', ha='left')
    ax.semilogx(g, pr, '-o', ms=5.0, mfc='none', mew=1.3, color=RAMP_DARK,
                label='MGME closure')
    ax.set_xlabel('groups')
    ax.set_ylabel(r'$\mathrm{Pr} = \lambda_q / \lambda_\tau$')
    ax.set_xlim(g[0]*0.75, g[-1]*4.0)
    ax.minorticks_on()
    ax.legend(frameon=False, loc='upper right')
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    print(f'wrote {path}')


# --------------------------------------------------------------------- CLI

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--case',
                    choices=['all', 'equilibrium', 'bimodal', 'bkw', 'prandtl'],
                    default='all')
    ap.add_argument('--n-coll', type=int, default=100000)
    ap.add_argument('--steps', type=int, default=20)
    ap.add_argument('--dt', type=float, default=None,
                    help='time step override (default: config_0d dt). Halving '
                         'it isolates the forward-Euler part of a rate error.')
    ap.add_argument('--kl', type=float, default=None,
                    help='KL_threshold override for initial_refine '
                         '(default: config_0d AMR value)')
    ap.add_argument('--spacing', type=float, default=None,
                    help='master-grid spacing override (default: config_0d '
                         'MASTER_GRID). Nodes per axis on a leaf of width W is '
                         'round(W/spacing) -- at the shipped 0.1 a depth-4 leaf '
                         '(W=0.375) gets only 4, below the n>=8 floor, and the '
                         'sign of lam[4] needs ~16. Drop this to ~0.025 before '
                         'trusting anything measured on a deep tree.')
    ap.add_argument('--convergence', action='store_true',
                    help='BKW group-count study over several KL thresholds')
    ap.add_argument('--prandtl', action='store_true',
                    help='Prandtl-number group-count study: Pr = lambda_q / '
                         'lambda_tau against group count, converging on 2/3. '
                         'Defaults --spacing to 0.025 because the fine end of '
                         'the sweep is where the shipped 0.1 starves a leaf of '
                         'quadrature nodes.')
    ap.add_argument('--pr-kl-sweep', type=float, nargs='+',
                    default=[0.04, 0.02, 0.01, 0.005, 0.002, 0.001],
                    help='KL thresholds for --prandtl. The shipped ladder gives 8 / 36 / 148 / 232 / 372 / 568 groups on the heat_flux IC.')
    ap.add_argument('--kl-sweep', type=float, nargs='+',
                    default=[0.04, 0.03, 0.02, 0.001, 0.0005, 0.0002],
                    help='KL thresholds for --convergence. Probed to give six '
                         'DISTINCT trees on BKW at the 0.025 spacing this path '
                         'defaults to: 8/120/176/344/512/848 groups. The old '
                         'ladder (0.04/0.01/0.002/0.0005) was calibrated at '
                         'spacing 0.1 and collapses to 8/176/176/512 here -- '
                         'see the spacing note above, and re-probe build_tree '
                         'before changing either knob.')
    ap.add_argument('--plot', action='store_true')
    ap.add_argument('--plot-dir', default=PLOT_DIR)
    args = ap.parse_args(argv)

    if args.plot:
        os.makedirs(args.plot_dir, exist_ok=True)

    if args.prandtl:
        # The fine end of any group sweep is exactly where the shipped 0.1
        # spacing gives a deep leaf too few nodes to fit on (see --spacing), so
        # default it down rather than leaving a trap the caller has to know
        # about. An explicit --spacing still wins.
        spacing = 0.025 if args.spacing is None else args.spacing
        results = []
        for kl in args.pr_kl_sweep:
            r = case_prandtl(n_coll=args.n_coll, n_t=max(args.steps, 30),
                             kl_threshold=kl, dt=args.dt, spacing=spacing)
            r['kl_threshold'] = kl
            report(r)
            results.append(r)
        print('\n  KL        groups   lambda_tau  lambda_q     Pr     vs 2/3')
        for r in results:
            print(f"  {r['kl_threshold']:<8g}  {r['n_groups']:<6d}  "
                  f"{r['rate_tau']:9.4f}  {r['rate_q']:8.4f}  "
                  f"{r['pr']:7.4f}  {_pct(r['pr_error']):>8}")
        # A full sweep is ~20 min of collide(); cache the scalars so the
        # figure can be restyled without paying for it again. Same reason
        # plot_bkw_closure.py keeps an .npz beside its output.
        os.makedirs(args.plot_dir, exist_ok=True)
        cache = os.path.join(args.plot_dir, 'validate_0d_prandtl.npz')
        np.savez(cache, **{k: np.array([r[k] for r in results]) for k in
                           ('n_groups', 'kl_threshold', 'rate_tau', 'rate_q',
                            'pr', 'pr_raw', 'pr_error')})
        print(f'wrote {cache}')
        if args.plot:
            plot_prandtl(results, os.path.join(
                args.plot_dir, 'validate_0d_prandtl.png'))
        return 0

    if args.convergence:
        # Same spacing trap as --prandtl: the fine end of the sweep is exactly
        # where the shipped 0.1 leaves a depth-4 leaf below the n>=8 node floor
        # (a depth-4 leaf is 0.375 wide, so 0.1 buys 4 nodes/axis and 0.025
        # buys 15).
        #
        # BUT NOTE WHAT ELSE SPACING MOVES. initial_refine splits on the KL
        # between f0 and the leaf's maxent fit, and that KL is measured on the
        # fit's OWN quadrature -- so a finer spacing makes every fit better,
        # drives the measured KL down, and refinement stops EARLIER. The same
        # KL threshold therefore buys a different tree at a different spacing:
        # on BKW, kl=0.002 gives 680 groups at spacing 0.1 and only 176 at
        # 0.025. A KL ladder is consequently not a portable group-count ladder;
        # it must be re-probed whenever the spacing or the IC changes, or a
        # sweep silently runs the same tree several times over. Group count,
        # not KL, is the quantity to report and to compare across studies.
        spacing = 0.025 if args.spacing is None else args.spacing
        results = []
        for kl in args.kl_sweep:
            r = case_bkw(n_coll=args.n_coll, n_t=args.steps, kl_threshold=kl,
                         dt=args.dt, spacing=spacing)
            r['kl_threshold'] = kl
            r['n_coll'] = args.n_coll
            report(r)
            results.append(r)
        print('\n  KL        groups   m4(t=0)   m4 max    m6(t=0)   m6 max '
              '   m4 rate    vs 1/3    m6 rate   vs fit'
              '      (all errors vs the BOX reference)')
        for r in results:
            print(f"  {r['kl_threshold']:<8g}  {r['n_groups']:<6d}  "
                  f"{_pct(r['m4_error_t0_box']):>8}  "
                  f"{_pct(r['m4_error_max_box']):>8}  "
                  f"{_pct(r['m6_error_t0_box']):>8}  "
                  f"{_pct(r['m6_error_max_box']):>8}  "
                  f"{r['rate']:8.4f}  {_pct(r['rate_error']):>8}  "
                  f"{r['rate6']:8.4f}  {_pct(r['rate6_error']):>8}")
        os.makedirs(args.plot_dir, exist_ok=True)
        cache = os.path.join(args.plot_dir, 'validate_0d_convergence.npz')
        np.savez(cache, **{k: np.array([r[k] for r in results]) for k in
                           ('n_groups', 'kl_threshold', 'rate', 'rate_error',
                            'rate6', 'rate6_exact', 'rate6_error',
                            'm4_error_t0', 'm4_error_max', 'm6_error_t0',
                            'm6_error_max', 'm4_error_t0_box',
                            'm4_error_max_box', 'm6_error_t0_box',
                            'm6_error_max_box')})
        print(f'wrote {cache}')
        if args.plot:
            plot_bkw(results, os.path.join(args.plot_dir, 'validate_0d_bkw.png'))
            plot_convergence(results, os.path.join(
                args.plot_dir, 'validate_0d_convergence.png'), dt=args.dt)
            plot_bkw_marginal(results[-1], os.path.join(
                args.plot_dir, 'validate_0d_bkw_marginal.png'))
        return 0

    kw = dict(n_coll=args.n_coll, n_t=args.steps, dt=args.dt,
              spacing=args.spacing)
    if args.case in ('all', 'equilibrium'):
        report(case_equilibrium(**kw))
    if args.case in ('all', 'bimodal'):
        r = case_bimodal(kl_threshold=args.kl, n_t=max(args.steps, 25),
                         n_coll=args.n_coll, dt=args.dt, spacing=args.spacing)
        report(r)
        if args.plot:
            plot_bimodal(r, os.path.join(args.plot_dir,
                                         'validate_0d_bimodal.png'))
    if args.case in ('all', 'prandtl'):
        report(case_prandtl(kl_threshold=args.kl, n_t=max(args.steps, 30),
                            n_coll=args.n_coll, dt=args.dt,
                            spacing=args.spacing))
    if args.case in ('all', 'bkw'):
        r = case_bkw(kl_threshold=args.kl, **kw)
        r['kl_threshold'] = args.kl
        r['n_coll'] = args.n_coll
        report(r)
        if args.plot:
            plot_bkw([r], os.path.join(args.plot_dir, 'validate_0d_bkw.png'))
            plot_bkw_marginal(r, os.path.join(
                args.plot_dir, 'validate_0d_bkw_marginal.png'))
    return 0


if __name__ == '__main__':
    sys.exit(main())
