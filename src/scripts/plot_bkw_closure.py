"""Paper figure: the multi-group closure reproduces the exact BKW relaxation.

    python -m src.scripts.plot_bkw_closure                    # preview settings
    python -m src.scripts.plot_bkw_closure --production       # paper settings

WHAT THIS FIGURE CLAIMS
-----------------------
At omega=1 with sigma_coeff_hat=1 the collision frequency is Maxwell-molecule
(and alpha=1 makes the scattering isotropic: the pseudo-Maxwell model), the one
regime where Boltzmann closes in the moments and an exact unsteady solution
(Bobylev-Krook-Wu) is available. That makes this a validation against
an ORACLE rather than against another code -- there is no discretization on the
reference side to argue about.

The claim has two halves, and it is split across TWO figures along that seam
-- shape in one, moments in the other -- because they are read differently and
belong in different parts of an argument. Both are built from the same cached
run: --out sets the stem, and the two files land as <stem>_shape.pdf and
<stem>_moments.pdf beside the <stem>.npz cache.

  SHAPE FIGURE. The reconstructed f against the analytic one at several times.
      Moments can agree while the mass sits in the wrong place, so this is the
      independent check. A grid: one ROW per group count (--shape-kl -- 64 and
      176 groups by default, coarse above fine), and one COLUMN per estimator,
      because neither estimator alone is the whole statement:

        (a) 'slice' -- f(vx, 0, 0), a LINE through the origin. At
            K = 3/5 the exact f VANISHES at v = 0, and that hole is the single
            most non-Maxwellian feature BKW has. It is also the hardest thing
            here for the closure to represent, because within a leaf the
            maxent form exp(lam.phi) cannot vanish at the leaf's own edge -- so
            this panel is where the method's pointwise error actually lives.
        (b) 'marginal' -- f(vx) = int f dvy dvz. Correct but much weaker: the
            hole is 3-D and integrating over vy,vz fills it COMPLETELY. The
            exact marginal peaks at vx = 0 with no dip at all, so it cannot
            show whether the hole is represented. Kept beside the slice
            because it is the conventional plot and it is what the moments
            actually see -- the pair is the point: same instant, same tree,
            and the feature that survives one estimator vanishes in the other.

      The rows say what the moments figure cannot: a coarse tree can track m4
      to a few percent while visibly failing to hollow out the v = 0 hole, so
      "the moments are close" and "the shape is right" are separate claims and
      the coarse row is where they come apart. Y-limits are shared down each
      column so the rows are read against each other rather than each against
      its own auto-scale.

  MOMENTS FIGURE.
        (a) <v^4> and <v^6> together, each NORMALIZED by its own equilibrium
            value (15/4 and 105/8), so both run to 1.0 and share one axis.
            NEITHER is one of the five moments the solver transports, so
            reproducing them is a genuine prediction of the closure rather
            than a conservation identity. Showing the pair rather than one
            plus its error says how the error grows with moment ORDER: m6
            weights the tails harder, exactly where a leaf's maxent shape is
            least constrained by the five moments that pin it, so m6 is the
            more demanding of the two. Both errors are a function of group
            count, which is why the panel sweeps the refinement threshold.
        (b) the m4 deficit (5/3)m2^2 - <v^4> on a LOG axis. Same data as (a)
            with the equilibrium value subtracted off, which turns the last
            percent -- invisible where every curve sits on 1.0 -- into two
            decades of vertical range, and turns the exact rate 1/3 into a
            straight line the run either parallels or does not. The deficit is
            taken below each run's OWN ceiling (5/3)m2^2 rather than the
            analytic 15/4; see run_case for why.

READING THE COLOURS
-------------------
The violet ramp is ORDINAL in both figures but means different things in each
-- time in the shape panels, group count in the moment panels -- so a legend is
never shared BETWEEN the two. Within the moments figure all three panels plot
the same series on the same ramp, so one key on panel (a) serves the row; the
shape panels each carry their own, because the times they show differ panel to
panel (SHAPE_TIME_SKIP) and the group count is a per-row label.
The exact solution is neutral ink and a solid line everywhere; MGME is violet
and carries the open circles. See paper_style for why that channel is reserved.

WHY THE RATE ERROR HAS A FLOOR
------------------------------
mu is stepped with forward Euler, so a scheme decaying at the exact rate r
reports -ln(1 - r*dt)/dt: +1.7% at r = 1/3, dt = 0.1. That is a floor on the
measured rate error, not a closure error, and the script prints the fitted rate
beside it. Pass --dt 0.025 to push the floor down and see what is left (it is
the closure part, and it barely moves).

SAMPLE SPACING IS NOT OPTIONAL AT DEPTH
---------------------------------------
Nodes per axis on a leaf is round(width / spacing), and the maxent fit wants
n >= 8 (the SIGN of lam[4] needs ~16). At the shipped MASTER_GRID spacing of
0.1 a depth-4 leaf is 0.375 wide and gets 4 -- under-resolved exactly where the
tree is finest, which is the regime this figure is about. Default here is
0.025; see the table in config_0d AMR.

The slice panel is far more demanding of this than the moments are, and the
demand is set by NODES PER LEAF, not by group count. Measured on an exact
Maxwellian (no collisions, moments matched to 1e-15), the pointwise error in
f(0,0,0) -- the shared corner of the eight leaves meeting at the origin, and
the worst point in the tree for a per-leaf fit -- against nodes per axis on the
finest leaf:

    nodes/axis    8      15     30     60     120    240
    176 groups   13.7%   4.0%   1.4%   0.8%
     64 groups                  1.3%   0.7%   0.6%   0.6%

The two trees agree COLUMN-WISE: at equal node counts a 176-leaf tree is no
worse than a 64-leaf one. What separates them in the shipped figure is that
0.375-wide leaves get 15 nodes at spacing 0.025 while 1.5-wide leaves get 60 --
which is why the fine tree's t=15 slice, where the exact solution is a
Maxwellian every tree can represent exactly, still sits ~4% high at the origin
while its marginal is 10x closer (integrating over vy,vz averages the per-leaf
shape error away). It is a quadrature artefact of the sample grid, not a
closure or partition error, and it does not show up in m4/m6/S at all.

Two consequences. Refining the TREE without refining the master grid trades
pointwise fidelity for partition fidelity -- halve the leaf width and you halve
the nodes across it. And the ~0.6% floor the 64-group column flattens onto is
NOT the sample grid: it survives 240 nodes/axis, and the remaining suspect is
initial_refine's own moment integrals, which are a fixed 50-point trapezoid per
leaf regardless of --spacing.
"""
import argparse
import os
import sys

import numpy as np
from matplotlib.legend_handler import HandlerTuple

from ..config_0d import COLLISION_PARAMS
from ..physics import initial_conditions as IC
from .paper_style import STYLE, PANEL_W, INK, LW, MS, ordinal_ramp
from .validate_0d import (DOMAIN, build_tree, column, decay_rate, entropy,
                          marginal_x, relax, slice_x)

# The two shape estimators, each paired with the exact solution it is compared
# against, so a panel cannot end up plotting one against the other's reference.
# Both are drawn now, one panel each -- see the module docstring.
SHAPES = {
    'slice': dict(
        recon=slice_x,
        exact=lambda v, t: IC.bkw(v, 0.0, 0.0, K=IC.bkw_K(t)),
        ylabel=r'$f(v_x, 0, 0)$'),
    'marginal': dict(
        recon=marginal_x,
        exact=lambda v, t: IC.bkw_marginal_x(v, t),
        ylabel=r'$f(v_x)$'),
}

# Refinement thresholds for the group-count sweep, coarse -> fine. These are
# KL(f0 || maxent) gates for initial_refine, not group counts: the tree decides
# how many leaves that costs, and the actual count goes in the legend. 0.04 is
# deliberately the coarse end, because 8 groups is what the driver runs unless
# told otherwise.
#
# The sweep stops at 176 groups. It once ran to 0.0005 -> 512, which is by far
# the most expensive case here -- a relaxation costs roughly its leaf count,
# and at the shipped 151 steps and n_coll = 2e5 that one tree outweighs the
# whole rest of the sweep. It bought a rung the ladder does not need: 8 -> 64
# -> 176 already spans the interesting range (m6 error ~20% -> ~1%), and the
# ordering claim is what the moments figure makes, not the value at 512.
# SHAPE_KL adds 0.036 -> 64 to this, so the default run is 8, 64, 176.
KL_SWEEP = (0.04, 0.01)

# Panel order in the shape figure. The slice leads because it carries the claim
# (the v=0 hole); the marginal sits beside it as the conventional view.
SHAPE_ORDER = ('slice', 'marginal')

# Thresholds whose runs get shape snapshots, one figure ROW each, coarse first.
# These are 64 and 176 groups: a partition fine enough to be the method's own
# claim, and a much coarser one beside it. The pair is the point -- the coarse
# tree tracks m4 to a few percent while visibly failing to hollow out the v = 0
# hole, so "the moments are close" and "the shape is right" come apart here in
# a way no moment panel can show.
#
# These are thresholds chosen for the COUNTS they land on, not for the numbers
# themselves. On BKW at spacing 0.025, max_depth 4 the threshold -> leaves map
# is a staircase -- 0.04 -> 8, 0.036 -> 64, 0.03 -> 120, 0.02 to 0.002 -> 176,
# 0.0005 -> 512 -- so asking for "about 64 groups" means picking a threshold on
# that tread. Re-derive the map before changing these; the run prints the count
# it actually got, and the panel legends carry it.
#
# Pinned rather than taken from the fine end of --kl-sweep: the shape rows are
# a chosen pair, and defaulting the fine row to wherever the sweep happens to
# end would silently change which tree the figure claims the next time the
# sweep is retuned.
SHAPE_KL = (0.036, 0.01)

# Times for the shape panels, spaced roughly logarithmically because that is
# how the relaxation runs: t=0 is the representation error alone (no collisions
# yet), t=0.2 is two steps in and still essentially the initial shape, t=2 is
# most of the way to Maxwellian, and t=15 is equilibrium. Together they show
# the v=0 hole filling in, which is the relaxation happening in a place no
# transported moment sees.
#
# The last of these sets how long the run has to be: with no --steps, main()
# takes enough steps to reach it.
SHAPE_TIMES = (0.0, 0.2, 2.0, 15.0)

# Marker shapes, cycled per SERIES within a panel. Redundant with the violet
# ramp on purpose: the ramp says the ordering, the shape says which series a
# point belongs to when two of them nearly coincide -- 64 and 176 groups agree
# to a fraction of a percent in m4 past t ~ 6, and the late-time snapshots of
# the shape panels sit on top of each other by construction. Shape also
# survives greyscale printing, which the ramp only partly does.
#
# The shapes mean different things in the two figures -- time in the shape
# panels, group count in the moment panels -- exactly as the ramp does, which
# is why a key is never shared between the two figures.
MARKERS = ('o', 's', '^', 'D', 'v', 'P', 'X')

# Dash pattern for the EXACT curve, indexed by the time's place in the snapshot
# set -- the same index that picks the marker and the ramp step, so a time's
# reference line and its markers share an ordinal position.
#
# Without this every exact curve was solid INK and they carried NO identity
# channel at all: in the slice column the four of them cross in a bundle near
# |vx| ~ 0.8 and cannot be followed through it, and in the marginal column they
# very nearly coincide, so curve-to-time was unrecoverable. Ink DENSITY rises
# with the index in the same direction the violet ramp darkens, so both channels
# read the same way round rather than fighting each other.
#
# Colour is deliberately NOT the fix here: INK is reserved for the reference
# solution (see paper_style), and colouring the exact curve per time would make
# it a peer of the data it is the yardstick for.
#
# Four patterns, not cycled further on purpose. Dash is a low-capacity channel
# and a fifth pattern would not be tellable from these; a run wanting more
# instants should drop times (SHAPE_TIME_SKIP) or add rows, not reuse dashes.
EXACT_DASHES = ((0, (1.2, 1.8)), (0, (3.0, 1.7)), (0, (7.0, 1.9)), '-')

# Times dropped from one estimator's panels only. t = 0.2 is two steps in: on
# the SLICE that is a visibly different curve (the hole has begun to fill), but
# on the marginal it is indistinguishable from t = 0, and a series that plots
# on top of another is not a fourth data point, it is a fourth legend row. The
# snapshots stay in the cache either way, so this is a display choice a
# --replot can undo.
SHAPE_TIME_SKIP = {'marginal': (0.2,)}

# The entropy panel's time window. Every tree is within 1e-4 nats of S_eq by
# t ~ 5 and the curves are indistinguishable from there to the end of the run,
# so the full axis spends two thirds of its width on a flat line and squeezes
# the part that separates the trees into the left edge. The moment panels keep
# the whole run: their approach to 1.0 is still resolvable late.
ENTROPY_TMAX = 5.0

# Legend type as a fraction of the base font. Every legend here has to sit
# inside a curve's own free corner -- one for the moments figure, one per panel
# in the shape figure -- so the base size is too big everywhere; this is the
# single knob for all of them.
LEGEND_FS = 0.70


def run_case(kl, n_t, n_coll, dt, spacing, snap_times=(), max_depth=4):
    """One relaxation at one refinement threshold.

    Captures the m4 history AND the f(vx) snapshots in a SINGLE run. The
    equivalent pair of plots in validate_0d re-runs the relaxation to get the
    marginals, which at the fine end of this sweep is minutes of duplicated
    collide() for numbers the first run already had in hand.

    BOTH shape estimators are recorded at every snapshot, not one chosen up
    front. They read the SAME tree at the same instant and each costs one
    analytic pass over 240 points -- nothing next to a step of collide() -- so
    making it a choice would only mean re-running to see the other panel.
    """
    root = build_tree(IC.bkw, kl_threshold=kl, spacing=spacing,
                      max_depth=max_depth)
    vx = np.linspace(DOMAIN[0, 0], DOMAIN[0, 1], 241)
    vxc = 0.5 * (vx[1:] + vx[:-1])

    # A snapshot time past the end of the run yields no snapshot at all, and
    # the panel then silently plots fewer times than it claims -- exactly the
    # kind of quiet mislabelling the group_dist --mach bug was. Fail loudly.
    over = [tt for tt in snap_times if int(round(tt / dt)) >= n_t]
    if over:
        raise SystemExit(
            f'--steps {n_t} at dt={dt:g} only reaches t={(n_t-1)*dt:g}; '
            f'shape times {over} are past the end of the run. '
            f'Use --steps {int(round(max(snap_times)/dt)) + 1} or more.')

    want = {int(round(tt / dt)): tt for tt in snap_times}
    snaps = {name: {} for name in SHAPE_ORDER}
    # Entropy is taken EVERY step, unlike the snapshots: it is a scalar history
    # like m4, not a shape. It is not in relax()'s own row because relax is
    # shared with the test suite and reconstruct() is its contract; this hook
    # is the seam for a diagnostic only this figure wants. Cost is one pass
    # over the leaves' nodes -- the same nodes the fit just touched.
    ent = []

    def record(step, tree, row):
        ent.append(entropy(tree))
        if step in want:
            for name in SHAPE_ORDER:
                snaps[name][want[step]] = SHAPES[name]['recon'](tree, vxc)

    hist = relax(root, n_t, dt=dt, n_coll=n_coll, record=record)
    # relax() closes with one more row than it has steps -- the post-loop state
    # at t = n_t*dt, appended without going through `record`. Take its entropy
    # from the tree relax leaves behind, which IS the state that row describes,
    # so the two histories stay the same length and the same instants.
    ent.append(entropy(root))
    # A case with no snapshots must carry NO shape keys rather than empty ones:
    # the shape figure picks its rows by asking whether snaps is empty, and
    # {'slice': {}, 'marginal': {}} is a truthy dict.
    snaps = {name: v for name, v in snaps.items() if v}

    t = column(hist, 't')
    assert len(ent) == len(t), (
        f'entropy history has {len(ent)} points against {len(t)} history rows')
    m4 = column(hist, 'm4')
    m6 = column(hist, 'm6')
    # Deficit below each run's OWN equilibrium ceiling (5/3)m2^2, not the
    # analytic 15/4: the |v|<3 box truncation costs m2 ~5e-5, and using the
    # analytic ceiling would leak that static truncation into the fitted RATE.
    deficit = (5.0 / 3.0) * column(hist, 'm2')**2 - m4
    return {
        'kl': kl, 'n_groups': hist[0]['n_groups'],
        't': t, 'm4': m4, 'm4_exact': IC.bkw_m4(t, IC.BKW_K_MIN),
        'm6': m6, 'm6_exact': IC.bkw_m6(t, IC.BKW_K_MIN),
        # Kept as an ARRAY, not just its fitted slope, so the fit window can be
        # changed on a --replot instead of costing another run.
        'deficit': deficit,
        'S': np.array(ent),
        'rate': decay_rate(t, deficit),
        'vx': vxc, 'snaps': snaps,
        'fit_failures': hist[0]['n_fit_failures'],
    }


def save_cache(results, path):
    """Persist everything build_figure needs, so replotting costs nothing.

    The fine end of the sweep is tens of minutes of collide(), and a paper
    figure gets its layout retouched far more often than its physics changes.
    Without this, moving a legend means paying for the relaxation again.
    """
    blob = {'n_cases': len(results)}
    for i, r in enumerate(results):
        for k in ('t', 'm4', 'm4_exact', 'm6', 'm6_exact', 'deficit', 'S',
                  'vx'):
            blob[f'{i}_{k}'] = r[k]
        blob[f'{i}_scalars'] = np.array(
            [r['kl'], r['n_groups'], r['rate'], r['fit_failures']], float)
        # One time axis for both estimators: they are recorded in the same
        # callback, so a separate one per shape could only ever disagree.
        times = sorted(r['snaps'].get(SHAPE_ORDER[0], {}))
        blob[f'{i}_snap_t'] = np.array(times, float)
        for name in SHAPE_ORDER:
            for j, tt in enumerate(times):
                blob[f'{i}_snap_{name}_{j}'] = r['snaps'][name][tt]
    np.savez_compressed(path, **blob)
    print(f'cached results to {path}')


def load_cache(path):
    z = np.load(path, allow_pickle=False)
    results = []
    for i in range(int(z['n_cases'])):
        kl, n_groups, rate, fails = z[f'{i}_scalars']
        snap_t = z[f'{i}_snap_t']
        snaps = {name: {float(tt): z[f'{i}_snap_{name}_{j}']
                        for j, tt in enumerate(snap_t)}
                 for name in SHAPE_ORDER if f'{i}_snap_{name}_0' in z.files}
        # Caches written before the figure was split in two hold ONE estimator,
        # stored under a name the shape key records. Those still replot the
        # moments figure in full; the shape figure says what is missing.
        if not snaps and f'{i}_snap_0' in z.files:
            legacy = (str(z[f'{i}_shape']) if f'{i}_shape' in z.files
                      else SHAPE_ORDER[0])
            snaps[legacy] = {float(tt): z[f'{i}_snap_{j}']
                             for j, tt in enumerate(snap_t)}
        results.append({
            'kl': kl, 'n_groups': int(n_groups), 'rate': rate,
            'fit_failures': int(fails), 'snaps': snaps,
            't': z[f'{i}_t'], 'm4': z[f'{i}_m4'],
            'm4_exact': z[f'{i}_m4_exact'], 'm6': z[f'{i}_m6'],
            'm6_exact': z[f'{i}_m6_exact'], 'vx': z[f'{i}_vx'],
            # Caches written before --rate-window existed have no deficit
            # array; those can still be replotted, just not re-fitted. One
            # written before the entropy panel has no S, and that one cannot
            # be replotted at all -- _panel_entropy says so.
            'deficit': (z[f'{i}_deficit'] if f'{i}_deficit' in z.files
                        else None),
            'S': z[f'{i}_S'] if f'{i}_S' in z.files else None,
        })
    return results


def fitted_rate(t, deficit, window=None):
    """Deficit decay rate, fitted over `window` = (t_lo, t_hi) or the full run.

    WHY THE WINDOW HAS TO BE EXPLICIT. The fit is log-linear over whatever
    range it is handed, and the m4 deficit spans decades over a long run: by
    t ~ 12 it is ~1e-2 and the m4 error itself has crossed zero into the
    -0.03% range, so the tail of a t=15 run is fitting a signal that has
    descended into the bias and MC-noise floor. Including it drags the slope
    down -- the same 176-group run reports 0.3547 over t in [0,3] and 0.3100
    over the full 15, and the latter sits BELOW the forward-Euler floor of
    0.3390, which is a tell that it is not measuring the decay any more.

    So the fitted rate is a function of the window as much as of the physics,
    and quoting one without the other is meaningless. Callers pass the window
    through to the figure annotation for exactly that reason.
    """
    t = np.asarray(t, float)
    deficit = np.asarray(deficit, float)
    if window is not None:
        lo, hi = window
        m = (t >= lo) & (t <= hi)
        if m.sum() < 3:
            raise SystemExit(
                f'--rate-window [{lo:g}, {hi:g}] selects {m.sum()} of '
                f'{t.size} samples (t runs to {t[-1]:g}); need at least 3.')
        t, deficit = t[m], deficit[m]
    return decay_rate(t, deficit)


def euler_rate_floor(dt, rate=IC.M4_DEFICIT_DECAY_RATE):
    """What forward Euler alone reports for an exactly-decaying signal."""
    return -np.log(1.0 - rate * dt) / dt


def marker_indices(n, target, phase=0, n_series=1):
    """Subsample indices so a curve carries ~`target` markers, not one per point.

    Marker count is set by how long the RUN was, not by anything the reader
    needs: a t=15 run at dt=0.1 puts 152 circles on each curve, which fuse into
    a solid band and stop reading as symbols at all. Fixing the count instead
    keeps the same figure legible at any run length.

    `phase` staggers the sampling between series so curves that nearly coincide
    (64 vs 176 groups differ by a fraction of a percent in m4 late on)
    interleave their markers rather than stacking them, which would hide the
    finer one entirely.

    Index 0 is ALWAYS included, whatever the stagger. t = 0 is the initial
    condition -- the representation error before a single collision, and the
    one point in the run that is not a result but an input -- so a series whose
    first marker sits at t = 0.3 because it drew the third stagger phase is
    missing the point the others are being compared against. It is the only
    sample given that treatment; the stagger is otherwise left alone.

    Returns an index ARRAY rather than a slice, because "every kth, plus the
    first" is not expressible as one.
    """
    stride = max(1, int(round(n / float(max(target, 1)))))
    start = (phase * stride) // max(n_series, 1)
    idx = np.arange(start, n, stride)
    if idx.size == 0 or idx[0] != 0:
        idx = np.concatenate(([0], idx))
    return idx


def _setup(nrows, ncols):
    """Style + an nrows x ncols canvas, flattened row-major. Both figures."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    plt.rcParams.update(STYLE)
    # Square panels. PANEL_W is the on-page width a panel is meant to occupy
    # and the type is scaled off it (see paper_style), so making the height
    # match rather than 0.85 of it costs nothing in type size and gives the
    # curves room: every panel here plots a relaxation whose interesting part
    # is vertical -- a spread between trees, or between a tree and the exact
    # solution -- and a wide short panel compresses exactly that.
    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(ncols * PANEL_W, nrows * PANEL_W))
    return plt, fig, list(np.asarray(axes).reshape(-1))


def _finish(plt, fig, axes, path):
    from matplotlib.ticker import AutoMinorLocator
    for a in axes:
        # Square the PLOT BOX, not the figure cell. A square figsize cell is
        # not a square panel: the axis labels and tick text eat height and
        # width unequally, and how much depends on the ylabel, so panels drift
        # off square from one figure to the next. box_aspect pins the axes
        # itself and lets bbox_inches='tight' absorb the difference.
        a.set_box_aspect(1.0)
        a.xaxis.set_minor_locator(AutoMinorLocator())
        if a.get_yscale() == 'linear':          # a log axis has its own decades
            a.yaxis.set_minor_locator(AutoMinorLocator())
    fig.tight_layout(w_pad=1.0)
    fig.savefig(path, bbox_inches='tight')
    print(f'wrote {path}')
    plt.close(fig)


def _legend(ax, plt, **kw):
    """The one legend style the panels share. See LEGEND_FS."""
    kw.setdefault('loc', 'upper left')
    kw.setdefault('handlelength', 1.5)
    return ax.legend(frameon=False, handletextpad=0.5,
                     borderaxespad=0.3, labelspacing=0.3,
                     fontsize=plt.rcParams['font.size'] * LEGEND_FS, **kw)


def _shown_snaps(snaps, name):
    """Snapshots for one estimator's panel, minus any SHAPE_TIME_SKIP times.

    Filtered at DRAW time, not at record time: both estimators are recorded at
    the same instants from the same tree (run_case), so dropping a time from
    the run to tidy one panel would take it out of the other one too.
    """
    skip = SHAPE_TIME_SKIP.get(name, ())
    return {tt: fx for tt, fx in snaps.items()
            if not any(np.isclose(tt, sk) for sk in skip)}


def build_shape_figure(results, path, n_markers=22):
    """One ROW per group count, one COLUMN per shape estimator.

    The rows are the comparison the figure exists for: a coarse tree and a fine
    one, same times, same estimators. The ramp is TIME within a panel, so group
    count cannot also be a colour here -- it has to be a row, which is why this
    figure grows downward while the moments figure keeps its sweep in one panel.

    Time is carried on four channels, and each earns its place: ramp step and
    marker shape identify the MGME series, marker PHASE keeps near-coincident
    series from stacking, and EXACT_DASHES identifies the exact curve, which
    otherwise has no identity channel at all. The legend pairs the last two by
    drawing both marks on one row per time.

    Y-limits are shared DOWN each column. Rows drawn on their own auto-scales
    would each fill their panel and the coarse tree's flatter, lower peak would
    read as an equally tall curve -- the one thing the comparison is for.
    """
    cases = [r for r in results
             if any(r['snaps'].get(name) for name in SHAPE_ORDER)]
    if not cases:
        raise SystemExit('no case in the cache carries shape snapshots')
    missing = sorted({name for r in cases for name in SHAPE_ORDER
                      if not r['snaps'].get(name)})
    if missing:
        raise SystemExit(
            f"cached run has no {'/'.join(missing)} snapshots (it predates the "
            f"split into two figures, when --shape picked one estimator). The "
            f"moments figure replots from it fine; the shape figure needs a "
            f"re-run without --replot.")

    # Colour and marker are keyed to the time's place in the FULL snapshot set,
    # not to its position within a panel's own subset. SHAPE_TIME_SKIP drops
    # t = 0.2 from the marginal column only, so per-panel indexing would hand
    # t = 2 the third ramp step and third marker in one column and the second
    # of each in the other -- the same instant drawn two different ways, in one
    # figure, which is worse than the clutter the skip removes.
    all_t = sorted({round(tt, 9) for r in cases for name in SHAPE_ORDER
                    for tt in r['snaps'].get(name, {})})
    tcol = ordinal_ramp(len(all_t))
    t_index = {tt: k for k, tt in enumerate(all_t)}

    plt, fig, axes = _setup(len(cases), len(SHAPE_ORDER))
    ncol = len(SHAPE_ORDER)
    for i, r in enumerate(cases):
        for j, name in enumerate(SHAPE_ORDER):
            ax = axes[i * ncol + j]
            spec = SHAPES[name]
            snaps = _shown_snaps(r['snaps'][name], name)
            handles, labels = [], []
            for tt, fx in sorted(snaps.items()):
                k = t_index[round(tt, 9)]
                exact, = ax.plot(r['vx'], spec['exact'](r['vx'], tt),
                                 ls=EXACT_DASHES[k % len(EXACT_DASHES)],
                                 color=INK, lw=LW, zorder=2)
                mk = marker_indices(len(r['vx']), n_markers, k, len(all_t))
                pts, = ax.plot(r['vx'][mk], fx[mk], MARKERS[k % len(MARKERS)],
                               mfc='none', mec=tcol[k], mew=LW * 0.7,
                               ms=MS**0.5, zorder=3)
                # ONE legend row per time carrying BOTH marks, rather than a
                # lone 'Exact' row plus a marker row. The pairing is the whole
                # point -- a reader has to know which black curve belongs to
                # which set of markers -- and a separate 'Exact' entry can only
                # show one of the four dash patterns, so it would misrepresent
                # three of them. Costs one row less of legend headroom too.
                handles.append((exact, pts))
                labels.append(rf'$t={tt:g}$')
            ax.set_xlabel(r'$v_x$')
            ax.set_ylabel(spec['ylabel'])
            ax.set_xlim(-2.6, 2.6)
            # The group count goes on the legend rather than in a free corner:
            # it belongs to the markers, and every panel already carries a
            # legend, so this costs one row instead of a second text block
            # whose placement would have to dodge the curves.
            # handlelength is longer than the shared default: the key has to
            # show enough of each dash pattern to tell them apart, and 1.5 is
            # under one period of the longest one.
            _legend(ax, plt, handles=handles, labels=labels,
                    handler_map={tuple: HandlerTuple(ndivide=None)},
                    handlelength=2.6,
                    title=f"{r['n_groups']} groups",
                    title_fontsize=plt.rcParams['font.size'] * LEGEND_FS)

    # Headroom for the legend, shared down each column so the rows stay
    # comparable: sized off the TALLEST row's peak, one legend line per
    # snapshot time plus the group-count title. (The exact curve no longer
    # costs its own row -- it rides the per-time rows as a tuple handle.)
    for j, name in enumerate(SHAPE_ORDER):
        shown = [_shown_snaps(r['snaps'][name], name) for r in cases]
        rows = max(len(d) for d in shown) + 1
        top = max(np.max(fx) for d in shown for fx in d.values())
        # Bottom sits BELOW zero so the markers on the tails, which are at
        # f = 0 to plotting accuracy across most of the axis, are drawn whole
        # instead of being cut in half by the spine. Scaled to the column's own
        # peak rather than a fixed -0.05: the two columns differ by 2.7x in
        # range (the marginal peaks near 0.57, the slice near 0.19), so one
        # absolute offset is either invisible in one panel or a sixth of the
        # other's range.
        for i in range(len(cases)):
            axes[i * ncol + j].set_ylim(bottom=-0.05 * top,
                                        top=(1.0 + 0.075 * rows) * top)
    _finish(plt, fig, axes, path)


# The two untransported moments, each with the equilibrium value it is
# normalized by and the marker that separates it from the other one. The ramp
# is spent on group count in this figure, so SHAPE is the only channel left --
# see the module docstring. The ceilings are read off the exact solution at
# K = 1 rather than typed in, so they cannot drift from initial_conditions.
NORMALIZED = (
    ('m4', IC.bkw_m4(np.inf), r'$\langle v^4 \rangle$', 'o'),
    ('m6', IC.bkw_m6(np.inf), r'$\langle v^6 \rangle$', 's'),
)


def _panel_moment(ax, plt, results, gcol, n_markers, key, eq, label,
                  legend=True):
    """One untransported moment over its equilibrium ceiling, running to 1.0.

    ONE moment per panel. m4 and m6 shared an axis while the figure had two
    panels, which is what the normalization was for -- <v^6> is 3.5x <v^4>
    raw, so on one linear axis m4 would be a flat line near the bottom -- but
    sharing cost the thing the sweep is for: with both families present the
    axis spans both, and the gap between 8 and 176 groups within either one is
    a fraction of that range. Split, each panel scales to its own moment and
    the convergence with group count is legible.

    The normalization stays: it puts both panels on the same 1.0 ceiling, so
    the two errors can be compared BETWEEN panels by eye, which is the point of
    showing m6 beside m4 at all. Each is divided by its own equilibrium value
    (NORMALIZED, read off the exact solution at K = 1), never by its own run's
    ceiling -- a run that lands short has to read as short.
    """
    # The 1.0 ceiling, drawn the same way as S_eq in the entropy panel and
    # unlabelled for the same reason: a dotted line a normalized curve runs to
    # needs no legend row to be read as the equilibrium value, and the row
    # would cost headroom the curves want.
    ax.axhline(1.0, ls=':', color=INK, lw=LW * 0.8, zorder=1)
    ax.plot(results[0]['t'], results[0][f'{key}_exact'] / eq, '-', color=INK,
            lw=LW, zorder=2, label='Exact')
    for j, (r, c) in enumerate(zip(results, gcol)):
        mk = marker_indices(len(r['t']), n_markers, j, len(results))
        ax.plot(r['t'][mk], r[key][mk] / eq, MARKERS[j % len(MARKERS)],
                mfc='none', mec=c, mew=LW * 0.7, ms=MS**0.5, zorder=3,
                label=f"{r['n_groups']} groups")
    ax.set_xlabel('$t$')
    ax.set_ylabel(rf'{label} $/$ {label}$_{{\rm eq}}$')

    # The y-range is built the same way whether or not this panel draws the
    # key, so the panels stay comparable: no reserved strip either way. Every
    # curve here rises monotonically to the 1.0 ceiling and stays there, so
    # where a legend IS drawn it goes lower right, the one region of the panel
    # nothing can grow into -- unlike the top, which the curves reach and an
    # upper legend has to be held off with headroom that would flatten the very
    # approach the panel is showing.
    series = [results[0][f'{key}_exact'] / eq] + [r[key] / eq for r in results]
    lo = min(np.min(x) for x in series)
    hi = max(np.max(x) for x in series)
    pad = max(hi - lo, 1e-12)
    ax.set_ylim(lo - 0.10 * pad, hi + 0.08 * pad)
    if legend:
        _legend(ax, plt, loc='lower right')


def _panel_entropy(ax, plt, results, gcol, n_markers):
    """S(t) per tree against the exact BKW entropy, with the ceiling drawn.

    WHY THIS BELONGS BESIDE THE MOMENTS. m4 and m6 say the closure predicts
    untransported moments; S says what the partition itself is worth, and it is
    the one quantity here with a sign known in advance. Maxent maximizes
    entropy at fixed moments, so the reconstruction's S is an UPPER bound: every
    curve sits above the exact one and comes down toward it as the tree refines.
    A single group is a single Maxwellian sitting exactly on the ceiling, which
    is why the coarse end of the sweep runs flat along S_eq from t = 0 -- it has
    nothing left to relax, having started at equilibrium entropy with the wrong
    shape. No moment panel shows that.

    The ceiling is drawn because that flat coarse curve is unreadable without
    it: pinned AT S_eq and merely near the top of an axis look identical. It
    carries no legend entry -- the moment panels draw their 1.0 the same way,
    so the dotted line reads as "equilibrium" across the figure without three
    rows spent saying so.

    THE BOUND IS A PRODUCTION-SETTINGS STATEMENT. MC noise on mu breaks it from
    below, and not subtly at cheap settings: S is concave in mu, so noise costs
    entropy in the mean, and the same 176-group tree six steps in comes out at
    S - S_exact = -0.022 at n_coll = 500, -0.0017 at 5e3 and +0.0013 at 5e4 --
    ~1/n_coll, sign flipping back to the bound around 1e4. At the shipped
    n_coll = 2e5 the noise term is ~1e-4 against an 8-group excess of ~0.06, so
    the ordering the panel shows is real. On a cheap preview run it is not:
    expect the fine curve to dip UNDER the exact one, and do not read that as
    closure error. (t = 0 is noise-free and always shows the bound: +0.0016 for
    176 groups.)
    """
    if any(r.get('S') is None for r in results):
        raise SystemExit(
            'cached run has no entropy history (it predates the entropy '
            'panel), so the moments figure cannot be drawn from it. Re-run '
            'without --replot.')
    # Windowed to ENTROPY_TMAX, and windowed by CUTTING THE DATA rather than by
    # set_xlim: the markers are subsampled from the array (marker_indices) and
    # the y-range is taken from it, so a run trimmed only at the axis would put
    # most of its markers outside the panel and scale the axis to a stretch of
    # curve nobody can see.
    keep = results[0]['t'] <= ENTROPY_TMAX
    t0 = results[0]['t'][keep]
    ax.axhline(IC.BKW_S_EQ, ls=':', color=INK, lw=LW * 0.8, zorder=1)
    ax.plot(t0, [IC.bkw_entropy(tt) for tt in t0], '-', color=INK, lw=LW,
            zorder=2, label='Exact')
    S_shown = []
    for j, (r, c) in enumerate(zip(results, gcol)):
        m = r['t'] <= ENTROPY_TMAX
        tw, Sw = r['t'][m], r['S'][m]
        S_shown.append(Sw)
        mk = marker_indices(len(tw), n_markers, j, len(results))
        ax.plot(tw[mk], Sw[mk], MARKERS[j % len(MARKERS)], mfc='none', mec=c,
                mew=LW * 0.7, ms=MS**0.5, zorder=3,
                label=f"{r['n_groups']} groups")
    ax.set_xlabel('$t$')
    ax.set_ylabel('$S$')

    # Lower right, no reserved strip -- the same corner and the same reasoning
    # as the moment panels. Every series here converges onto S_eq well inside
    # ENTROPY_TMAX and runs flat along the top from there, so the space beneath
    # the plateau at late t is free, while a legend held above the ceiling
    # needs a strip most of the data range tall (the whole relaxation spans a
    # few hundredths of a nat) and flattens the early rise that separates the
    # trees.
    series = S_shown + [np.array([IC.bkw_entropy(t0[0]), IC.BKW_S_EQ])]
    lo = min(np.min(x) for x in series)
    hi = max(np.max(x) for x in series)
    pad = max(hi - lo, 1e-12)
    ax.set_ylim(lo - 0.10 * pad, hi + 0.08 * pad)
    _legend(ax, plt, loc='lower right')


def _panel_deficit(ax, plt, results, gcol, n_markers):
    """The m4 deficit (5/3)m2^2 - <v^4> on a log axis. Returns per-case drops.

    NOT in the shipped figure -- the entropy panel took its place -- and kept
    because it is the only view that resolves the last percent of _panel_
    normalized, where the closure error is: it turns the exact rate 1/3 into a
    straight line the run either parallels or does not. Swap it back in by
    calling it instead of _panel_entropy in build_moment_figure.

    Nonpositive samples are DROPPED, not clipped: once the deficit has fallen
    into the MC/bias floor it changes sign, and clipping would draw those
    excursions as a floor-hugging curve that looks like a systematic offset
    instead of noise. The counts come back for the caller to report.
    """
    if any(r.get('deficit') is None for r in results):
        raise SystemExit(
            'cached run has no deficit array (it predates --rate-window), so '
            'the deficit panel cannot be drawn. Re-run without --replot.')
    t0 = results[0]['t']
    exact_def = IC.bkw_m4(np.inf) - IC.bkw_m4(t0)
    ax.plot(t0, exact_def, '-', color=INK, lw=LW, zorder=2,
            label=r'Exact, rate $1/3$')
    dropped, seen = [], [exact_def]
    for j, (r, c) in enumerate(zip(results, gcol)):
        pos = r['deficit'] > 0
        dropped.append(int((~pos).sum()))
        tp, dp = r['t'][pos], r['deficit'][pos]
        seen.append(dp)
        mk = marker_indices(len(tp), n_markers, j, len(results))
        ax.plot(tp[mk], dp[mk], MARKERS[j % len(MARKERS)], mfc='none', mec=c,
                mew=LW * 0.7, ms=MS**0.5, zorder=3,
                label=f"{r['n_groups']} groups")
    ax.set_yscale('log')
    ax.set_xlabel('$t$')
    ax.set_ylabel(r'$(5/3)\langle v^2 \rangle^2 - \langle v^4 \rangle$')
    # Range over the runs AND the exact curve, then clamped a hundredfold
    # below the exact endpoint. Both halves are needed: a coarse tree's deficit
    # is a long way off the exact one and would fall clean off an exact-only
    # axis (an 8-group run at t=0 is already a third below it), while a fine
    # run whose tail reaches the noise floor would otherwise stretch the axis
    # by decades to show samples that are no longer measuring anything. Room
    # for the legend is made BELOW, where a decaying curve leaves the corner
    # free.
    lo = max(min(np.min(x) for x in seen), exact_def[-1] / 100.0)
    hi = max(np.max(x) for x in seen)
    rows = len(results) + 1
    decades = max(np.log10(hi / lo), 0.3)
    ax.set_ylim(lo * 10**(-(0.10 + 0.075 * rows) * decades),
                hi * 10**(0.10 * decades))
    _legend(ax, plt, loc='lower left')
    return dropped


def build_moment_figure(results, path, dt, rate_window=None, n_markers=22):
    """(a) entropy, (b) <v^4>, (c) <v^6> -- each against its exact trajectory.

    Entropy leads because it is the statement about the PARTITION -- a bound
    the multi-group state can only approach from above, and one a single group
    saturates -- and the moments follow as the statement about what the closure
    predicts, in ascending order of how demanding they are. All three are swept
    over group count on the same ramp, so the row reads as one claim: refining
    the tree buys entropy AND moments, in that order of directness.

    A panel per moment rather than two curves in one: see _panel_moment. The
    entropy panel is the one with a shorter time axis, for the reason in
    ENTROPY_TMAX -- deliberately not matched to the others, because matching
    would mean either flattening the entropy curves or truncating a moment
    approach that is still resolvable at t = 15.
    """
    plt, fig, axes = _setup(1, 1 + len(NORMALIZED))
    gcol = ordinal_ramp(len(results))
    _panel_entropy(axes[0], plt, results, gcol, n_markers)
    # ONE legend for the row, on the leading panel. All three panels plot the
    # SAME series -- the exact curve plus one marker per tree, on the same ramp
    # and the same marker cycle -- so repeating the key three times spends
    # three corners of the figure restating a mapping the reader has already
    # learned from panel (a). (The shape figure keeps a legend per panel for
    # the opposite reason: its series differ from panel to panel.)
    for ax, (key, eq, label, _mark) in zip(axes[1:], NORMALIZED):
        _panel_moment(ax, plt, results, gcol, n_markers, key, eq, label,
                      legend=False)

    # The quantitative claims -- the fitted m4 deficit rate against 1/3, and
    # the static m6 error at t_end -- are REPORTED rather than drawn: as corner
    # blocks they crowded the same panels the legends need. They still print,
    # so a --replot can re-fit a --rate-window and read the numbers off the
    # console for the caption or the text.
    #
    # The rate belongs to m4 only: the m4 deficit is (15/4)(1-K)^2, a PURE
    # exponential at rate 1/3. It is not meaningful for m6, whose deficit
    # carries an extra cubic term (see initial_conditions.bkw_m6) that makes
    # its rate approach 1/3 from BELOW, so a single fitted exponential comes
    # out slow and quoting it against 1/3 would report that term as an error.
    # The Euler floor is printed beside the rates because a reader comparing to
    # 1/3 without it would read the integrator's truncation error as closure
    # error.
    #
    # Refit from the cached deficit whenever a window is given, so --replot can
    # change the fit range without re-running. The window is reported with the
    # rate: a fitted rate means nothing without the range it was fitted over.
    rates, span = [], None
    for r in results:
        if rate_window is not None and r.get('deficit') is not None:
            rates.append(fitted_rate(r['t'], r['deficit'], rate_window))
            span = rate_window
        else:
            rates.append(r['rate'])
            span = span or (float(r['t'][0]), float(r['t'][-1]))
    print(f'  m4 deficit rate, fit t in [{span[0]:g}, {span[1]:g}]   '
          f'(exact {IC.M4_DEFICIT_DECAY_RATE:.4f}, '
          f'Euler floor {euler_rate_floor(dt):.4f})')
    for r, rr in zip(results, rates):
        print(f"    {r['n_groups']:>5d}g   rate {rr:.4f}   "
              f"m6 error at t_end {100*(r['m6'][-1]/r['m6_exact'][-1]-1):+6.2f}%"
              f"   S excess at t_end "
              f"{r['S'][-1] - IC.bkw_entropy(float(r['t'][-1])):+.4f}")

    _finish(plt, fig, axes, path)


def out_paths(stem):
    """(shape, moments, cache) paths from one --out stem.

    One knob rather than three, so the two figures and the cache they are both
    built from cannot be pointed at different runs by accident.
    """
    base, ext = os.path.splitext(stem)
    ext = ext or '.pdf'
    return f'{base}_shape{ext}', f'{base}_moments{ext}', base + '.npz'


def build_figures(results, stem, dt, rate_window=None, n_markers=22):
    """Both figures from one set of results.

    The moments figure is built FIRST so that a cache predating the split still
    produces it before build_shape_figure stops on the missing estimator.
    """
    shape_path, moment_path, _cache = out_paths(stem)
    build_moment_figure(results, moment_path, dt, rate_window=rate_window,
                        n_markers=n_markers)
    build_shape_figure(results, shape_path, n_markers=n_markers)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--production', action='store_true',
                    help='paper settings: n_coll=2e5 (the config value), 30 '
                         'steps. Minutes to tens of minutes at the fine end.')
    ap.add_argument('--n-coll', type=int, default=None)
    ap.add_argument('--steps', type=int, default=None)
    ap.add_argument('--dt', type=float, default=COLLISION_PARAMS['dt'],
                    help='forward-Euler step. Sets the rate-error floor -- see '
                         'the module docstring.')
    ap.add_argument('--spacing', type=float, default=0.025,
                    help='master-grid sample spacing. Do not raise this for a '
                         'deep tree; see the module docstring.')
    ap.add_argument('--kl-sweep', type=float, nargs='+', default=list(KL_SWEEP),
                    help='refinement thresholds, coarse to fine')
    ap.add_argument('--max-depth', type=int, default=4,
                    help='octree depth cap. The leaves straddling the origin '
                         'sit at this depth, so it -- not --kl-sweep -- is '
                         'what limits the slice panel near v=0.')
    ap.add_argument('--shape-kl', type=float, nargs='*', default=list(SHAPE_KL),
                    help='refinement thresholds to draw as shape-figure rows, '
                         'coarse first. Run even if they are not in '
                         '--kl-sweep, and then also appear in the moments '
                         'sweep. Pass with no values for the finest tree in '
                         'the sweep alone.')
    ap.add_argument('--shape-times', type=float, nargs='+',
                    default=list(SHAPE_TIMES),
                    help='times for the shape panels. Must fall inside the run '
                         '(steps*dt) or the script stops.')
    ap.add_argument('--out', default=os.path.join('plots', 'bkw_closure.pdf'),
                    help='output STEM. Writes <stem>_shape<ext> and '
                         '<stem>_moments<ext>; see out_paths().')
    ap.add_argument('--cache', default=None,
                    help='npz for the run results (default: the --out stem '
                         'with a .npz suffix). Written on every run.')
    ap.add_argument('--replot', action='store_true',
                    help='rebuild both figures from --cache without re-running '
                         'the relaxations. Use for layout-only changes and '
                         'for re-fitting --rate-window.')
    ap.add_argument('--markers', type=int, default=22,
                    help='approximate number of markers per curve. Markers are '
                         'subsampled to this count so the density does not '
                         'track the run length (default: 22).')
    ap.add_argument('--rate-window', type=float, nargs=2, metavar=('T0', 'T1'),
                    default=None,
                    help='fit the m4 deficit rate over t in [T0,T1] instead of '
                         'the whole run, and print the range on the figure. On '
                         'a long run the tail of the deficit falls into the '
                         'bias/noise floor and drags the slope BELOW the '
                         'forward-Euler floor -- see fitted_rate().')
    args = ap.parse_args(argv)

    cache = args.cache or out_paths(args.out)[2]
    if args.replot:
        results = load_cache(cache)
        print(f'replotting {len(results)} cached cases from {cache}')
        if args.rate_window and results[0].get('deficit') is None:
            raise SystemExit(
                f'{cache} predates --rate-window (no deficit array cached), '
                'so the rate cannot be re-fitted from it. Re-run without '
                '--replot to regenerate the cache.')
        build_figures(results, args.out, args.dt,
                      rate_window=args.rate_window, n_markers=args.markers)
        return 0

    n_coll = args.n_coll if args.n_coll is not None else (
        COLLISION_PARAMS['n_coll'] if args.production else 20000)
    # Long enough to reach the last snapshot, whatever that is. The alternative
    # is a fixed default that the shipped --shape-times overrun, which stops
    # the script (run_case checks) after the trees are already built -- a
    # default that cannot run its own defaults. An explicit --steps is still
    # taken at face value and still checked.
    steps = args.steps if args.steps is not None else max(
        int(round(max(args.shape_times) / args.dt)) + 1,
        30 if args.production else 12)

    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)

    # The threshold -> group-count map is not injective: on BKW, 0.01 and 0.002
    # both land on 176 leaves. Running both would pay full price for a second
    # copy of the same curve and then draw it twice in two different ramp
    # colours, implying a refinement step that did not happen. Build the trees
    # first (cheap -- initial_refine only) and drop the duplicates.
    # The shape thresholds are RUN whether or not they are in --kl-sweep: a row
    # of the shape figure is a relaxation like any other, and asking for one
    # without adding it to the sweep would otherwise silently drop the row.
    # They then also appear in the moments sweep, which is free -- the run is
    # already paid for -- and adds a rung to its ladder.
    trees, seen, alias = [], {}, {}
    for kl in sorted(set(args.kl_sweep) | set(args.shape_kl), reverse=True):
        n = len(build_tree(IC.bkw, kl_threshold=kl, spacing=args.spacing,
                           max_depth=args.max_depth).get_leaves())
        if n in seen:
            print(f'  KL {kl:<8g} -> {n} groups, same tree as KL {seen[n]:g}; '
                  f'skipping')
            # A shape row asked for on a dropped threshold still gets drawn --
            # on the twin that survived, which is the same tree by definition.
            alias[kl] = seen[n]
            continue
        seen[n] = kl
        trees.append(kl)
    finest = trees[-1]
    # Empty --shape-kl falls back to the finest tree rather than producing a
    # figure with no rows.
    want_shape = ({alias.get(kl, kl) for kl in args.shape_kl}
                  if args.shape_kl else {finest})

    results = []
    for kl in trees:
        # Only the shape rows pay for snapshots; the rest of the sweep is in
        # the moments figure, which needs the histories and not the shapes.
        snaps = tuple(args.shape_times) if kl in want_shape else ()
        r = run_case(kl, steps, n_coll, args.dt, args.spacing,
                     snap_times=snaps, max_depth=args.max_depth)
        rate = fitted_rate(r['t'], r['deficit'], args.rate_window)
        print(f"  KL {kl:<8g} {r['n_groups']:>5d} groups   "
              f"m4(0) {100*(r['m4'][0]/r['m4_exact'][0]-1):+.2f}%   "
              f"rate {rate:.4f}   fit failures {r['fit_failures']}")
        results.append(r)

    save_cache(results, cache)
    build_figures(results, args.out, args.dt, rate_window=args.rate_window,
                  n_markers=args.markers)
    return 0


if __name__ == '__main__':
    sys.exit(main())
