"""Behaviour and performance of the 0-D merge criterion, in four figures.

`plot_bkw_closure.py` scores the closure on a FIXED partition -- error at a
known group count, with `relax(coarsen=False)`. That is the right unit for the
closure and the wrong one for the merge criterion, which by construction only
does anything when the group count is allowed to move. These figures turn
coarsening on and ask what it does and what it costs.

Everything is scored on BKW at omega = 1, where <v^4>, <v^6> and the entropy
have exact closed forms, so "error" is unambiguous. Carry the standing caveat
with you: BKW relaxes to equilibrium, so the correct partition coarsens on its
own and LEAF COUNT ALONE PROVES NOTHING. A criterion that merged everything
immediately would win on leaf count and lose on m4. That is why no panel here
plots leaf count without a moment error beside it.

  DECISION MAP (fig 1). Every candidate family that reached the criterion,
      placed at its mass fraction phi and its measured per-particle loss dS/n,
      filled if the merge was allowed and open if it was vetoed. One panel per
      criterion, so the two carve the same space side by side.

      The overlays are the design argument made visible. The 'moment' criterion
      accepts below y_hat = c*phi*sqrt(dS/n) <= tol, i.e. below a line of slope
      -2 in these axes; 'kl' accepts below a CONSTANT. The estimator's own
      floor -- MC noise ~ 1/phi (slope -1) plus a resolution bias that is flat
      in phi -- is drawn on both. Where a criterion's boundary sits BELOW the
      floor, it is vetoing on measurement error rather than on structure; the
      slope mismatch (-2 against -1) is what lets 'moment' escape that at the
      fine end while staying strict at the coarse end, and phi* marks the
      crossing.

  CALIBRATION (fig 2). For every merge actually applied: the predicted cost
      y_hat against the m4 change that merge really caused, then the same
      against m6. c = 0.23 was fit to m4 on a 512-group BKW run, and the free
      exponent for m6 came out 0.92 rather than 0.5 -- so the m4 panel should
      track the diagonal and the m6 panel should not. This is the calibration
      config_0d asks for before anyone retunes coarsen_m4_tolerance for a run
      scored above the fourth moment.

      Merges that revive frozen children are marked separately, and they are
      not noise: an unfitted leaf contributes nothing to m4 (see family_m46),
      so merging one back into a fittable parent RECOVERS moment rather than
      destroying it. Those points sit on the wrong side of zero by design and
      are why a coarsening run can beat the coarsening-off control outright.

  PARETO (fig 3). Final moment error against final leaf count. The
      coarsening-off runs ARE the static closure curve -- error at a fixed
      group count, the same quantity plot_bkw_closure sweeps -- so they are the
      reference every coarsened run is judged against. A coarsened run landing
      ON that curve at its final leaf count got there for free. Landing ABOVE
      it means the merges cost more than simply starting at that group count
      would have, which is the only honest way to read "fewer groups, similar
      error".

  HISTORIES (fig 4). Leaf count, frozen-leaf count and both moment errors
      against time, for the three modes at each starting tree. This is the
      comparison table in config_0d's coarsen_noise_aware comment, drawn.
      Frozen count earns its panel because it is the mechanism behind the
      Pareto result: merging retires leaves whose fits had failed and whose
      mass was consequently invisible to collide.

  TOLERANCE MODE (--tol) builds two more, holding the tree and the criterion
      fixed and sweeping the tolerance. TOLMOMENTS, drawn as the 2x2 grid
      (--tolmom-layout grid), is the paper figure: S and the two untransported
      moments against their exact curves, plus group count against time.
      TOLSWEEP is the earlier version of it and is DEPRECATED (see
      build_tolerance_sweep).

Usage
-----
    python -m src.scripts.plot_coarsen_metric --out plots/coarsen.pdf
    python -m src.scripts.plot_coarsen_metric --replot --out plots/coarsen.pdf

--replot rebuilds all four figures from the cache, so layout can be retouched
without paying for the relaxations again.
"""
import argparse
import os
import sys

import numpy as np

from ..config_0d import AMR, COLLISION_PARAMS
from ..amr.group import (COARSEN_BIAS_COEFF, COARSEN_NOISE_COEFF,
                         _nodes_per_axis)
from ..physics import initial_conditions as IC
from .paper_style import make_style, PANEL_W, INK, ordinal_ramp
from .plot_bkw_closure import marker_indices

# box_aspect=1 squares the AXES, not the figure cell, and the tick and
# axis labels eat the difference -- a nominally 7 in panel lands at about
# 0.62 of that (measured: a 2x1 canvas came out 15.1 x 5.7 in). paper_style
# scales type off panel width, so scaling off the nominal width puts 25 pt
# type on a 4.4 in panel and the legends swallow the data. Scale off what
# the panel actually is.
STYLE, FS, LW, MS = make_style(panel_width=0.62 * PANEL_W)
from .validate_0d import DOMAIN, build_tree, column, entropy, relax

# The three modes, in the order they are drawn. 'off' first because it is the
# control every other row is read against, not a peer.
MODES = ('off', 'kl', 'moment')
MODE_LABEL = {'off': 'no coarsening', 'kl': "'kl'", 'moment': "'moment'"}
MODE_LS = {'off': (0, (1, 1.2)), 'kl': (0, (5, 2)), 'moment': '-'}

# Allowed / vetoed is a CATEGORICAL split, so it does not take the ordinal
# violet ramp (that is reserved for group count -- see paper_style). Two
# viridis anchors, far enough apart to survive greyscale.
C_ALLOW = '#3b7d6e'
C_VETO = '#b8860b'

MARKERS = ('o', 's', '^', 'D', 'v', 'P', 'X')
# Smaller than the 0.70 the closure figures use: these panels are dense
# scatters with 5-6 legend entries, and at 0.70 the key covered the data
# it was labelling. The keys also sit BELOW the axes rather than inside.
LEGEND_FS = 0.48
# A little extra canvas height per row, for the keys that sit under the
# panels. tight_layout trims whatever is not used.
PANEL_H_PAD = 1.12

# Time cap on the tolerance-moments ENTROPY panel only, matching
# plot_bkw_closure's ENTROPY_TMAX so the two entropy panels share an axis. BKW's
# entropy deficit decays ~2.1x faster than its m4 deficit, so S is on the
# ceiling by t ~ 5 and the remaining two thirds of the run is a flat line that
# costs the approach -- the part of the curve worth looking at -- two thirds of
# its width. The moment panels keep the full range, for the same reason
# reversed: m4 and m6 are still visibly approaching at t = 15.
TOLMOM_ENTROPY_TMAX = 5.0

# Legend and inset sizing for the tolerance-moments figure, as multipliers on
# LEGEND_FS. That base is set for the dense scatters and multi-row keys of the
# other five figures; this one carries three series and a single key, so it can
# afford type the others cannot. Named rather than inlined because these are
# the two knobs most likely to be retouched.
TOLMOM_LEGEND_FS_MULT = 1.2
TOLMOM_INSET_FS_MULT = 1.5
# The grid layout needs its own. Its key is the one piece of type on this
# figure that is NOT free to scale with the rest: everything else grows into
# the panel's margins, while the key has to stay inside a fixed pocket of empty
# data area (the entropy panel's lower right, see build_tolerance_moments).
#
# The measured ceiling of that pocket is 1.5 on the shipped three-series set:
# at 1.75 the block runs past the left spine and over the y tick labels. 1.3
# sits deliberately under it. A key set flush to its ceiling has no margin for
# the thing that actually sets its size -- the binding dimension is WIDTH, and
# width comes from the longest label rather than from anything here ('tol =
# 2.5 x 10^-4 (8 groups, mean 79)'), so a --draw-tol with more or longer rows
# overflows a flush-fitted key without warning. It also reads as a key
# competing with the data for a panel it has no need to compete for: the
# series are identified once and the panels are large.
#
# Shorten _leaf_count before going past 1.5.
TOLMOM_GRID_LEGEND_FS_MULT = 1.3
# [left, bottom, width, height] in parent-axes fractions. The entropy curve
# clears y = 0.55 by t ~ 0.9 (x ~ 0.18 on a t <= 5 panel) and plateaus along
# the top thereafter, so an inset whose top edge stays at 0.55 and whose left
# edge starts at 0.38 sits entirely under the curve with margin to spare.
TOLMOM_INSET_RECT = (0.38, 0.12, 0.60, 0.43)

# Type scale for the tolerance-moments figure alone (see _setup). It carries
# three panels and one key instead of the dense scatters and multi-row legends
# the other five have, so it has the room to spend on legibility that they do
# not.
TOLMOM_FS_SCALE = 1.5

# The same for the 2x2 layout. The width argument says 1.0: two panels across
# instead of three means each is 1.5x wider on a fixed page, so type that fills
# a row panel correctly prints 1.5x too large here, 1.5 / 1.5 = 1.0.
#
# That argument holds only if this figure ships at the SAME page width as the
# row one, and it was tuned when it did not: the grid was then the standalone
# version, reproduced large or on a slide. At 1.0 its axis labels and ticks
# were the smallest type in the figure set while its panels were the widest.
# 1.4 is where the labels read at standalone size without the panels losing
# data area to their own margins. The grid is now the PAPER figure, so recheck
# this at the width the paper's \includegraphics gives it.
#
# NOT independent of TOLMOM_GRID_LEGEND_FS_MULT: the key scales with this too,
# and the key is the part with no room to grow. The two were retuned together
# (1.0 x 2.1 -> 1.4 x 1.5), which is why the key's ON-PAGE size is unchanged
# across that move while everything around it grew.
TOLMOM_GRID_FS_SCALE = 1.4

# Canvas height per row for that layout (see _setup's hscale). A square axes
# occupies ~0.62 of its cell's width and its x label another ~0.15, so a cell a
# full PANEL_W tall leaves about a fifth of itself over -- invisible on a
# one-row figure, a gap between the rows on a two-row one.
TOLMOM_GRID_HSCALE = 0.80

# Decision fields persisted per (case, mode). Fixed order so the npz cache can
# hold them as one 2-D float block instead of a key per field.
DEC_FIELDS = ('t', 'phi', 'dS', 'score', 'thr', 'allow', 'applied',
              'dm4', 'dm6', 'merged_n', 'n_children', 'n_unfitted', 'depth')
GATE_CODE = {'lifetime': 0.0, 'rate': 1.0, 'metric': 2.0}


# Run parameters of the sweep in the cache, filled by main() or by load_cache.
# A module-level dict rather than threading them through every build_* call:
# they are provenance, wanted by the report and the figure captions, not data.
RUN = {'n_t': None, 'n_coll': None, 'dt': None, 'spacing': None,
       'max_depth': None}


def mode_cfg(mode):
    """AMR config for one mode, or None for the control.

    A copy rather than a mutation of the shipped AMR dict: the runs share a
    process, and a criterion switch that leaked between them would be invisible
    in the output and wrong in exactly the comparison this figure is for.
    """
    if mode == 'off':
        return None
    return dict(AMR, coarsen_criterion=mode)


def run_case(kl, mode, n_t, n_coll, dt, spacing, max_depth=4,
             amr_overrides=None):
    """One relaxation at one refinement threshold under one merge criterion.

    `amr_overrides` layers extra AMR keys on top of the mode's config, for the
    tolerance sweep. Ignored for mode='off', which has no criterion to tune —
    that run IS the control, and quietly accepting a tolerance for it would let
    a caller believe it had swept something it had not.
    """
    root = build_tree(IC.bkw, kl_threshold=kl, spacing=spacing,
                      max_depth=max_depth)

    # Nodes per axis across the starting tree, for the bias floor the decision
    # map overlays. Taken at t=0 because that is the finest the tree ever is:
    # coarsening only ever adds nodes per leaf, so this brackets the run.
    nodes = [_nodes_per_axis(l) for l in root.get_leaves()]

    cfg = mode_cfg(mode)
    if cfg is not None and amr_overrides:
        cfg = dict(cfg, **amr_overrides)

    frozen, ent = [], []

    def record(step, tree, row):
        # A leaf with no valid fit holds mass that reconstruct() counts through
        # mu but that contributes no SHAPE -- so it is invisible to m4/m6 and
        # to collide's draw. That population is the mechanism behind the Pareto
        # panel, so it is tracked every step like the moments, not sampled.
        frozen.append(sum(1 for l in tree.get_leaves()
                          if l.is_empty or l.w is None))
        # Entropy of the RECONSTRUCTION, every step like the moments. Maxent
        # maximizes S at fixed moments, so this is an upper bound on the true
        # entropy and should fall toward the exact curve as the partition
        # refines -- which makes it the natural reading of what a merge costs.
        ent.append(entropy(tree))

    decisions = []

    hist = relax(root, n_t, dt=dt, n_coll=n_coll, record=record,
                 coarsen=(mode != 'off'), amr_cfg=cfg,
                 on_decision=decisions.append)
    # relax() closes with one row past its last step, appended without going
    # through `record`. Take that row's frozen count from the tree relax leaves
    # behind, which IS the state that row describes.
    frozen.append(sum(1 for l in root.get_leaves()
                      if l.is_empty or l.w is None))
    ent.append(entropy(root))

    t = column(hist, 't')
    assert len(frozen) == len(t), (
        f'frozen history has {len(frozen)} points against {len(t)} rows')

    # Decisions to a fixed-order float block. Gate is encoded rather than
    # dropped: the funnel (how many families never reached the criterion at
    # all) is part of what the map has to report, and a figure that plotted
    # only the survivors would overstate how often the criterion is consulted.
    if decisions:
        dec = np.array([[d.get(f, np.nan) for f in DEC_FIELDS]
                        for d in decisions], float)
        gate = np.array([GATE_CODE[d['gate']] for d in decisions], float)
    else:
        dec = np.zeros((0, len(DEC_FIELDS)))
        gate = np.zeros(0)

    return {
        'kl': kl, 'mode': mode,
        'n_groups0': hist[0]['n_groups'],
        't': t,
        'leaves': np.array([r['n_groups'] for r in hist], float),
        'frozen': np.array(frozen, float),
        'm4': column(hist, 'm4'), 'm4_exact': IC.bkw_m4(t, IC.BKW_K_MIN),
        'm6': column(hist, 'm6'), 'm6_exact': IC.bkw_m6(t, IC.BKW_K_MIN),
        'S': np.array(ent),
        # nan, not 0: the control did not run AT tolerance zero, it ran with no
        # criterion at all, and a 0 would sort into the sweep as if it had.
        'tol': (float(amr_overrides['coarsen_m4_tolerance'])
                if amr_overrides and mode != 'off' else np.nan),
        'n_total': float(hist[0]['n']),
        'nodes_lo': float(min(nodes)), 'nodes_hi': float(max(nodes)),
        'dec': dec, 'gate': gate,
        'fit_failures': hist[0]['n_fit_failures'],
    }


# ------------------------------------------------------------------- cache
def save_cache(results, path):
    blob = {'n_cases': len(results)}
    for i, r in enumerate(results):
        for k in ('t', 'leaves', 'frozen', 'm4', 'm4_exact', 'm6', 'm6_exact',
                  'S', 'dec', 'gate'):
            blob[f'{i}_{k}'] = r[k]
        blob[f'{i}_scalars'] = np.array(
            [r['kl'], r['n_groups0'], r['n_total'], r['nodes_lo'],
             r['nodes_hi'], r['fit_failures'], MODES.index(r['mode']),
             r['tol']], float)
    # Run parameters, so a --replot can state what it is replotting. Without
    # these a cached figure cannot be attributed to a run at all -- and the
    # veto's noise term scales as 1/n_coll, so n_coll in particular is not
    # decoration.
    blob['run_params'] = np.array(
        [RUN['n_t'], RUN['n_coll'], RUN['dt'], RUN['spacing'],
         RUN['max_depth']], float)
    np.savez_compressed(path, **blob)
    print(f'cached results to {path}')


def load_cache(path):
    z = np.load(path, allow_pickle=False)
    results = []
    if 'run_params' in z.files:
        n_t, n_coll, dt, spacing, max_depth = z['run_params']
        RUN.update(n_t=int(n_t), n_coll=int(n_coll), dt=float(dt),
                   spacing=float(spacing), max_depth=int(max_depth))
    for i in range(int(z['n_cases'])):
        sc = z[f'{i}_scalars']
        kl, g0, ntot, nlo, nhi, fails, mode_i = sc[:7]
        r = {k: z[f'{i}_{k}'] for k in
             ('t', 'leaves', 'frozen', 'm4', 'm4_exact', 'm6', 'm6_exact',
              'dec', 'gate')}
        # Caches written before the tolerance sweep existed carry neither S nor
        # tol. Those still replot the first four figures in full; the sweep
        # figure says what is missing rather than failing on a KeyError.
        r['S'] = z[f'{i}_S'] if f'{i}_S' in z.files else None
        r.update(kl=float(kl), n_groups0=int(g0), n_total=float(ntot),
                 nodes_lo=float(nlo), nodes_hi=float(nhi),
                 fit_failures=int(fails), mode=MODES[int(mode_i)],
                 tol=(float(sc[7]) if len(sc) > 7 else np.nan))
        results.append(r)
    return results


def col(r, name):
    """One decision field, by name, from a case's block."""
    return r['dec'][:, DEC_FIELDS.index(name)]


# ----------------------------------------------------------------- drawing
def _setup(nrows, ncols, fs_scale=1.0, hscale=1.0):
    """Canvas + rcParams for one figure, optionally at larger type.

    `fs_scale` multiplies the type size WITHOUT touching figsize, which is the
    opposite of what paper_style normally wants -- there, size is derived from
    panel width precisely so the on-page size stays put when a panel is
    resized. The exception is deliberate. These panels are 21 in wide and go
    into the document at a third of that, so the shared 15.6 pt lands near 5 pt
    on the page; a figure that needs to be read rather than skimmed has to buy
    type at the cost of its ratio to the panel, and the only way to do that is
    to break the derivation on purpose.

    `hscale` trims the canvas HEIGHT per row. box_aspect squares the axes
    inside its cell, so a cell PANEL_W tall holds an axes only ~0.62 of that
    plus its x label -- slack that a single-row figure loses to
    bbox_inches='tight' but a multi-row one distributes as a band of dead space
    between the rows. One number, applied per row, because the slack is a
    property of the squaring and not of any particular figure.

    FS/LW/MS are rebound as module globals rather than returned, so the five
    other builders keep their call signature. That is safe because EVERY
    builder enters through here and the default scale restores the shared
    values, so a large-type figure cannot leak into whatever is drawn next --
    but it does mean the sizes are only correct after _setup has run, so
    nothing may read them at import time.
    """
    global FS, LW, MS
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    style, FS, LW, MS = make_style(panel_width=0.62 * PANEL_W * fs_scale)
    plt.rcParams.update(style)
    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(ncols * PANEL_W,
                                      nrows * PANEL_W * PANEL_H_PAD * hscale))
    return plt, fig, list(np.asarray(axes).reshape(-1))


def _finish(plt, fig, axes, path):
    from matplotlib.ticker import AutoMinorLocator
    for a in axes:
        a.set_box_aspect(1.0)
        if a.get_xscale() == 'linear':
            a.xaxis.set_minor_locator(AutoMinorLocator())
        if a.get_yscale() == 'linear':
            a.yaxis.set_minor_locator(AutoMinorLocator())
    fig.tight_layout(w_pad=1.0)
    fig.savefig(path, bbox_inches='tight')
    print(f'wrote {path}')
    plt.close(fig)


def _legend(ax, plt, **kw):
    kw.setdefault('loc', 'best')
    return ax.legend(frameon=False, handlelength=1.5, handletextpad=0.5,
                     borderaxespad=0.3, labelspacing=0.3,
                     fontsize=plt.rcParams['font.size'] * LEGEND_FS, **kw)


def _legend_below(ax, plt, ncol=1, **kw):
    """Key under the panel, for the scatters where it would cover the data."""
    return _legend(ax, plt, loc='upper center', ncol=ncol,
                   bbox_to_anchor=(0.5, -0.16), **kw)


def _by_mode(results, mode):
    return [r for r in results if r['mode'] == mode]


def _has_positive(ax):
    """Does this axes hold anything a log scale could show?

    matplotlib raises on a log axis with no positive data, and every panel here
    is log by default, so a run that legitimately produced no merges would
    crash the whole figure rather than reporting itself. Checked against the
    artists actually added, not against the source arrays, so it stays right
    when a panel's filtering changes.
    """
    for line in ax.get_lines():
        d = np.asarray(line.get_ydata(), float)
        if d.size and np.any(np.isfinite(d) & (d > 0)):
            return True
    for coll in ax.collections:
        off = np.asarray(coll.get_offsets(), float)
        if off.size and np.any(np.isfinite(off[:, 1]) & (off[:, 1] > 0)):
            return True
    return False


def _empty(ax, plt, msg):
    """Mark a panel that has no data, instead of leaving it blank."""
    ax.text(0.5, 0.5, msg, ha='center', va='center', color=INK, alpha=0.6,
            transform=ax.transAxes,
            fontsize=plt.rcParams['font.size'] * LEGEND_FS)
    ax.set_xticks([])
    ax.set_yticks([])


def build_decision_map(results, path, n_coll):
    """Fig 1. Every criterion-level decision in (phi, dS/n), per criterion."""
    plt, fig, axes = _setup(1, 2)
    modes = [m for m in ('kl', 'moment') if _by_mode(results, m)]
    if not modes:
        print('no coarsening runs in cache; skipping decision map')
        plt.close(fig)
        return

    c = AMR.get('coarsen_moment_coeff', 0.23)
    tol = AMR.get('coarsen_m4_tolerance', 1e-5)
    kl_tol = AMR.get('info_loss_coarsen_threshold', 2e-4)
    margin = AMR.get('coarsen_noise_margin', 3.0)

    for ax, mode in zip(axes, modes):
        runs = _by_mode(results, mode)
        n_total = np.mean([r['n_total'] for r in runs])
        nodes_lo = min(r['nodes_lo'] for r in runs)
        nodes_hi = max(r['nodes_hi'] for r in runs)

        phi, dS, allow, score, thr = [], [], [], [], []
        n_gate = {g: 0 for g in GATE_CODE}
        for r in runs:
            if not len(r['dec']):
                continue
            for g, code in GATE_CODE.items():
                n_gate[g] += int(np.sum(r['gate'] == code))
            m = r['gate'] == GATE_CODE['metric']
            phi.append(col(r, 'phi')[m])
            dS.append(col(r, 'dS')[m])
            allow.append(col(r, 'allow')[m] > 0.5)
            score.append(col(r, 'score')[m])
            thr.append(col(r, 'thr')[m])
        phi = np.concatenate(phi) if phi else np.zeros(0)
        dS = np.concatenate(dS) if dS else np.zeros(0)
        allow = np.concatenate(allow) if len(allow) else np.zeros(0, bool)
        score = np.concatenate(score) if score else np.zeros(0)
        thr = np.concatenate(thr) if thr else np.zeros(0)

        # The drawn boundary has to agree with the verdicts it claims to
        # explain. coarsen_allowed returns (score <= threshold) in both modes,
        # so this is one check for both -- and it is worth having, because a
        # boundary re-derived from config would silently drift the moment
        # anyone changed a knob the recorded decisions already reflect.
        if len(score):
            bad = int(np.sum((score <= thr) != allow))
            if bad:
                print(f'  WARNING [{mode}]: {bad}/{len(score)} decisions '
                      'disagree with score <= threshold; the overlay is not '
                      'describing the verdicts')

        if not len(phi):
            _empty(ax, plt, f'{MODE_LABEL[mode]}: no family reached '
                            'the criterion')
            continue

        # A log axis can only show dS > 0, and the decisions that fall outside
        # that are NOT a rounding population: coarsen_info_loss returns 0 for a
        # family whose mass is non-positive and +inf when the parent fit fails,
        # and it is measured to go NEGATIVE often at fine trees despite the
        # partition-monotonicity bound in its docstring. Silently filtering
        # them would drop most of the ALLOWED merges (97 of 99 on the shipped
        # 1128-leaf 'kl' run) and make the panel claim a criterion barely fires
        # when in fact it fires mostly on values the estimator should not be
        # producing. So: scatter the positive ones, and put the rest on a
        # labelled rug under the axis floor with their counts.
        pos = np.isfinite(dS) & (dS > 0)
        nonpos = np.isfinite(dS) & (dS <= 0)
        bad = ~np.isfinite(dS)
        phi_p = np.abs(phi)          # phi < 0 for negative-mass families
        if not pos.any():
            _empty(ax, plt, f'{MODE_LABEL[mode]}: no positive dS/n')
            continue

        ax.scatter(phi_p[pos & allow], dS[pos & allow], s=MS * 0.5, c=C_ALLOW,
                   edgecolors='none', alpha=0.55,
                   label=f'merged ({int((pos & allow).sum())})')
        ax.scatter(phi_p[pos & ~allow], dS[pos & ~allow], s=MS * 0.5,
                   facecolors='none', edgecolors=C_VETO, linewidths=LW * 0.5,
                   alpha=0.75, label=f'vetoed ({int((pos & ~allow).sum())})')

        # Pin the axis to the DATA before the overlays are drawn: the 'moment'
        # boundary is (tol/c phi)^2, which reaches 1e10 at the smallest phi in
        # the run and would otherwise set the y-range on its own.
        ylo, yhi = dS[pos].min(), dS[pos].max()
        floor = ylo / 30.0
        xlo, xhi = phi_p[pos].min() / 3.0, phi_p[pos].max() * 3.0
        ax.set_ylim(floor / 3.0, yhi * 10.0)
        # The off-axis stratum reaches |phi| ~ 1e-18 (families whose mass has
        # gone to numerical zero or negative), so letting it set the x-range
        # spreads the real population over 18 dead decades. Pin x to where the
        # measurable decisions live and say how many rug points fell outside.
        ax.set_xlim(xlo, xhi)
        ax.set_autoscale_on(False)

        for msk, lab, colr in ((nonpos & allow, r'dS/n $\leq$ 0, merged',
                                C_ALLOW),
                               (nonpos & ~allow, r'dS/n $\leq$ 0, vetoed',
                                C_VETO),
                               (bad, r'parent fit failed (dS/n $=\infty$)',
                                INK)):
            if not msk.any():
                continue
            off = int(np.sum(msk & ((phi_p < xlo) | (phi_p > xhi))))
            tail = f', {off} off-scale' if off else ''
            ax.scatter(phi_p[msk], np.full(int(msk.sum()), floor),
                       s=MS * 0.5, marker='|', c=colr, alpha=0.7,
                       linewidths=LW * 0.6,
                       label=f'{lab} ({int(msk.sum())}{tail})')
        ax.axhline(floor * 2.0, color=INK, lw=LW * 0.4, alpha=0.3)

        px = np.logspace(np.log10(max(phi_p[phi_p > 0].min(), 1e-12)) - 0.4,
                         np.log10(phi_p.max()) + 0.4, 200)
        # Boundaries from the RECORDED thresholds, not from config: with
        # coarsen_noise_aware on, 'kl' has a per-family threshold that is not a
        # constant at all, and drawing the config value would then show a line
        # no decision was actually judged against.
        if mode == 'moment':
            tol_rec = float(np.median(thr)) if len(thr) else tol
            ax.plot(px, (tol_rec / (c * px))**2, '-', color=INK, lw=LW,
                    label=r'accept below: $c\,\phi\sqrt{dS/n}\leq$ tol')
        else:
            order = np.argsort(phi_p)
            ax.plot(phi_p[order], thr[order], '-', color=INK, lw=LW,
                    label=(f'accept below: dS/n $\\leq$ {kl_tol:g}'
                           if np.ptp(thr) == 0 else
                           'accept below: per-family threshold'))

        # The estimator's own floor. Noise scales as n_children/(phi*n_total*
        # n_coll) -- slope -1 here -- and the resolution bias B/nodes^4 is flat
        # in phi, so it is a band across the node counts the tree spans.
        noise = margin * COARSEN_NOISE_COEFF * 8.0 / (px * n_total * n_coll)
        ax.plot(px, noise, ':', color=INK, lw=LW,
                label=r'MC noise floor $\propto 1/\phi$')
        b_lo = COARSEN_BIAS_COEFF / nodes_hi**4
        b_hi = COARSEN_BIAS_COEFF / max(nodes_lo, 1.0)**4
        ax.axhspan(b_lo, b_hi, color=INK, alpha=0.10, lw=0,
                   label=f'quadrature bias, {int(nodes_lo)}–{int(nodes_hi)} '
                         'nodes/axis')

        if mode == 'moment':
            # Where the -2 boundary crosses the -1 noise floor. Below phi*,
            # merging an unmeasurable family is safe because its moment cost is
            # bounded by its mass; above it, the tolerance has to bind first.
            K = margin * COARSEN_NOISE_COEFF * 8.0 / (n_total * n_coll)
            phi_star = tol**2 / (c**2 * K)
            if px.min() < phi_star < px.max():
                ax.axvline(phi_star, color=INK, lw=LW * 0.7, alpha=0.5)
                ax.annotate(r'$\phi^*$', (phi_star, ax.get_ylim()[1]),
                            xytext=(3, -14), textcoords='offset points',
                            fontsize=plt.rcParams['font.size'] * LEGEND_FS)

        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlabel(r'family mass fraction $\phi$')
        ax.set_ylabel('dS/n  [nats/particle]')
        funnel = (f"gates: {n_gate['lifetime']} lifetime, {n_gate['rate']} "
                  f"rate, {n_gate['metric']} reached criterion\n"
                  f"of those: {int(nonpos.sum())} with dS/n $\\leq$ 0, "
                  f"{int(bad.sum())} unfittable parent")
        ax.set_title(f'{MODE_LABEL[mode]}\n{funnel}',
                     fontsize=plt.rcParams['font.size'] * LEGEND_FS)
        _legend_below(ax, plt, ncol=1)
    _finish(plt, fig, axes, path)


def build_calibration(results, path):
    """Fig 2. Predicted cost against the moment change actually caused."""
    runs = _by_mode(results, 'moment')
    if not runs:
        print("no 'moment' runs in cache; skipping calibration")
        return
    plt, fig, axes = _setup(1, 2)

    for ax, (key, label) in zip(axes, (('dm4', r'$\langle v^4\rangle$'),
                                       ('dm6', r'$\langle v^6\rangle$'))):
        yh, dm, frozen = [], [], []
        for r in runs:
            if not len(r['dec']):
                continue
            m = (r['gate'] == GATE_CODE['metric']) & (col(r, 'applied') > 0.5)
            m &= np.isfinite(col(r, key))
            yh.append(col(r, 'score')[m])
            dm.append(col(r, key)[m])
            frozen.append(col(r, 'n_unfitted')[m] > 0)
        yh = np.concatenate(yh) if yh else np.zeros(0)
        dm = np.concatenate(dm) if dm else np.zeros(0)
        frozen = np.concatenate(frozen) if frozen else np.zeros(0, bool)
        if not len(yh):
            # An empty panel must say so rather than being silently log-scaled
            # into a ValueError: "no merge was applied" is a real result of a
            # run (a short one, or a tree that never went quiescent), and the
            # figure has to be able to report it.
            _empty(ax, plt, 'no merge applied')
            continue

        clean = ~frozen
        ax.scatter(yh[clean & (dm < 0)], -dm[clean & (dm < 0)], s=MS * 0.6,
                   c=C_ALLOW, edgecolors='none', alpha=0.6,
                   label='moment lost')
        ax.scatter(yh[clean & (dm > 0)], dm[clean & (dm > 0)], s=MS * 0.6,
                   facecolors='none', edgecolors=C_ALLOW, linewidths=LW * 0.5,
                   alpha=0.6, label='moment gained')
        if frozen.any():
            ax.scatter(yh[frozen], np.abs(dm[frozen]), s=MS * 0.6, marker='^',
                       c=C_VETO, edgecolors='none', alpha=0.7,
                       label='family had frozen children')

        good = np.isfinite(yh) & (yh > 0) & (np.abs(dm) > 0)
        if good.sum() > 2:
            lo = min(yh[good].min(), np.abs(dm[good]).min())
            hi = max(yh[good].max(), np.abs(dm[good]).max())
            d = np.array([lo, hi])
            ax.plot(d, d, '-', color=INK, lw=LW, label='perfect prediction')
            # The ratio line must describe the population c was fit to model:
            # information destroyed by merging structure. A merge that revives
            # frozen children is a mass RECOVERY the criterion does not model
            # at all, and its |change| is orders larger, so including those
            # would report a huge "miscalibration" that is really a category
            # error. Ratio over frozen-free merges only, and if there are none
            # the panel says the calibration is untested rather than drawing a
            # line off the wrong points.
            clean_good = good & ~frozen
            if clean_good.sum() >= 3:
                ratio = np.median(np.abs(dm[clean_good]) / yh[clean_good])
                ax.plot(d, d * ratio, '--', color=INK, lw=LW, alpha=0.6,
                        label=f'median |actual|/predicted = {ratio:.3g} '
                              f'({int(clean_good.sum())} merges)')
            else:
                ax.plot([], [], ' ',
                        label=f'{int(clean_good.sum())} frozen-free merges: '
                              'c untested by this run')
        ax.axvline(AMR.get('coarsen_m4_tolerance', 1e-5), color=INK,
                   lw=LW * 0.7, alpha=0.4)
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlabel(r'predicted cost  $\hat{y}=c\,\phi\sqrt{dS/n}$')
        ax.set_ylabel(f'measured |change| in {label}')
        _legend_below(ax, plt, ncol=2)
    _finish(plt, fig, axes, path)


def build_pareto(results, path):
    """Fig 3. Final error against final leaf count, on the static curve."""
    plt, fig, axes = _setup(1, 2)
    for ax, (key, exact, label) in zip(
            axes, (('m4', 'm4_exact', r'$\langle v^4\rangle$'),
                   ('m6', 'm6_exact', r'$\langle v^6\rangle$'))):
        off = sorted(_by_mode(results, 'off'), key=lambda r: r['leaves'][-1])
        if off:
            ax.plot([r['leaves'][-1] for r in off],
                    [abs(r[key][-1] / r[exact][-1] - 1) for r in off],
                    '-o', color=INK, lw=LW, ms=np.sqrt(MS),
                    label='fixed partition (reference)')
        for mode, marker in (('kl', 's'), ('moment', 'D')):
            runs = _by_mode(results, mode)
            if not runs:
                continue
            cols = ordinal_ramp(len(runs))
            for j, r in enumerate(sorted(runs, key=lambda x: x['n_groups0'])):
                err = abs(r[key][-1] / r[exact][-1] - 1)
                # The arrow says where the run STARTED, so a reader can see
                # both how far it coarsened and what that cost, rather than
                # inferring the move from a legend entry.
                ax.annotate('', xy=(r['leaves'][-1], err),
                            xytext=(r['n_groups0'], err),
                            arrowprops=dict(arrowstyle='->', color=cols[j],
                                            lw=LW * 0.6, alpha=0.5))
                ax.plot(r['leaves'][-1], err, marker, color=cols[j],
                        ms=np.sqrt(MS) * 1.2, mfc=cols[j] if mode == 'moment'
                        else 'none', mew=LW * 0.7,
                        label=(f'{MODE_LABEL[mode]}' if j == 0 else None))
        if not _has_positive(ax):
            _empty(ax, plt, 'no runs')
            continue
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlabel('leaves at end of run')
        ax.set_ylabel(f'|rel. error| in {label}, end of run')
        _legend(ax, plt, loc='best')
    _finish(plt, fig, axes, path)


def build_histories(results, path):
    """Fig 4. Leaves, frozen leaves and both moment errors against time."""
    plt, fig, axes = _setup(2, 2)
    cases = sorted({r['n_groups0'] for r in results})
    cols = dict(zip(cases, ordinal_ramp(len(cases))))

    panels = (('leaves', None, 'leaves', True),
              ('frozen', None, 'leaves with no valid fit', False),
              ('m4', 'm4_exact', r'|rel. error| in $\langle v^4\rangle$', True),
              ('m6', 'm6_exact', r'|rel. error| in $\langle v^6\rangle$', True))

    for ax, (key, exact, label, logy) in zip(axes, panels):
        for r in sorted(results, key=lambda x: (x['n_groups0'],
                                                MODES.index(x['mode']))):
            y = (np.abs(r[key] / r[exact] - 1) if exact else r[key])
            ax.plot(r['t'], y, ls=MODE_LS[r['mode']], color=cols[r['n_groups0']],
                    lw=LW, label=f"{r['n_groups0']}g, {MODE_LABEL[r['mode']]}")
        if logy and _has_positive(ax):
            ax.set_yscale('log')
        ax.set_xlabel('t')
        ax.set_ylabel(label)
    # One legend for the figure: the four panels share both encodings (colour
    # = starting tree, dash = criterion), so repeating it costs area the
    # curves need and invites the two from drifting apart.
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc='lower center', ncol=len(MODES), frameon=False,
               bbox_to_anchor=(0.5, -0.04), handlelength=1.5,
               handletextpad=0.5, labelspacing=0.3, columnspacing=1.5,
               fontsize=plt.rcParams['font.size'] * LEGEND_FS)
    _finish(plt, fig, axes, path)


def build_tolerance_sweep(results, path, n_markers=20, draw_tol=None):
    """Fig 5. One tree, one criterion, the TOLERANCE swept. DEPRECATED.

    Superseded by the 2x2 layout of build_tolerance_moments, which is the
    figure in the paper: it keeps this figure's group-count panel and draws the
    moments as values against the exact curve, and drops the entropy excess
    and the log |rel. error| panels. Still built in tolerance mode so an old
    cache replots, but not maintained -- its ramp runs the opposite way to the
    paper figure's (the control light, not dark) and its labels are not
    typeset to match.

    The other four figures vary the tree or the criterion. This one holds both
    fixed and turns the single knob that is supposed to trade groups for
    accuracy, which is the question "what state is the AMR in" reduces to: over
    what range does the knob do anything, and what does it cost when it does.

    Scored on entropy and on the two moments the closure does NOT transport.
    Entropy because it is what a Maxent merge directly raises -- merging can
    only lift the surrogate's ceiling, so S is the most immediate reading of
    what a merge destroyed. <v^4> and <v^6> because they are genuine
    predictions rather than conservation identities, and m6 weights the tails
    where a merged leaf's shape is least constrained. m4/m6 are drawn as
    RELATIVE ERROR on a log axis rather than as values: at these group counts
    the value curves sit on top of the exact one and the whole question here is
    degradation, which a value plot hides.

    Series are ordered and coloured by the leaf count they END at, not by the
    tolerance that produced it -- two tolerances that land on the same tree are
    the same run, and the ramp should say so.
    """
    runs = [r for r in results if r.get('S') is not None]
    if not runs:
        print('cache carries no entropy history; skipping tolerance sweep '
              '(re-run without --replot)')
        return
    # The same editorial selection the moments figure takes, so the two
    # tolerance figures cannot disagree about which runs are on the page. With
    # no --draw-tol this figure still draws the WHOLE cache, dead zone
    # included -- that is what it is for.
    if draw_tol:
        runs = selected_outcomes(runs, draw_tol)
    runs = sorted(runs, key=lambda r: (-r['leaves'][-1], -np.nan_to_num(
        r['tol'], nan=-1.0)))
    plt, fig, axes = _setup(2, 2)
    cols = ordinal_ramp(len(runs))

    t = runs[0]['t']
    # Exact BKW entropy is a quadrature per instant, not a formula, so it is
    # evaluated once here and shared rather than per panel.
    S_exact = np.array([IC.bkw_entropy(float(tt)) for tt in t])

    panels = (('leaves', None, 'leaves', True),
              ('S', 'S_exact', r'$S - S_{\rm exact}$  [nats]', False),
              ('m4', 'm4_exact', r'|rel. error| in $\langle v^4\rangle$', True),
              ('m6', 'm6_exact', r'|rel. error| in $\langle v^6\rangle$', True))

    for a, (key, exact, label, logy) in zip(axes, panels):
        ref = []
        if key == 'S':
            # The EXCESS, not S itself. Plotting S against the exact curve
            # shows nothing here: BKW's entropy deficit decays ~2.1x faster
            # than its m4 deficit (0.705 against 1/3), so S has converged to
            # equilibrium before any merge happens and all five runs lie on
            # top of the exact curve. The excess is what a merge actually
            # does -- Maxent maximizes S at fixed moments, so merging can only
            # lift the surrogate's ceiling -- and it separates the runs
            # monotonically in coarseness at every instant.
            #
            # LINEAR, not log, because the excess can be NEGATIVE: S is concave
            # in mu, so MC noise on the moments costs entropy in the mean and a
            # finite-n_coll reconstruction can sit below the true entropy (99
            # of 152 steps on the uncoarsened run here). That is a sampling
            # artefact, not a violation of the bound, and a log axis would hide
            # exactly the half of it worth seeing.
            eq = a.axhline(0.0, ls=':', color=INK, lw=LW * 0.8, alpha=0.7,
                           zorder=1, label='exact')
            ref = [eq]
        for j, r in enumerate(runs):
            if key == 'S':
                y = r['S'] - S_exact          # difference, not a ratio
            elif exact:
                y = np.abs(r[key] / r[exact] - 1)
            else:
                y = r[key]
            mk = marker_indices(len(r['t']), n_markers, j, len(runs))
            # _tol_label, not '%.0e'. A sweep containing 2.5e-4 and 3e-4
            # printed BOTH as 'tol=3e-04' -- two legend rows sharing a label,
            # one of them naming a tolerance that was never run. Same rounding
            # trap report() carries a comment about, and the same helper the
            # tolmoments figure uses, so the two figures name a run alike.
            lab = _tol_label(r['tol'])
            a.plot(r['t'], y, '-', color=cols[j], lw=LW, zorder=3)
            # Markers as well as colour: with this many series on ONE ramp the
            # middle steps are close, and identity must not rest on colour
            # alone. Staggered so near-coincident series interleave.
            a.plot(r['t'][mk], y[mk], MARKERS[j % len(MARKERS)], mfc='none',
                   mec=cols[j], mew=LW * 0.7, ms=MS**0.5, zorder=4,
                   label=f"{lab} $\\to$ {int(r['leaves'][-1])}g")
        if logy and _has_positive(a):
            a.set_yscale('log')
        if ref:
            _legend(a, plt, handles=ref,
                    labels=[h.get_label() for h in ref], loc='lower right')
        a.set_xlabel('t')
        a.set_ylabel(label)
    _legend(axes[0], plt, loc='best')
    _finish(plt, fig, axes, path)


def _tol_label(tol):
    """'tol = 4x10^-4' in math, or the control's name.

    `f'{tol:.0e}'` renders as `4e-04`, which is console formatting and does not
    belong on a figure. Split into mantissa and exponent so the exponent
    typesets, and drop a mantissa of 1 rather than printing '1x10^-3'.
    """
    if not np.isfinite(tol):
        return 'no coarsening'
    exp = int(np.floor(np.log10(tol)))
    man = tol / 10.0**exp
    mant = '' if abs(man - 1.0) < 1e-9 else rf'{man:g}\times'
    return rf'$\mathrm{{tol}}={mant}10^{{{exp}}}$'


def _leaf_count(r):
    """'8 groups, mean 79' -- the final tree, and the path that reached it.

    Final count alone stopped identifying a run the moment the figure drew more
    than one tolerance per final tree: 2.5e-4 and 3e-4 both end at 8 groups and
    differ by 1.7x in peak m4, so two legend rows read '8 groups' and the
    reader is left to guess what separates them. The mean is what does, and it
    is the honest cost axis besides -- accuracy is bought by holding groups
    WHILE f is non-Maxwellian, not by having them at t = 15 (see this module's
    build_tolerance_moments).

    The grid layout also draws that path (_panel_groups), so there the mean is
    a pointer to the panel beside it rather than the only place the difference
    shows. It stays in the grid's key as well, so the two layouts label a run
    alike and the row layout, which has no such panel, keeps its one cue.

    The mean is suppressed where it would only restate the final count, which
    is exactly the coarsening-off control: '176 groups, mean 176' spends a
    third of the longest legend row saying that a run which never merges kept
    its tree.
    """
    final = int(r['leaves'][-1])
    mean = int(round(float(np.mean(r['leaves']))))
    return _groups(final) + ('' if mean == final else f', mean {mean}')


def _groups(n):
    """'176 groups', but '1 group'. The coarse end of this sweep is a single
    Maxwellian, and a legend that says '1 groups' in a paper figure is the kind
    of thing a reader notices instead of the data."""
    return f"{n} group" + ('' if n == 1 else 's')


def distinct_outcomes(runs, keep_all=False):
    """The runs that land on DIFFERENT trees, one representative each.

    A tolerance sweep does not produce one outcome per tolerance. The knob has
    dead zones and plateaus (see main's --tol help), so several tolerances
    collapse onto the same final tree and then onto the same curve: in the
    shipped sweep tol=1e-5 is bit-identical to the coarsening-off control
    because nothing ever merges, and tol=1e-3 and 2e-3 both run to a single
    group with the same final m4 and m6. Drawing them is not extra evidence,
    it is two more series on an ordinal ramp that already asks the reader to
    separate five violets, and the duplicates sit exactly on top of the series
    they duplicate.

    Deduplicated on FINAL LEAF COUNT rather than on the trajectory: the two
    one-group runs take visibly different paths down (57 against 64 leaves at
    the midpoint) but end in the same place with the same error, so a
    trajectory signature would keep both and defeat the purpose.

    The representative is the WEAKEST setting that reaches the outcome -- the
    control ahead of any tolerance, then the smallest tol -- so the legend
    reads as a threshold ('4e-4 already collapses the tree to 8 groups')
    rather than as an arbitrary pick. What was dropped is printed, never
    silently swallowed: a reader of the console log has to be able to tell a
    three-series figure built from three runs from one built from five.
    """
    if keep_all:
        return list(runs)
    best = {}
    for r in runs:
        key = int(r['leaves'][-1])
        # nan sorts nowhere useful, so the control is given rank -inf
        # explicitly rather than relying on comparison against nan.
        rank = -np.inf if not np.isfinite(r['tol']) else r['tol']
        if key not in best or rank < best[key][0]:
            best[key] = (rank, r)
    kept = [r for _, r in best.values()]
    # By IDENTITY. These are dicts of numpy arrays, so `r in kept` compares
    # them elementwise and raises on the ambiguous truth value of an array.
    kept_ids = {id(r) for r in kept}
    dropped = [r for r in runs if id(r) not in kept_ids]
    for r in dropped:
        twin = best[int(r['leaves'][-1])][1]
        # Plain text, not _tol_label: that renders math for the figure and
        # would print raw LaTeX into the run log.
        as_ = ('no coarsening' if not np.isfinite(twin['tol'])
               else f"tol={twin['tol']:.2e}")
        print(f"  tolmoments: dropping tol={r['tol']:.2e} "
              f"({int(r['leaves'][-1])}g) -- same outcome as {as_}; "
              f"--all-tols keeps it")
    return kept


def selected_outcomes(runs, draw_tol):
    """The control plus exactly the tolerances named, coarsest-acting first.

    distinct_outcomes picks representatives by FINAL leaf count, which is the
    right default guard against plateaus and the wrong rule for a figure that
    wants to show the knee: on this tree every tolerance from 2.5e-4 to 4e-4
    ends at 8 groups while spanning 2.3x in peak m4 (5.41e-3 to 1.24e-2), so
    the dedup collapses four genuinely different runs into one. --all-tols
    unblocks them and then also drags in the five 176-leaf twins that sit on
    the control. An explicit list is the honest way out: which rungs of the
    ladder a paper figure shows is an editorial choice, not something a rule
    over final leaf counts can infer.

    The control is always kept -- it is the tol -> 0 endpoint of the swept axis
    (tol = 1e-5 is bit-identical to it), not a peer series that could be left
    out, and every claim the figure makes is a difference from it.

    A tolerance that is not in the cache STOPS the build rather than quietly
    drawing fewer series than were asked for: the drawn set is the figure's
    content, and silently dropping one is how a caption ends up naming a rung
    that is not on the page.
    """
    kept = [r for r in runs if not np.isfinite(r['tol'])]
    have = [r for r in runs if np.isfinite(r['tol'])]
    for tol in draw_tol:
        match = [r for r in have if np.isclose(r['tol'], tol, rtol=1e-9)]
        if not match:
            names = ', '.join(f"{r['tol']:.2e}" for r in have) or '(none)'
            raise SystemExit(
                f'--draw-tol {tol:.2e} is not in this cache (it holds: '
                f'{names})')
        kept.append(match[0])
    return kept


# The control's marker in the tolerance-moments figure, PINNED rather than
# taken from its place in the sort. plot_bkw_closure's moments figure draws its
# 176-group run as triangles, and that run is the same configuration this
# control is (176 leaves, kl = 0.01, coarsening off), so a reader is meant to
# carry the series between the two figures. Left to the sort index the match is
# an accident of both figures happening to hold three series: adding one
# tolerance pushes the control to index 3 and silently turns it into a diamond.
# The coarsened runs draw from MARKERS with this one removed, so none of them
# can collide with it.
#
# The two runs are NOT bit-identical -- the scripts default to different sample
# spacings (0.025 there, 0.05 here), which is a deterministic difference, not MC
# scatter, since both relax at seed 0. It costs 0.08% in m4 and 0.30% in m6,
# invisible against a panel spanning 0.84 to 1.0 and an order of magnitude under
# the gaps this figure quotes. Same CONFIGURATION, not the same run; a caption
# should say it that way round.
TOL_CONTROL_MARKER = '^'


def _tol_marks(runs):
    """One marker per run, the control's pinned. See TOL_CONTROL_MARKER."""
    pool = [m for m in MARKERS if m != TOL_CONTROL_MARKER]
    marks, k = [], 0
    for r in runs:
        if not np.isfinite(r['tol']):
            marks.append(TOL_CONTROL_MARKER)
        else:
            marks.append(pool[k % len(pool)])
            k += 1
    return marks


# The two untransported moments with the equilibrium value each is normalized
# by, read off the exact solution at K = 1 rather than typed in so they cannot
# drift from initial_conditions. Same construction as plot_bkw_closure's
# NORMALIZED -- this figure is that one with the sweep axis swapped.
TOL_NORMALIZED = (
    ('m4', IC.bkw_m4(np.inf), r'$\langle v^4 \rangle$'),
    ('m6', IC.bkw_m6(np.inf), r'$\langle v^6 \rangle$'),
)


def _entropy_inset(ax, plt, t, runs, S_exact, cols):
    """S - S_exact, inset into the entropy panel.

    THE MAIN PANEL CANNOT CARRY THE CLAIM ON ITS OWN. Every run here starts on
    the same 176-leaf tree, and the entropy deficit of BKW decays ~2.1x faster
    than its m4 deficit, so by the time a merge happens (t ~ 2-6) S has already
    converged and all three runs lie on the exact curve at the panel's scale.
    That agreement IS the result -- coarsening costs the entropy almost
    nothing -- but a panel in which nothing is resolvable reads as a panel with
    nothing in it, and the reader cannot tell 'the difference is 1e-3' from
    'the difference was not looked for'. The inset states the size: the excess
    stays inside ~2e-3 nats where the moment panels move by 1e-2 to 5e-2, which
    is the quantitative form of the whole figure's argument.

    LINEAR AND SIGNED, not |.| on a log axis. S is concave in mu, so MC noise
    on the moments costs entropy in the mean and a finite-n_coll reconstruction
    can sit BELOW the true entropy -- it does for most of the uncoarsened run
    here. That is a sampling artefact rather than a violation of the Maxent
    bound, and it is the half of the signal a log axis would delete. The zero
    line is drawn for the same reason the ceilings are: a signed quantity
    needs its origin visible to be read as signed.

    Scaled by 1e3 into the label rather than left to matplotlib's offset text,
    which at this size renders an unreadable '1e-3' in the corner.
    """
    # Lower right: S rises steeply and plateaus along the top, so the area
    # under the late-time plateau is the only region of the panel no curve
    # enters. Same reasoning that puts the moment panels' legends there.
    ins = ax.inset_axes(list(TOLMOM_INSET_RECT))
    ins.axhline(0.0, ls=':', color=INK, lw=LW * 0.7, zorder=1)
    for j, r in enumerate(runs):
        # Lines, not the markers the main panels use. The identity of each
        # series is established in the main panel and repeated in the shared
        # key; inside a half-inch axes open markers would overlap into a smear
        # and cost the resolution the inset exists to provide.
        ins.plot(t, 1e3 * (r['S'] - S_exact), '-', color=cols[j],
                 lw=LW * 0.7, zorder=2)
    from matplotlib.ticker import MultipleLocator
    fs = plt.rcParams['font.size'] * LEGEND_FS * TOLMOM_INSET_FS_MULT
    ins.set_xlabel('$t$', fontsize=fs, labelpad=1.0)
    ins.set_ylabel(r'$10^{3}(S-S_{\rm exact})$', fontsize=fs, labelpad=2.0)
    # Ticks placed rather than left to AutoLocator: at this size the automatic
    # choice put eight labelled y ticks on a half-inch axis and they ran
    # together into a grey column.
    ins.xaxis.set_major_locator(MultipleLocator(5.0))
    ins.yaxis.set_major_locator(MultipleLocator(0.5))
    ins.tick_params(labelsize=fs * 0.9, length=fs / 4.0, width=LW * 0.6,
                    pad=1.5)
    for s in ins.spines.values():
        s.set_linewidth(LW * 0.6)
    return ins


def _panel_groups(ax, plt, t, runs, cols, marks, labels, n_markers):
    """Group count against time. The 2x2 layout's fourth panel.

    The figure's argument is that accuracy is bought by holding groups WHILE
    f is non-Maxwellian, not by having them at t = 15 (see WHY tol = 2.5e-4 in
    build_tolerance_moments). Without this panel that argument rests on the
    legend's 'mean' count, a one-number summary of a trajectory the reader
    never sees. Here it is drawn. 2.5e-4 and 3e-4 end on the same 8-leaf tree;
    2.5e-4 holds 120 groups to t = 7.0 and reaches 8 at t = 9.9, 3e-4 holds
    them only to t = 5.9 and reaches 8 at t = 7.6, and that is the 1.7x between
    their peak m4. 1e-3 is down to 57 by t = 3.4 and to one group at t = 6.6,
    which is where its markers leave the exact curve in both moment panels.
    Each coarsened run peaks in m4 as it finishes collapsing (t = 8.5, 7.6,
    5.9).

    It sits above the m6 panel on the same full time range, so a drop in group
    count can be read straight down to where the moments move. That is also
    what keeps it inside this module's rule that leaf count is never plotted
    without a moment error beside it: on BKW the right partition coarsens on
    its own, so this panel alone would say nothing about whether a merge was
    cheap.

    It replaced the entropy excess S - S_exact, which the row layout still
    carries as an inset (_entropy_inset). At panel size the excess needed a
    caption paragraph for two things coarsening did not cause -- the coarsened
    runs peak at t = 0, before any merge, and the control goes negative from MC
    noise -- to support a point one number states: max |S - S_exact| is
    1.42e-3 for the control and both 8-group runs, 1.60e-3 for the 1-group
    run. That number belongs in the caption.

    STEPS, 'post': relax() records a row before that step's merges, so a
    count holds from its row until the next. LOG y, because the coarse end
    matters as much as the fine end -- 8 against 1 group is what separates the
    two collapsed runs, and on a linear axis under a 176 ceiling both sit on
    the floor.
    """
    for j, r in enumerate(runs):
        y = r['leaves']
        mk = marker_indices(len(t), n_markers, j, len(runs))
        ax.step(t, y, where='post', color=cols[j], lw=LW * 0.8, zorder=2)
        ax.plot(t[mk], y[mk], marks[j], mfc='none', mec=cols[j],
                mew=LW * 0.7, ms=MS**0.5, zorder=3, label=labels[j])
    ax.set_yscale('log')
    ax.set_xlabel('$t$')
    ax.set_ylabel('Group count')


def build_tolerance_moments(results, path, n_markers=20, keep_all=False,
                            draw_tol=None, layout='row'):
    """Fig 6. plot_bkw_closure's moments figure with TOLERANCE as the sweep.

    Same three panels, same normalization, same marks: S against the exact
    curve with the equilibrium ceiling dotted, then each untransported moment
    over its own ceiling so both run to 1.0 and can be compared between panels
    by eye. The only change is what the ramp indexes -- group count there,
    merge tolerance here -- which makes the two figures readable side by side.

    LAYOUT. 'grid' (2x2) is the figure in the paper: those three panels plus
    group count against time (_panel_groups), which is the panel the argument
    under WHY tol = 2.5e-4 rests on. 'row' (1x3) is the earlier layout, with
    the entropy excess as an inset in the S panel.

    WHAT THE FIGURE CLAIMS. Collapsing the tree costs the entropy almost
    nothing and the untransported moments a great deal, and the cost grows with
    moment order. Worst case over the run, for the four series drawn:

        tol       final g   mean g   max |dS|   max m4     max m6
        off         176      176     1.42e-3    5.10e-3    1.34e-2
        2.5e-4        8       79     1.42e-3    5.41e-3    1.34e-2
        3e-4          8       67     1.42e-3    9.15e-3    2.42e-2
        1e-3          1       43     1.60e-3    1.75e-2    4.75e-2

    Two readings for the caption. The entropy column barely moves -- and the
    coarsened runs peak at t = 0, BEFORE a single merge, so part of even that
    is the initial representation error rather than anything coarsening did;
    the column does not separate 3e-4 from the control at all. The m4 column
    moves by 3.4x over the same span. Entropy is not a proxy for the moments a
    merge destroys, which is the whole reason the criterion is scored in moment
    units and not in nats (config_0d coarsen_criterion).

    WHY THREE RUNGS AND NOT TWO. 2.5e-4 and 1e-3 alone are the two ENDS of the
    live range -- one riding the control, one collapsed to a single group --
    and between them the reader has to guess whether the degradation is gradual
    or a cliff. 3e-4 is the middle rung, and it is not a decorative one: its
    largest separation from 2.5e-4 is 3.9% of the m4 panel's height and 5.1% of
    the m6 panel's, against the 3.1% and 3.9% that separate 2.5e-4 from the
    control. The rung the figure already rests on is the SMALLER of the two.

    That it shares a final leaf count with 2.5e-4 is the point rather than a
    problem: two runs ending on the same 8-leaf tree, 1.7x apart in peak m4,
    is the figure's own argument that final count is not the cost axis. It is
    also why the legend names both counts (_leaf_count) and why the drawn set
    has to be chosen explicitly (selected_outcomes) -- the default dedup keys
    on final count and would drop one of them.

    WHY tol = 2.5e-4 AND NOT 4e-4. Both end at EXACTLY 8 groups, and they
    differ by 2.3x in peak m4 (5.41e-3 against 1.24e-2). Final leaf count does
    not distinguish them at all; the trajectory does. 2.5e-4 holds 176 groups
    through the early transient and 120 through the middle, then sheds
    106 -> 57 -> 29 -> 22 -> 8 as the solution Maxwellianizes, while 4e-4 is
    already down near 50 by t = 6 with the transient still running. Accuracy
    is bought by holding groups WHILE f is non-Maxwellian, not by having them
    at t = 15 -- which is also why the mean group count above is the honest
    cost axis and the final count is not.

    Measured across the full tolerance sweep (plots/coarsen_tolfull.npz), peak
    m4 against mean groups: 176 -> 5.10e-3, 168 -> 5.10e-3, 79 -> 5.41e-3,
    73 -> 6.79e-3, 67 -> 9.15e-3, 59 -> 1.24e-2, 43 -> 1.75e-2. The knee is at
    2.5e-4: halving the mean count from 168 to 79 costs 6% in peak m4, and
    every further ~10% saving past it costs 25-40% more error. Single MC
    realizations, no error bars -- the 2.3x spreads are far outside noise, the
    6% gap to the control is not.

    Dead zone: 1e-5, 5e-5, 1e-4 and 1.5e-4 all evaluate ~1200 merge candidates
    and veto every one, so the live range on this tree is 2e-4 to 1e-3, not the
    "1e-4 to 3e-3" main's --tol help used to claim.

    PROVENANCE. The cache is three sweeps merged, all at the same run
    parameters (--kl 0.01 --steps 151 --n-coll 200000 --spacing 0.05):

        --tol 1e-5 4e-4 1e-3 2e-3        -> plots/coarsen_tol.npz
        --tol 5e-5 1e-4 1.5e-4 2e-4 3e-4 -> plots/coarsen_tolgap.npz
        --tol 2.5e-4 2.75e-4             -> plots/coarsen_tolcliff.npz

    merged to plots/coarsen_tolfull.npz (all 12) and to plots/coarsen_tol.npz
    (the control plus the three drawn). The paper figure is the 2x2 grid,

        --replot --out plots/coarsen_tol.pdf --tolmom-layout grid
                 --draw-tol 2.5e-4 3e-4 1e-3

    written to plots/coarsen_tol_tolmoments_grid.pdf, and --draw-tol is
    REQUIRED, not a convenience: without it distinct_outcomes
    sees 2.5e-4 and 3e-4 land on the same 8-leaf tree and draws only one of
    them. Letting it choose from the full cache instead gives 2.5e-4, 1e-3 and
    the 155-group run at tol = 2e-4, whose curves sit on top of the control.

    READ THE ENTROPY PANEL WITH ONE CAVEAT. In the closure figure the curves
    separate from t = 0, because the runs differ in group count from t = 0.
    Here every run STARTS at the same 176-leaf tree and only diverges once it
    merges (t ~ 2-6), by which point BKW's entropy deficit has largely decayed
    -- it goes ~2.1x faster than the m4 deficit -- so the curves reconverge
    almost as soon as they part and the panel understates the difference. The
    row layout's inset carries the excess S - S_exact at a scale that resolves
    it; the grid states it in the caption instead, as the max |dS| column
    above, and spends the panel on the group count. The main panel is kept
    in the closure figure's units on purpose, so the two figures can be
    compared without a units conversion in the reader's head.
    """
    runs = [r for r in results if r.get('S') is not None]
    if not runs:
        print('cache carries no entropy history; skipping tolerance moments')
        return
    runs = (selected_outcomes(runs, draw_tol) if draw_tol
            else distinct_outcomes(runs, keep_all=keep_all))
    # Ascending in MEAN leaf count, so the coarsest-acting run takes the light
    # end of the ramp. paper_style's ordinal_ramp runs light -> dark as coarse
    # -> fine, and plot_bkw_closure sorts its group sweep to match; this figure
    # sorted the other way and encoded coarseness in the opposite direction
    # from the figure it is meant to be read beside.
    #
    # MEAN and not final, which is what this sorted on while the figure drew
    # one run per final tree. Once two tolerances that both end at 8 groups are
    # both on the page, final count no longer orders them at all -- it ties --
    # and the tie was broken by tolerance, which put 79 mean groups ahead of 67
    # and made the ramp non-monotone in the only cost axis this figure argues
    # is honest. On the three-series set both keys give the same order, so
    # nothing already published moves.
    runs = sorted(runs, key=lambda r: (np.mean(r['leaves']),
                                       r['leaves'][-1],
                                       np.nan_to_num(r['tol'], nan=np.inf)))
    # 'grid' is the paper figure. It drops the entropy-excess inset and gives
    # the fourth panel to the group count (_panel_groups). On a fixed page
    # width a 2x2 canvas is two panels across instead of three, so every
    # panel is 1.5x wider -- which is the whole reason to
    # reach for it: at 1x3 the moment panels are small enough that the runs
    # separating by 3-5% of the panel height (see WHY THREE RUNGS) are being
    # asked to be legible inside a couple of millimetres.
    #
    # The type scale follows the panel width rather than staying put: the row
    # figure carries TOLMOM_FS_SCALE = 1.5 because its panels are narrow, and
    # keeping that on 1.5x wider panels would print type 1.5x larger than the
    # rest of the paper.
    grid = (layout == 'grid')
    if grid:
        plt, fig, axes = _setup(2, 2, fs_scale=TOLMOM_GRID_FS_SCALE,
                                hscale=TOLMOM_GRID_HSCALE)
    else:
        plt, fig, axes = _setup(1, 3, fs_scale=TOLMOM_FS_SCALE)
    cols = ordinal_ramp(len(runs))
    marks = _tol_marks(runs)
    t = runs[0]['t']
    labels = [f"{_tol_label(r['tol'])} ({_leaf_count(r)})" for r in runs]

    # --- entropy ---
    ax = axes[0]
    S_exact = np.array([IC.bkw_entropy(float(tt)) for tt in t])
    # Windowed by CUTTING THE DATA rather than by set_xlim, for
    # plot_bkw_closure's reason: the markers are subsampled from the array
    # (marker_indices) and the y-range is taken from it, so a run trimmed only
    # at the axis would put most of its markers outside the panel and scale the
    # axis to a stretch of curve nobody can see.
    keep = t <= TOLMOM_ENTROPY_TMAX
    tw = t[keep]
    ax.axhline(IC.BKW_S_EQ, ls=':', color=INK, lw=LW * 0.8, zorder=1)
    ax.plot(tw, S_exact[keep], '-', color=INK, lw=LW, zorder=2, label='Exact')
    for j, r in enumerate(runs):
        mk = marker_indices(len(tw), n_markers, j, len(runs))
        Sw = r['S'][keep]
        ax.plot(tw[mk], Sw[mk], marks[j], mfc='none',
                mec=cols[j], mew=LW * 0.7, ms=MS**0.5, zorder=3,
                label=labels[j])
    ax.set_xlabel('$t$')
    ax.set_ylabel('$S$')
    # Row layout: the inset keeps the FULL range while its parent panel is
    # capped. The excess is where the merges are legible -- the 8-group run's
    # bump at t ~ 6, and the control crossing to negative and staying there --
    # and both sit past the cap. The two axes are read independently (each
    # carries its own t label and ticks), so the mismatch is a deliberate
    # division of labour: the panel shows the approach, the inset shows what
    # coarsening did to it over the whole run. The grid has no inset; its
    # fourth panel is the group count (_panel_groups), also over the full range.
    if grid:
        _panel_groups(axes[1], plt, t, runs, cols, marks, labels, n_markers)
    else:
        _entropy_inset(ax, plt, t, runs, S_exact, cols)

    # --- the two untransported moments ---
    mom_axes = axes[2:] if grid else axes[1:]
    for ax, (key, eq, label) in zip(mom_axes, TOL_NORMALIZED):
        ax.axhline(1.0, ls=':', color=INK, lw=LW * 0.8, zorder=1)
        ax.plot(t, runs[0][f'{key}_exact'] / eq, '-', color=INK, lw=LW,
                zorder=2, label='Exact')
        for j, r in enumerate(runs):
            mk = marker_indices(len(t), n_markers, j, len(runs))
            ax.plot(t[mk], r[key][mk] / eq, marks[j],
                    mfc='none', mec=cols[j], mew=LW * 0.7, ms=MS**0.5,
                    zorder=3, label=labels[j])
        ax.set_xlabel('$t$')
        ax.set_ylabel(rf'{label} $/$ {label}$_{{\rm eq}}$')

    # ONE key for the figure. Every panel carries the same series and the same
    # 'Exact' reference, so a per-panel legend spends three or four corners of
    # data area saying one thing repeatedly.
    #
    # WHERE depends on the layout, and both choices are the same rule -- put it
    # nearest the middle of the figure, in a corner no curve enters. In the row
    # it goes in the middle panel, so a reader checking a symbol in (a) or (c)
    # looks one panel across either way; the entropy panel cannot host it there
    # because the inset already has its lower right. In the grid the entropy
    # panel's lower right IS the middle of the figure -- it is the top-left
    # panel's inner corner -- and the grid has no inset, so the key takes it.
    #
    # Lower right in both, for _panel_moment's reason: S rises to its ceiling
    # and the moments rise to 1.0, so the space under the late-time plateau is
    # the one region those panels have that nothing grows into.
    key_ax = axes[0] if grid else axes[1]
    key_mult = TOLMOM_GRID_LEGEND_FS_MULT if grid else TOLMOM_LEGEND_FS_MULT
    key_ax.legend(frameon=False, handlelength=1.5, handletextpad=0.5,
                   borderaxespad=0.4, labelspacing=0.35, loc='lower right',
                   fontsize=(plt.rcParams['font.size'] * LEGEND_FS
                             * key_mult))
    _finish(plt, fig, axes, path)


def out_paths(stem):
    """(map, calib, pareto, history, tolsweep, tolmoments, cache) from a stem."""
    base, ext = os.path.splitext(stem)
    ext = ext or '.pdf'
    return (f'{base}_map{ext}', f'{base}_calib{ext}', f'{base}_pareto{ext}',
            f'{base}_history{ext}', f'{base}_tolsweep{ext}',
            f'{base}_tolmoments{ext}', base + '.npz')


def build_figures(results, stem, n_coll, tol_mode=False, keep_all=False,
                  draw_tol=None, tolmom_layout='row'):
    m, cal, par, hist, tsw, tmom, _ = out_paths(stem)
    if tol_mode:
        # Only the two tolerance figures (tolsweep is deprecated; see
        # build_tolerance_sweep). In tolerance mode every coarsening run shares
        # one criterion and one tree, so the decision map would pool them into
        # a single panel and the Pareto reference curve would have one point --
        # both would render, and both would be misleading.
        build_tolerance_sweep(results, tsw, draw_tol=draw_tol)
        # The two layouts are chosen by a flag, so under one stem they would
        # overwrite each other. The grid is the paper figure; the row is kept
        # because it lines up panel for panel with plot_bkw_closure's 1x3.
        if tolmom_layout == 'grid':
            base, ext = os.path.splitext(tmom)
            tmom = f'{base}_grid{ext}'
        build_tolerance_moments(results, tmom, keep_all=keep_all,
                                draw_tol=draw_tol, layout=tolmom_layout)
        return
    build_decision_map(results, m, n_coll)
    build_calibration(results, cal)
    build_pareto(results, par)
    build_histories(results, hist)


def report(results):
    if RUN['n_coll']:
        print(f"\nrun: {RUN['n_t']} steps, dt={RUN['dt']:g}, "
              f"n_coll={RUN['n_coll']:g}, spacing={RUN['spacing']:g}, "
              f"max_depth={RUN['max_depth']}")
    print(f"\n{'tree':>6} {'mode':>10} {'tol':>9} {'leaves':>7} {'frozen':>7} "
          f"{'m4 err':>9} {'m6 err':>9} {'merges':>7} {'vetoes':>7}")
    for r in sorted(results, key=lambda x: (x['n_groups0'],
                                            MODES.index(x['mode']))):
        if len(r['dec']):
            met = r['gate'] == GATE_CODE['metric']
            merges = int(np.sum(col(r, 'applied')[met] > 0.5))
            vetoes = int(np.sum(col(r, 'allow')[met] < 0.5))
        else:
            merges = vetoes = 0
        tol = r.get('tol', np.nan)
        # .2e, not .0e: a sweep over 1e-4, 1.5e-4 and 2.5e-4 printed as
        # '1e-04', '1e-04' and '3e-04' -- two rows sharing a label and a third
        # naming a tolerance that was never run.
        print(f"{r['n_groups0']:>6d} {MODE_LABEL[r['mode']]:>10} "
              f"{('--' if not np.isfinite(tol) else f'{tol:.2e}'):>9} "
              f"{int(r['leaves'][-1]):>7d} {int(r['frozen'][-1]):>7d} "
              f"{100*(r['m4'][-1]/r['m4_exact'][-1]-1):>+8.2f}% "
              f"{100*(r['m6'][-1]/r['m6_exact'][-1]-1):>+8.2f}% "
              f"{merges:>7d} {vetoes:>7d}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out', default='plots/coarsen.pdf',
                    help='output stem; the four figures and the cache derive '
                         'from it (see out_paths)')
    ap.add_argument('--kl', type=float, nargs='+',
                    default=[0.04, 0.01, 0.0005],
                    help='initial-refinement thresholds -> starting trees. '
                         'NOT a smooth knob: at spacing 0.05 / max_depth 4 it '
                         'plateaus, 0.04 -> 8 leaves, 0.02 through 0.002 all '
                         '-> 176, 0.0005 -> 1128. Pick values from different '
                         'plateaus or the sweep silently runs the same tree '
                         'twice')
    ap.add_argument('--steps', type=int, default=60)
    ap.add_argument('--n-coll', type=int, default=200000,
                    help='must match what the veto threshold was calibrated '
                         'at: its noise term scales as 1/n_coll')
    ap.add_argument('--dt', type=float, default=COLLISION_PARAMS['dt'])
    ap.add_argument('--spacing', type=float, default=0.05,
                    help='master-grid spacing. 0.05 gives 8 nodes/axis on a '
                         'depth-4 leaf; the shipped 0.1 gives 4, below the '
                         'accuracy floor (see config_0d AMR)')
    ap.add_argument('--max-depth', type=int, default=AMR['max_depth'])
    ap.add_argument('--modes', nargs='+', default=list(MODES), choices=MODES)
    ap.add_argument('--tol', type=float, nargs='+', default=None,
                    help='TOLERANCE-SWEEP mode: hold the tree and the criterion '
                         "fixed ('moment', first --kl only) and sweep "
                         'coarsen_m4_tolerance over these values, plus one '
                         'coarsening-off control. Builds only the '
                         'tolmoments figure and the deprecated tolsweep one. '
                         'Measured live range on a 176-leaf tree is '
                         'roughly 2e-4 to 1e-3: below it nothing merges, above '
                         'it the rate gate binds instead and the knob '
                         'saturates.')
    ap.add_argument('--all-tols', action='store_true',
                    help='tolerance mode: draw every swept tolerance in the '
                         'tolmoments figure. By default tolerances that land '
                         'on the SAME final tree are drawn once, by the '
                         'weakest setting that reaches it -- the knob has dead '
                         'zones and plateaus, so a sweep routinely puts two '
                         'series exactly on top of each other (see '
                         'distinct_outcomes). What was dropped is printed.')
    ap.add_argument('--tolmom-layout', choices=('row', 'grid'), default='row',
                    help="tolerance mode: 'row' draws the tolmoments figure as "
                         "1x3 with the entropy excess as an inset; 'grid' "
                         'draws the paper figure, 2x2 with group count '
                         'against time in place of the inset, at 1.5x the '
                         "panel width on a fixed page. 'grid' writes to "
                         '..._tolmoments_grid so the two layouts coexist '
                         'under one stem.')
    ap.add_argument('--draw-tol', type=float, nargs='+', default=None,
                    help='tolerance mode: draw EXACTLY these tolerances in the '
                         'tolmoments figure, plus the coarsening-off control, '
                         'in the order given. Overrides the final-leaf-count '
                         'dedup, which cannot separate tolerances that end on '
                         'the same tree by different paths (see '
                         'selected_outcomes). Naming a tolerance the cache '
                         'does not hold is an error, not a silent drop.')
    ap.add_argument('--replot', action='store_true',
                    help='rebuild the figures from the cache, no runs')
    args = ap.parse_args(argv)

    cache = out_paths(args.out)[-1]
    RUN.update(n_t=args.steps, n_coll=args.n_coll, dt=args.dt,
               spacing=args.spacing, max_depth=args.max_depth)
    out_dir = os.path.dirname(os.path.abspath(args.out))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    if args.replot:
        if not os.path.exists(cache):
            sys.exit(f'no cache at {cache}; run without --replot first')
        results = load_cache(cache)
    else:
        results = []
        if args.tol is not None:
            kl = args.kl[0]
            jobs = [(kl, 'off', None)] + [(kl, 'moment', t) for t in args.tol]
        else:
            jobs = [(kl, mode, None)
                    for kl in args.kl for mode in args.modes]
        for kl, mode, tol in jobs:
            tag = f'  tol={tol:g}' if tol is not None else ''
            print(f'running kl={kl:g}  mode={mode}{tag} ...', flush=True)
            over = ({'coarsen_m4_tolerance': tol}
                    if tol is not None else None)
            r = run_case(kl, mode, args.steps, args.n_coll, args.dt,
                         args.spacing, max_depth=args.max_depth,
                         amr_overrides=over)
            print(f"  {r['n_groups0']}g -> {int(r['leaves'][-1])}g, "
                  f"{len(r['dec'])} decisions, "
                  f"{r['fit_failures']} fit failures", flush=True)
            results.append(r)
        save_cache(results, cache)

    # Which figures to build is a property of the CACHE, not of the flags on
    # this invocation: a --replot of a tolerance sweep must not need --tol
    # retyped, and handing a tol-sweep cache to the four (tree x mode) figures
    # renders them from data they do not describe.
    tol_mode = any(np.isfinite(r.get('tol', np.nan)) for r in results)
    report(results)
    build_figures(results, args.out, args.n_coll, tol_mode=tol_mode,
                  keep_all=args.all_tols, draw_tol=args.draw_tol,
                  tolmom_layout=args.tolmom_layout)


if __name__ == '__main__':
    main()
