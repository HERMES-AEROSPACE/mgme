"""One definition of the paper-figure style and palette.

Every figure script in the paper set imports from here rather than re-deriving
the numbers, so retuning the look is a one-file edit. Before this module the
constants lived in shock_asymmetry.py and group_dist.py imported them FROM
there -- a figure script importing another figure script, which meant the 0-D
figures would have had to import from a 1-D shock script to stay in sync.

SIZES SCALE OFF PANEL WIDTH
---------------------------
FS/LW/MS are derived from PANEL_W rather than fixed, because a figure is
shrunk by \\includegraphics on its way into the document: a 7 in figure set at
10 pt lands at ~7 pt on the page if the column is 5 in. Deriving everything
from the panel width keeps the ON-PAGE size put -- widen the panel and the
type widens with it, so the ratio to the column is unchanged. Use make_style()
when the panel width is a CLI knob (plot_fluxes_multi, plot_profiles_grid);
use the module constants when it is fixed.

PALETTE
-------
Validated with the dataviz skill's checker (memory project_figure_palette) --
do not re-pick these by eye. The encoding rule that matters:

  * A REFERENCE is not a peer series. The thing being validated against --
    DSMC in the shock figures, the exact BKW solution in the 0-D
    ones -- is neutral ink, drawn as a solid line with no markers. MGME is
    violet and carries the open circles. That is the only channel that says
    which curve is the code's output, so it must not be spent on anything
    else.
  * ORDINAL quantities (group count, refinement level, time) step along the
    violet ramp light->dark, so the reader sees the ordering in the colour.
  * CATEGORICAL quantities (rho vs T vs Tx) take viridis instead. A ramp would
    imply an order they do not have.
"""

from matplotlib.colors import LinearSegmentedColormap

# ------------------------------------------------------------------- sizing
PANEL_W = 7.0                 # inches, per panel
FS = 3.6 * PANEL_W            # base font size
LW = FS / 10.0                # curve line width
MS = FS * 3.0                 # scatter marker AREA (matplotlib s=), not radius


def _style_dict(fs):
    return {
        'font.family': 'serif',
        'mathtext.fontset': 'cm',
        'font.size':         fs,
        'axes.labelsize':    fs * 1.35,
        'xtick.labelsize':   fs * 0.85,
        'ytick.labelsize':   fs * 0.85,
        'legend.fontsize':   fs,
        'axes.linewidth':    fs / 18.0,
        'xtick.major.width': fs / 18.0,
        'ytick.major.width': fs / 18.0,
        'xtick.major.size':  fs / 3.0,
        'ytick.major.size':  fs / 3.0,
        'xtick.minor.size':  fs / 6.0,
        'ytick.minor.size':  fs / 6.0,
        'xtick.minor.width': fs / 26.0,
        'ytick.minor.width': fs / 26.0,
    }


STYLE = _style_dict(FS)


def make_style(panel_width=PANEL_W, fontsize=None):
    """Style dict + derived sizes for a given panel width.

    Returns (style, fs, lw, ms). fontsize overrides the width-derived base size
    for the scripts that expose it as a CLI knob; everything else still scales
    off it, so overriding stays self-consistent.
    """
    fs = 3.6 * panel_width if fontsize is None else fontsize
    return _style_dict(fs), fs, fs / 10.0, fs * 3.0


# ------------------------------------------------------------------ palette
INK = '#0b0b0b'          # the reference solution / DSMC: neutral, not a peer
RAMP_LIGHT = '#9085e9'   # ordinal ramp, coarse end
RAMP_DARK = '#4a3aa7'    # ordinal ramp, fine end


def ordinal_ramp(n):
    """n colours light->dark along the validated violet ramp (coarse->fine).

    Interpolating between the two validated endpoints keeps lightness monotone
    by construction, so the ordering survives greyscale printing and the common
    forms of colour-vision deficiency.
    """
    cmap = LinearSegmentedColormap.from_list('mgme', [RAMP_LIGHT, RAMP_DARK])
    if n == 1:
        return [RAMP_DARK]
    return [cmap(i / (n - 1)) for i in range(n)]
